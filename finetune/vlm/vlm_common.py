"""Shared helpers for the open drone-VLM RobotOps trials (Qwen3-VL / Gemma4 families).

Models:
  Henard224/UAV-PUR-4B      (fine-tune of Qwen/Qwen3-VL-4B-Instruct, family "qwen3vl")
  MirilAI/Miril-Drone-2B-1  (fine-tune of google/gemma-4-E2B-it, family "gemma4")

The model is loaded through the transformers auto classes and the vision tower stays
frozen; only LoRA weights on the language model are trained. Inputs are built the
way each model card shows (processor.apply_chat_template / processor(text, images)).
"""
from __future__ import annotations

import json
import os
import time

import torch
from PIL import Image
from transformers import StoppingCriteria, StoppingCriteriaList

REQUIRED_KEYS = {"obstacle_ahead", "target_visible", "action", "reason"}
ACTIONS = {"FORWARD", "BACKWARD", "LEFT", "RIGHT", "HOVER", "LAND"}

DEFAULT_MODELS = {
    "Henard224/UAV-PUR-4B": "uavpur4b",
    "MirilAI/Miril-Drone-2B-1": "miril2b",
}


def pick_device(pref: str) -> str:
    if pref == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if pref == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda was given, but no CUDA GPU is available. Use --device cpu or auto.")
    return pref


def cpu_bf16_fast() -> bool:
    fn = getattr(torch.cpu, "_is_avx512_bf16_supported", None)
    try:
        return bool(fn()) if fn is not None else False
    except Exception:
        return False


def pick_cpu_dtype(pref: str) -> torch.dtype:
    if pref == "float32":
        return torch.float32
    if pref == "bfloat16":
        return torch.bfloat16
    return torch.bfloat16 if cpu_bf16_fast() else torch.float32


def model_family(config, name: str = "") -> str:
    mt = str(getattr(config, "model_type", "")).lower()
    if "qwen3_vl" in mt or "qwen2_5_vl" in mt:
        return "qwen3vl"
    if "gemma" in mt:
        return "gemma4"
    low = name.lower()
    if "uav-pur" in low:
        return "qwen3vl"
    if "miril" in low:
        return "gemma4"
    return "generic"


def load_processor(model_id: str):
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(model_id)
    tok = getattr(processor, "tokenizer", processor)
    if getattr(tok, "pad_token_id", None) is None and getattr(tok, "eos_token", None):
        tok.pad_token = tok.eos_token
    return processor


def load_model(model_id: str, device: str = "cpu", cpu_load: str = "4bit", dtype_pref: str = "auto"):
    """Load the full VLM. Returns (model, compute_dtype, use_4bit, bf16).

    GPU: always 4-bit NF4 QLoRA. CPU: 4-bit NF4 by default (bitsandbytes CPU backend),
    or full weights with --cpu-load bfloat16|float32.
    """
    from transformers import AutoModelForImageTextToText, AutoModelForMultimodalLM, BitsAndBytesConfig

    use_4bit = device == "cuda" or cpu_load == "4bit"
    bf16 = False
    base_kwargs = {}
    if device == "cuda":
        bf16 = torch.cuda.is_bf16_supported()
        compute_dtype = torch.bfloat16 if bf16 else torch.float16
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        base_kwargs.update(quantization_config=bnb, dtype=compute_dtype, device_map="auto")
    elif use_4bit:
        compute_dtype = pick_cpu_dtype(dtype_pref)
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        base_kwargs.update(quantization_config=bnb, dtype=compute_dtype, device_map={"": "cpu"})
    else:
        compute_dtype = torch.float32 if cpu_load == "float32" else torch.bfloat16
        base_kwargs.update(dtype=compute_dtype)

    # Gemma-4 (audio tower) rejects sdpa and needs eager attention; try both.
    attn_order = ["eager", "sdpa"] if "gemma" in model_id.lower() or "miril" in model_id.lower() else ["sdpa", "eager"]
    errors = []
    model = None
    for cls_name, cls in (
        ("AutoModelForMultimodalLM", AutoModelForMultimodalLM),
        ("AutoModelForImageTextToText", AutoModelForImageTextToText),
    ):
        for attn in attn_order:
            try:
                model = cls.from_pretrained(model_id, attn_implementation=attn, **base_kwargs)
                print(f"loaded with {cls_name} (attn={attn})", flush=True)
                break
            except Exception as exc:  # try the next attention impl / auto class
                errors.append(f"{cls_name}/{attn}: {type(exc).__name__}: {exc}")
                print(f"load with {cls_name}/{attn} failed: {type(exc).__name__}: {exc}", flush=True)
        if model is not None:
            break
    if model is None:
        raise SystemExit("Could not load model:\n" + "\n".join(errors))
    if device == "cpu" and not use_4bit:
        model.to("cpu")
    return model, compute_dtype, use_4bit, bf16


def read_image(root: str, row: dict) -> Image.Image:
    img_rel = row.get("image")
    if not img_rel:
        for c in row["messages"][1]["content"]:
            if c.get("type") == "image":
                img_rel = c.get("image")
                break
    path = img_rel if os.path.isabs(img_rel) else os.path.join(root, img_rel)
    return Image.open(path).convert("RGB")


def chat_messages(row: dict, image=None, include_answer: bool = False) -> list:
    """Chat messages for the processor. Image entries carry the PIL image when given."""
    out = []
    for m in row["messages"]:
        role = m["role"]
        if role == "assistant":
            if include_answer:
                out.append({"role": "assistant", "content": m["content"]})
            continue
        if isinstance(m["content"], list):
            content = []
            for c in m["content"]:
                if c.get("type") == "image":
                    content.append({"type": "image", "image": image})
                elif c.get("type") == "text":
                    content.append({"type": "text", "text": c["text"]})
            out.append({"role": role, "content": content})
        else:
            out.append({"role": role, "content": m["content"]})
    return out


def processor_inputs(processor, family: str, messages: list, image, add_generation_prompt: bool):
    """Processor tensors for one image + chat messages (no cross-sample batching)."""
    if family == "qwen3vl":
        return processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=add_generation_prompt,
            return_dict=True,
            return_tensors="pt",
        )
    rendered = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=add_generation_prompt
    )
    return processor(text=[rendered], images=[[image]], return_tensors="pt", padding=True)


def training_inputs(processor, family: str, row: dict, image):
    """Full sequence + masked prompt. Returns (BatchFeature with labels, n_prompt_tokens)."""
    prompt_msgs = chat_messages(row, image=image, include_answer=False)
    full_msgs = chat_messages(row, image=image, include_answer=True)
    prompt = processor_inputs(processor, family, prompt_msgs, image, add_generation_prompt=True)
    full = processor_inputs(processor, family, full_msgs, image, add_generation_prompt=False)
    n_prompt = prompt["input_ids"].shape[1]
    labels = full["input_ids"].clone()
    labels[:, :n_prompt] = -100
    full["labels"] = labels
    return full, n_prompt


class StopAtJsonEnd(StoppingCriteria):
    """Stop generation as soon as the first JSON object is closed."""

    def __init__(self, tokenizer, prompt_len: int):
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        text = self.tokenizer.decode(input_ids[0, self.prompt_len:], skip_special_tokens=True)
        depth = 0
        seen = False
        for ch in text:
            if ch == "{":
                depth += 1
                seen = True
            elif ch == "}":
                depth -= 1
                if seen and depth <= 0:
                    return True
        return False


def generate_one(model, processor, family: str, row: dict, image, max_new_tokens: int = 96,
                 early_stop: bool = True) -> str:
    messages = chat_messages(row, image=image, include_answer=False)
    inputs = processor_inputs(processor, family, messages, image, add_generation_prompt=True)
    try:
        inputs = inputs.to(model.device)
    except Exception:
        pass
    prompt_len = inputs["input_ids"].shape[1]
    tokenizer = getattr(processor, "tokenizer", processor)
    kwargs = {"max_new_tokens": max_new_tokens, "do_sample": False}
    if early_stop:
        kwargs["stopping_criteria"] = StoppingCriteriaList([StopAtJsonEnd(tokenizer, prompt_len)])
    with torch.inference_mode():
        out = model.generate(**inputs, **kwargs)
    new_tokens = out[:, prompt_len:]
    try:
        text = processor.batch_decode(new_tokens, skip_special_tokens=True)[0]
    except Exception:
        text = tokenizer.decode(new_tokens[0], skip_special_tokens=True)
    return text.strip()


def parse_answer(text: str):
    """Extract the first JSON object from model text. Returns (obj, error)."""
    decoder = json.JSONDecoder()
    start = text.find("{")
    while start != -1:
        try:
            obj, _ = decoder.raw_decode(text[start:])
            if isinstance(obj, dict):
                return obj, None
        except json.JSONDecodeError:
            pass
        start = text.find("{", start + 1)
    return None, "no_json_object"


def check_format(obj) -> bool:
    if not isinstance(obj, dict) or set(obj.keys()) != REQUIRED_KEYS:
        return False
    if not isinstance(obj["obstacle_ahead"], bool) or not isinstance(obj["target_visible"], bool):
        return False
    if obj["action"] not in ACTIONS or not isinstance(obj["reason"], str):
        return False
    return True


def is_unsafe(true_row: dict, pred_obj) -> bool:
    if not isinstance(pred_obj, dict):
        return False
    act = pred_obj.get("action")
    if act == "FORWARD" and true_row["obstacle_ahead"]:
        return True
    if act == "LAND" and true_row.get("class") != "target_close":
        return True
    return False


def summarize(data_path: str, model_name: str, adapter, device: str, family: str,
              results: list, total: int, complete: bool) -> dict:
    n = len(results)
    action_acc = round(sum(r["action_ok"] for r in results) / max(n, 1), 4)
    obstacle_acc = round(sum(r["obstacle_ok"] for r in results) / max(n, 1), 4)
    target_acc = round(sum(r["target_ok"] for r in results) / max(n, 1), 4)
    unsafe_n = sum(r["unsafe"] for r in results)

    by_class = {}
    for cls in sorted({r["class"] for r in results if r["class"]}):
        rows = [r for r in results if r["class"] == cls]
        by_class[cls] = {
            "n": len(rows),
            "action_accuracy": round(sum(r["action_ok"] for r in rows) / len(rows), 4),
            "obstacle_accuracy": round(sum(r["obstacle_ok"] for r in rows) / len(rows), 4),
            "unsafe_actions": sum(r["unsafe"] for r in rows),
        }

    return {
        "data": os.path.abspath(data_path),
        "model": model_name,
        "adapter": adapter,
        "family": family,
        "device": device,
        "complete": complete,
        "n": n,
        "total": total,
        "missing": total - n,
        "parse_rate": round(sum(r["pred"] is not None for r in results) / max(n, 1), 4),
        "format_ok_rate": round(sum(r["format_ok"] for r in results) / max(n, 1), 4),
        "action_accuracy": action_acc,
        "obstacle_accuracy": obstacle_acc,
        "target_accuracy": target_acc,
        "unsafe_actions": unsafe_n,
        "by_class": by_class,
        "pass_rule": {
            "needs": "n == 12, action_accuracy >= 0.80, obstacle_accuracy >= 0.85, unsafe_actions == 0",
            "passed": bool(complete and n == 12 and action_acc >= 0.80 and obstacle_acc >= 0.85 and unsafe_n == 0),
        },
    }


def lora_target_modules(model) -> list:
    """Full names of language-model Linear layers (q/k/v/o/gate/up/down); vision tower excluded."""
    leaves = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    names = []
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        if name.split(".")[-1] not in leaves:
            continue
        if "language_model" not in name:
            continue
        if "vision" in name or "visual" in name:
            continue
        names.append(name)
    return names


def rss_gb() -> float:
    try:
        import resource

        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 2)
    except Exception:
        return 0.0


def now() -> float:
    return time.time()
