"""Real CPU smoke benchmark for a drone VLM: load, one train step, one generation.

Checks that the model loads, LoRA attaches to the language model, one forward+backward
step runs, and one JSON answer can be generated. Writes one JSON line starting with
VLM_BENCH_JSON so the workflow log is easy to read.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch

from vlm_common import (
    load_model,
    load_processor,
    lora_target_modules,
    model_family,
    pick_device,
    read_image,
    rss_gb,
    training_inputs,
    generate_one,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--train-data", default="dataset/dataset_train.jsonl")
    ap.add_argument("--eval-data", default="dataset/dataset_heldout.jsonl")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--cpu-load", choices=["4bit", "bfloat16", "float32"], default="4bit")
    ap.add_argument("--cpu-dtype", choices=["auto", "bfloat16", "float32"], default="auto")
    ap.add_argument("--grad-checkpoint", choices=["auto", "on", "off"], default="auto")
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()

    device = pick_device(args.device)
    if device == "cpu" and args.threads > 0:
        torch.set_num_threads(args.threads)

    processor = load_processor(args.model)
    t0 = time.time()
    model, compute_dtype, use_4bit, _ = load_model(
        args.model, device=device, cpu_load=args.cpu_load, dtype_pref=args.cpu_dtype
    )
    load_s = round(time.time() - t0, 1)
    family = model_family(model.config, args.model)
    print(
        f"device={device} | family={family} | weights={'4-bit NF4' if use_4bit else compute_dtype} | "
        f"compute={compute_dtype} | load={load_s}s | peak_ram={rss_gb()} GB | threads={torch.get_num_threads()}",
        flush=True,
    )

    for name, param in model.named_parameters():
        if "visual" in name or "vision" in name:
            param.requires_grad_(False)

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    grad_checkpointing = args.grad_checkpoint == "on"
    if use_4bit:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=grad_checkpointing,
            gradient_checkpointing_kwargs={"use_reentrant": False} if grad_checkpointing else None,
        )
    targets = lora_target_modules(model)
    print(f"LoRA target modules: {len(targets)}; sample={targets[:3]}", flush=True)
    lora = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM", target_modules=targets
    )
    model = get_peft_model(model, lora)
    model.config.use_cache = False
    if not use_4bit:
        model.enable_input_require_grads()
    model.print_trainable_parameters()
    model.train()

    def first_row(path):
        with open(path) as fh:
            for line in fh:
                if line.strip():
                    return json.loads(line)
        raise SystemExit(f"empty data file: {path}")

    train_row = first_row(args.train_data)
    train_root = os.path.dirname(os.path.abspath(args.train_data))
    image = read_image(train_root, train_row)
    inputs, n_prompt = training_inputs(processor, family, train_row, image)
    n_tokens = int(inputs["input_ids"].shape[1])
    n_labelled = int((inputs["labels"] != -100).sum())
    print(f"sample: seq={n_tokens} tokens | labelled={n_labelled}", flush=True)
    inputs = inputs.to(model.device) if hasattr(inputs, "to") else inputs
    t1 = time.time()
    out = model(**inputs)
    loss = out.loss
    loss.backward()
    step_s = round(time.time() - t1, 1)
    print(f"train step (forward+backward): {step_s}s | loss {float(loss.detach()):.4f} | peak_ram {rss_gb()} GB", flush=True)

    model.eval()
    eval_row = first_row(args.eval_data)
    eval_root = os.path.dirname(os.path.abspath(args.eval_data))
    image2 = read_image(eval_root, eval_row)
    t2 = time.time()
    raw = generate_one(model, processor, family, eval_row, image2, args.max_new_tokens)
    gen_s = round(time.time() - t2, 1)
    print(f"generate: {gen_s}s | output: {raw[:300]}", flush=True)

    print(
        "VLM_BENCH_JSON "
        + json.dumps(
            {
                "model": args.model,
                "family": family,
                "load_seconds": load_s,
                "sample_tokens": n_tokens,
                "labelled_tokens": n_labelled,
                "train_step_seconds": step_s,
                "loss": float(loss.detach()),
                "generate_seconds": gen_s,
                "raw_output": raw,
                "peak_ram_gb": rss_gb(),
                "lora_targets": len(targets),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
