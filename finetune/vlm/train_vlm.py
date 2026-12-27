"""LoRA / QLoRA fine-tune of an open drone VLM for the RobotOps task.

Works for Qwen3-VL based models (e.g. Henard224/UAV-PUR-4B) and Gemma-4 based models
(e.g. MirilAI/Miril-Drone-2B-1). Vision tower frozen; LoRA r=16 / alpha=32 on the
language model only. CPU uses 4-bit NF4 (bitsandbytes CPU backend) by default.

Manual training loop, batch size 1 per micro-step + gradient accumulation, so it does
not depend on a per-model collator. The time budget stops training cleanly and saves
the adapter.

Usage:
  python train_vlm.py --data dataset/dataset_train.jsonl \
      --model Henard224/UAV-PUR-4B --output outputs/uavpur4b-lora \
      --epochs 2 --grad-accum 4 --time-budget-min 150 --device cpu --cpu-load 4bit
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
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
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dataset_train.jsonl")
    ap.add_argument("--model", required=True, help="Hugging Face model id")
    ap.add_argument("--output", default=None, help="adapter output folder (default outputs/<tag>-lora)")
    ap.add_argument("--tag", default=None, help="short name for logs and output folder")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--save-steps", type=int, default=20)
    ap.add_argument("--logging-steps", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init-adapter", default=None, help="warm start from an existing adapter folder")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--cpu-load", choices=["4bit", "bfloat16", "float32"], default="4bit")
    ap.add_argument("--cpu-dtype", choices=["auto", "bfloat16", "float32"], default="auto")
    ap.add_argument("--grad-checkpoint", choices=["auto", "on", "off"], default="auto")
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--time-budget-min", type=float, default=0)
    args = ap.parse_args()

    device = pick_device(args.device)
    if device == "cpu" and args.threads > 0:
        torch.set_num_threads(args.threads)

    tag = args.tag or args.model.split("/")[-1].lower()
    output = args.output or f"outputs/{tag}-lora"

    processor = load_processor(args.model)
    t0 = time.time()
    model, compute_dtype, use_4bit, bf16 = load_model(
        args.model, device=device, cpu_load=args.cpu_load, dtype_pref=args.cpu_dtype
    )
    family = model_family(model.config, args.model)
    print(
        f"device={device} | family={family} | weights={'4-bit NF4' if use_4bit else compute_dtype} | "
        f"compute={compute_dtype} | load={time.time() - t0:.1f}s | peak_ram={rss_gb()} GB | "
        f"threads={torch.get_num_threads()}",
        flush=True,
    )

    # Freeze the vision tower.
    for name, param in model.named_parameters():
        if "visual" in name or "vision" in name:
            param.requires_grad_(False)

    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training

    if args.grad_checkpoint == "auto":
        grad_checkpointing = device == "cuda"
    else:
        grad_checkpointing = args.grad_checkpoint == "on"
    if args.grad_checkpoint == "on" and device == "cpu":
        grad_checkpointing = True

    if use_4bit:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=grad_checkpointing,
            gradient_checkpointing_kwargs={"use_reentrant": False} if grad_checkpointing else None,
        )

    if args.init_adapter:
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
        print("Loaded adapter for warm start:", args.init_adapter, flush=True)
    else:
        targets = lora_target_modules(model)
        print(f"LoRA target modules: {len(targets)}; first={targets[:3]}; last={targets[-3:]}", flush=True)
        if not targets:
            raise SystemExit("No language-model Linear modules found for LoRA.")
        lora_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=targets,
        )
        model = get_peft_model(model, lora_config)
    model.config.use_cache = False
    if not use_4bit:
        model.enable_input_require_grads()
    model.print_trainable_parameters()
    model.train()

    rows = [json.loads(line) for line in open(args.data) if line.strip()]
    if args.max_samples and 0 < args.max_samples < len(rows):
        keep = sorted(random.Random(args.seed).sample(range(len(rows)), args.max_samples))
        rows = [rows[i] for i in keep]
    root = os.path.dirname(os.path.abspath(args.data))
    n_micro_per_epoch = len(rows)
    opt_steps_per_epoch = max(1, math.ceil(n_micro_per_epoch / args.grad_accum))
    total_opt_steps = max(1, int(round(math.ceil(opt_steps_per_epoch * args.epochs))))
    warmup_steps = max(1, int(0.03 * total_opt_steps))
    print(
        f"tag={tag} | train samples={len(rows)} | opt steps/epoch={opt_steps_per_epoch} | "
        f"total opt steps={total_opt_steps} | epochs={args.epochs} | grad_accum={args.grad_accum} | "
        f"grad_checkpointing={grad_checkpointing} | lr={args.lr}",
        flush=True,
    )

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)

    def lr_at(step: int) -> float:
        if step < warmup_steps:
            return args.lr * (step + 1) / warmup_steps
        prog = min(1.0, (step - warmup_steps) / max(1, total_opt_steps - warmup_steps))
        return args.lr * 0.5 * (1.0 + math.cos(math.pi * prog))

    deadline = time.time() + args.time_budget_min * 60.0 if args.time_budget_min > 0 else None
    os.makedirs(output, exist_ok=True)

    def save_adapter() -> None:
        model.save_pretrained(output)
        try:
            processor.save_pretrained(output)
        except Exception as exc:
            print("processor.save_pretrained failed:", exc, flush=True)
        print(f"Saved LoRA adapter to {output} (peak_ram={rss_gb()} GB)", flush=True)

    rng = random.Random(args.seed)
    opt_step = 0
    micro = 0
    accum_loss = 0.0
    accum_n = 0
    run_start = time.time()
    stopped = False
    epochs_done = 0.0

    for epoch in range(int(math.ceil(args.epochs))):
        order = list(range(len(rows)))
        rng.shuffle(order)
        for j, idx in enumerate(order):
            row = rows[idx]
            image = read_image(root, row)
            try:
                inputs, n_prompt = training_inputs(processor, family, row, image)
            except Exception as exc:
                print(f"skip sample {idx}: build inputs failed: {type(exc).__name__}: {exc}", flush=True)
                continue
            inputs = inputs.to(model.device) if hasattr(inputs, "to") else inputs
            t1 = time.time()
            out = model(**inputs)
            loss = out.loss
            (loss / args.grad_accum).backward()
            accum_loss += float(loss.detach())
            accum_n += 1
            micro += 1

            flush = (micro % args.grad_accum == 0) or (j == len(order) - 1)
            if flush:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                lr = lr_at(opt_step)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                mean_loss = accum_loss / max(accum_n, 1)
                accum_loss = 0.0
                accum_n = 0
                epochs_done = epoch + (j + 1) / len(order)
                if opt_step % max(1, args.logging_steps) == 0 or flush:
                    print(
                        f"step {opt_step}/{total_opt_steps} | epoch {epochs_done:.3f} | "
                        f"loss {mean_loss:.4f} | lr {lr:.2e} | {time.time() - t1:.1f}s/micro-step | "
                        f"peak_ram {rss_gb()} GB",
                        flush=True,
                    )
                if args.save_steps and opt_step % args.save_steps == 0:
                    save_adapter()
                if deadline is not None and time.time() > deadline and opt_step > 0:
                    print(
                        f"Time budget ({args.time_budget_min} min) reached at step {opt_step}; "
                        "stopping training and saving the adapter.",
                        flush=True,
                    )
                    stopped = True
                    break
        if stopped:
            break

    save_adapter()
    print(
        json.dumps(
            {
                "tag": tag,
                "model": args.model,
                "steps": opt_step,
                "epochs_done": round(epochs_done, 3),
                "elapsed_seconds": round(time.time() - run_start, 1),
                "peak_ram_gb": rss_gb(),
                "stopped_by_budget": stopped,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
