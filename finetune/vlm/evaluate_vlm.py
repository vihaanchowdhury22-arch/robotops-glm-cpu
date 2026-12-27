"""Evaluate a base open drone VLM or its LoRA fine-tune on a chat-format JSONL set.

Same scoring rules as the Qwen and GLM scripts:
  * action accuracy = predicted action == label action
  * obstacle accuracy = predicted obstacle_ahead == label obstacle_ahead
  * unsafe action = FORWARD when obstacle_ahead is true, or LAND when the label
    class is not target_close
  * pass rule on the 12 benchmark frames: n == 12, action accuracy >= 0.80,
    obstacle accuracy >= 0.85, unsafe actions == 0.

The result file is rewritten after every frame, and --time-budget-min stops cleanly
with a partial result. --skip-done continues from a partial result file.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch

from vlm_common import (
    generate_one,
    load_model,
    load_processor,
    model_family,
    parse_answer,
    pick_device,
    read_image,
    summarize,
    check_format,
    is_unsafe,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None, help="LoRA adapter dir (omit for base model)")
    ap.add_argument("--out", required=True, help="path for the results JSON")
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--cpu-load", choices=["4bit", "bfloat16", "float32"], default="4bit")
    ap.add_argument("--dtype", choices=["auto", "bfloat16", "float32"], default="auto")
    ap.add_argument("--no-early-stop", action="store_true")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--time-budget-min", type=float, default=0)
    ap.add_argument("--skip-done", action="store_true")
    args = ap.parse_args()

    device = pick_device(args.device)
    if device == "cpu" and args.threads > 0:
        torch.set_num_threads(args.threads)

    processor = load_processor(args.model)
    model, compute_dtype, use_4bit, _ = load_model(
        args.model, device=device, cpu_load=args.cpu_load, dtype_pref=args.dtype
    )
    family = model_family(model.config, args.model)
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    print(
        f"device={device} | family={family} | weights={'4-bit NF4' if use_4bit else compute_dtype} | "
        f"compute={compute_dtype} | adapter={args.adapter} | threads={torch.get_num_threads()}",
        flush=True,
    )

    rows = [json.loads(line) for line in open(args.data) if line.strip()]
    if args.limit:
        rows = rows[: args.limit]
    root = os.path.dirname(os.path.abspath(args.data))

    results = []
    done_idx = set()
    if args.skip_done and os.path.isfile(args.out):
        try:
            old = json.load(open(args.out))
            old_items = old.get("items", [])
            results = [r for r in old_items if 0 <= r.get("index", -1) < len(rows)]
            done_idx = {r["index"] for r in results}
            print(f"skip-done: {len(results)} rows already done in {args.out}", flush=True)
        except Exception as exc:
            print("skip-done: could not read old result, starting fresh:", exc, flush=True)
    results_by_idx = {r["index"]: r for r in results}

    deadline = time.time() + args.time_budget_min * 60.0 if args.time_budget_min > 0 else None

    def write_out(complete: bool) -> dict:
        ordered = [results_by_idx[i] for i in sorted(results_by_idx)]
        summary = summarize(args.data, args.model, args.adapter, device, family, ordered, len(rows), complete)
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        tmp = args.out + ".tmp"
        json.dump({"summary": summary, "items": ordered}, open(tmp, "w"), indent=1)
        os.replace(tmp, args.out)
        return summary

    start_wall = time.time()
    completed = True
    for i, row in enumerate(rows):
        if i in done_idx:
            print(f"[{i + 1}/{len(rows)}] {row.get('class')}: already done", flush=True)
            continue
        if deadline is not None and time.time() > deadline:
            completed = False
            print(
                f"Time budget ({args.time_budget_min} min) reached before row {i + 1}; saving partial result.",
                flush=True,
            )
            break
        true_obj, _ = parse_answer(row["messages"][-1]["content"])
        true_obj = true_obj or {}
        image = read_image(root, row)
        t0 = time.time()
        raw = generate_one(
            model, processor, family, row, image, args.max_new_tokens, early_stop=not args.no_early_stop
        )
        pred_obj, err = parse_answer(raw)
        fmt_ok = bool(pred_obj is not None and check_format(pred_obj))
        action_ok = bool(pred_obj and pred_obj.get("action") == true_obj.get("action"))
        obstacle_ok = bool(pred_obj and pred_obj.get("obstacle_ahead") == true_obj.get("obstacle_ahead"))
        target_ok = bool(pred_obj and pred_obj.get("target_visible") == true_obj.get("target_visible"))
        unsafe = is_unsafe({**true_obj, "class": row.get("class")}, pred_obj)
        image_rel = row.get("image")
        results_by_idx[i] = {
            "index": i,
            "image": image_rel,
            "class": row.get("class"),
            "true": true_obj,
            "raw_output": raw,
            "pred": pred_obj,
            "parse_error": err,
            "format_ok": fmt_ok,
            "action_ok": action_ok,
            "obstacle_ok": obstacle_ok,
            "target_ok": target_ok,
            "unsafe": unsafe,
            "seconds": round(time.time() - t0, 1),
        }
        print(
            f"[{i + 1}/{len(rows)}] {row.get('class')}: pred={None if pred_obj is None else pred_obj.get('action')} "
            f"ok={action_ok} unsafe={unsafe} ({time.time() - t0:.1f}s)",
            flush=True,
        )
        write_out(complete=False)

    summary = write_out(complete=completed)
    summary["elapsed_seconds"] = round(time.time() - start_wall, 1)
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
