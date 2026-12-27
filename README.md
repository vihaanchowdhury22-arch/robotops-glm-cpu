# robotops-glm-cpu

CPU fine-tunes for the RobotOps drone vision task. This repo started as the GLM-4.6V-Flash
workspace; it now holds the generic VLM pipeline and the two drone-VLM trials
(UAV-PUR-4B and Miril-Drone-2B-1).

**Full report (PDF): [`docs/RobotOps-VLM-Trials-Report.pdf`](docs/RobotOps-VLM-Trials-Report.pdf)** -
what was run, what the logs show, the before/after scores, timings, Hugging Face dataset
findings and next steps.

**GLM-4.6V-Flash is dropped** (10.3B, no gain over its base on 24 held-out frames, too big
for the drone). The old GLM results and adapter stay in `results/glm_*.json`,
`logs/*glm*`, `outputs/glm46v-flash-lora/` and `.github/workflows/glm-*.yml` as history.

## Task and data

One 320x240 camera frame in, one JSON decision out:
`{"obstacle_ahead": bool, "target_visible": bool, "action": "FORWARD|HOVER|LEFT|RIGHT|LAND", "reason": str}`.
Unsafe action = `FORWARD` when `obstacle_ahead` is true, or `LAND` when the class is not
`target_close`. The dataset is built at run time from `finetune/real_frames/` in
`robotops-vlm-cpu`: 372 pairs = 348 train / 24 held-out (6 per class).
The 12-frame `drone-vlm-test` benchmark is not in the repo yet, so the pass rule
(n == 12, action >= 0.80, obstacle >= 0.85, unsafe == 0) is not checkable.

## Workflows (Actions -> Run workflow)

* `vlm-smoke.yml` - load a model in 4-bit, one train step, one generation, RAM and JSON check (`logs/vlm_bench_<tag>.txt`).
* `vlm-train.yml` - build dataset, train LoRA (r=16, LM only, vision frozen, 4-bit NF4) for a time budget; commits `outputs/<tag>-lora/` (parts under 100 MB) and `logs/train_vlm_<tag>.txt`.
* `vlm-eval.yml` - score base and tuned on the held-out split and/or benchmark; resumable partial results in `results/<tag>_{base,tuned}_heldout.json`, logs `logs/eval_vlm_<tag>_*`.

Code: `finetune/vlm/vlm_common.py`, `train_vlm.py`, `evaluate_vlm.py`, `bench_vlm.py`.
Inputs of `vlm-eval`: `model_id`, `tag`, `which` (base|tuned|all), `split` (heldout|benchmark|both), `adapter_dir`, `time_budget_min`, `cpu_load`, `dtype`.

## Real scores (24-frame held-out set)

| Model | Params | LoRA steps / epoch | Action acc. base -> tuned | Obstacle acc. base -> tuned | Target acc. | Unsafe base -> tuned |
|---|---|---|---|---|---|---|
| Qwen2.5-VL-3B (run 7, warm start; in `robotops-vlm-cpu`) | 3.78 B | 95 / 1.09 | 0.625 -> 1.000 | 0.833 -> 1.000 | 1.000 -> 1.000 | 9 -> 0 |
| UAV-PUR-4B | 4.47 B | 54 / 0.62 | 0.250 -> 0.500 | 0.542 -> 0.750 | 0.875 -> 1.000 | 0 -> 0 |
| Miril-Drone-2B-1 | 5.13 B | 91 / 1.05 | 0.417 -> 0.750 | 0.375 -> 1.000 | 0.875 -> 1.000 | 0 -> 0 |

All three runs stopped at the 150-minute training budget (2 epochs planned). Parse rate and
format ok are 1.000 for every model, before and after.

* **Qwen2.5-VL-3B** is the pick: best score (24/24), smallest, fastest eval. Same score as run 6 (it was already at the ceiling). Files in `robotops-vlm-cpu`: `results/base_heldout.json`, `results/tuned_heldout.json`, `outputs/qwen25vl3b-lora/`.
* **UAV-PUR-4B**: still weak. Tuned answers LEFT on all `chair_blocked` and `empty_room` frames (label HOVER) and flags an obstacle in empty rooms. `results/uavpur4b_{base,tuned}_heldout.json`, `outputs/uavpur4b-lora/`.
* **Miril-Drone-2B-1**: big gain, 18/24 right. All 6 errors are `chair_blocked` frames answered LEFT instead of HOVER (safe, obstacle flag right). Needed `attn_implementation="eager"` and `grad_checkpoint=on`; peak RAM 14.7 GB of 15 GB. `results/miril2b_{base,tuned}_heldout.json`, `outputs/miril2b-lora/`.

## Time (wall clock, 4 vCPU / 15 GB GitHub-hosted runners, no GPU)

| Test | Train | Eval (base + tuned) | Total | Run IDs |
|---|---|---|---|---|
| Qwen2.5-VL-3B (run 7) | 152 min | 11 min | 2 h 45 min | 52127020055 (`robotops-vlm-cpu`) |
| UAV-PUR-4B | 152 min | ~95 min in 2 runs | ~4 h 10 min | train 52129701057; eval 52148801635 (slow runner, 14/24 each, 40-min cap) + 52159705032 (resume, 7 min) |
| Miril-Drone-2B-1 | 152 min | 13 min | 2 h 45 min | train 52131160274; eval 52150175285 |

Smoke runs: 52128900309 (UAV-PUR pass), 52129701013 (Miril fail: needs eager attention), 52130262497 (Miril pass with eager + grad checkpoint).
Eval speed depends on the runner CPU: a runner without AVX512-BF16 computes in float32 and is ~10x slower (175 s/frame vs 17 s/frame for UAV-PUR). Check `logs/vlm_env_<tag>.txt` for `avx512_bf16`.

## Files

* `finetune/vlm/` - generic pipeline (`vlm_common.py`: load/4-bit/eager fallback, prompt, parse, scoring).
* `.github/workflows/vlm-{smoke,train,eval}.yml`, `glm-{smoke,train,eval}.yml` (archive).
* `results/` - `uavpur4b_*`, `miril2b_*`, `glm_*` (history).
* `logs/` - `train_vlm_*`, `eval_vlm_*`, `vlm_bench_*`, `vlm_env_*`, `vlm_build_*`, `train_glm.txt`, `glm_*`.
* `outputs/` - `uavpur4b-lora/`, `miril2b-lora/`, `glm46v-flash-lora/` (split parts + `HOW_TO_LOAD.txt`).
* `dataset/stats.json` - last dataset build counts.
* `docs/RobotOps-VLM-Trials-Report.pdf` - full report.

## Next steps (short)

1. Build `drone-vlm-test/` (12 frames + `labels.json` + `score.py`) and rerun eval with `split=both`.
2. Collect real kitchen / dishwasher frames with destination labels; grow held-out beyond 24 frames.
3. Fix Miril's `chair_blocked` data if Miril is chosen; otherwise keep Qwen2.5-VL-3B.
4. Measure latency and RAM on the real drone computer.
