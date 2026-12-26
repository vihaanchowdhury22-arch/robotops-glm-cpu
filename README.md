# robotops-glm-cpu

GLM-4.6V-Flash 4-bit QLoRA CPU run for the RobotOps drone vision task (temporary compute workspace).

This repo holds only the GitHub Actions workflows. At run time they fetch:
* `finetune/glm/*.py`, `finetune/build_dataset.py` and `finetune/real_frames/` from `vihaanchowdhury22-arch/robotops-vlm-cpu` (branches `glm` and `main`).

Workflows (Actions -> Run workflow):
* `glm-smoke.yml` - real CPU benchmark of zai-org/GLM-4.6V-Flash 4-bit on one runner; writes `logs/glm_bench.txt`.
* `glm-train.yml` - build dataset, train 4-bit QLoRA (LoRA r=16, vision tower frozen), save split adapter to `outputs/glm46v-flash-lora/`.
* `glm-eval.yml` - score base and tuned on the 24-frame held-out split and the 12-frame benchmark when `drone-vlm-test/` exists; resumable partial results in `results/glm_*.json`.
