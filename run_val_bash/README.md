# Unified Evaluation Entrypoint

Use one script for all model/benchmark combinations:

```bash
cd /storage/code/xxx/VLMEvalKit
bash run_val_bash/run_eval.sh --help
```
```bash
bash run_val_bash/run_eval.sh \
  --models "HY-Embodied-0.5-X MiMo-Embodied-7B" \
  --data "CV-Bench-2D CV-Bench-3D DA-2K EmbSpatialBench ERQA RefSpatial RefSpatial-Expand-Bench RoboSpatialHome ShareRobot-Affordance Where2Place RealWorldQA MVBench_8frame EgoPlan-Bench2 RoboBench-MCQ ShareRobot-Trajectory"
```
REUSE=0 rerun
LMUData=/storage/dataset/VLM/LMUData
export LMUData=/storage/dataset/VLM/LMUData
export HF_HOME=/storage/dataset/VLM/huggingface
export HUGGINGFACE_HUB_CACHE=/storage/dataset/VLM/huggingface/hub
## Presets

```bash
bash run_val_bash/run_eval.sh --list-presets
```

- `embodied-missing`: `HY-Embodied-0.5-X` and `MiMo-Embodied-7B` on core robot/spatial benchmarks plus `MVBench_8frame` and new robotics benchmarks.
- `embodied-core`: `HY-Embodied-0.5-X` and `MiMo-Embodied-7B` on core robot/spatial benchmarks.
- `robot-core`: `RynnBrain-*` and `RoboBrain2-*` on core robot/spatial benchmarks.
- `core`: core robot/spatial benchmarks only; provide models with `--models`.
- `sparse`: `RealWorldQA` and `MVBench_8frame`; provide models with `--models`.
- `new-robotics`: `EgoPlan-Bench2`, `RoboBench-MCQ`, and `ShareRobot-Trajectory`; provide models with `--models`.
- `realworldqa`: `RealWorldQA`; provide models with `--models`.
- `mvbench`: `MVBench_8frame`; provide models with `--models`.
- `qwen-sparse`: qwen3-vl API models on `RealWorldQA` and `MVBench_8frame`.

## Examples

Run the missing HY/MiMo jobs:

```bash
bash run_val_bash/run_eval.sh --preset embodied-missing
```

Smoke test one model on two benchmarks:

```bash
bash run_val_bash/run_eval.sh \
  --models "HY-Embodied-0.5-X" \
  --data "CV-Bench-2D CV-Bench-3D"
```

Run arbitrary local models and benchmarks:

```bash
CUDA_VISIBLE_DEVICES=0,1 bash run_val_bash/run_eval.sh \
  --models "MiMo-Embodied-7B RynnBrain-8B" \
  --data "RealWorldQA RefSpatial"
```

Run qwen API models:

```bash
bash run_val_bash/run_eval.sh \
  --api-mode \
  --models "qwen3-vl-8b-thinking" \
  --preset sparse
```

Run the new robotics TSV benchmarks:

```bash
bash run_val_bash/run_eval.sh \
  --api-mode \
  --models "qwen3-vl-8b-thinking" \
  --preset new-robotics
```

Useful overrides:

```bash
MAX_PARALLEL=2 JOBS_PER_GPU=1 bash run_val_bash/run_eval.sh --preset embodied-core
REUSE=0 bash run_val_bash/run_eval.sh --models "HY-Embodied-0.5-X" --data "RealWorldQA"
JUDGE=exact_matching bash run_val_bash/run_eval.sh --models "HY-Embodied-0.5-X" --data "RefSpatial"
```
