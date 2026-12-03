# LIBERO

Fine-tune GEAR-VLA Base on LIBERO demonstrations and evaluate the checkpoint saved by your run. Run all commands from the GEAR-VLA repository root. The training launcher uses eight CUDA GPUs by default. The simulator setup targets x86-64 Linux with Python 3.10. [Training launcher](run_post_training.sh) · [Five-suite evaluation script](run_all_suites.sh) · [中文指南](../../docs/libero_tutorial_zh.md#运行评测)

## Fine-tune

### 1. Prepare the training inputs

Follow [Installation](../../README.md#installation) on the training host. Download GEAR-VLA Base and supply these training inputs.

```bash
hf download yuanzhang/GEAR-VLA gear_vla_base/model.safetensors gear_vla_base/config.json --local-dir checkpoints
```

| Input | Location | Expected contents |
| --- | --- | --- |
| LIBERO demonstrations | `data/libero_abs_rlds/` | Absolute-pose TFDS/RLDS episodes with a `train` split. Each suite directory contains `dataset_info.json` and TFRecord shards, for example `libero_spatial/1.0.0/`. |
| Frozen LAPA tokenizer | `artifacts/lapa/tokenizer.ckpt` | The compatible dual-frame tokenizer used to generate latent-action training targets. Supply it separately. |

The general recipe selects `libero_spatial`, `libero_object`, `libero_goal`, `libero_10`, and `libero_90`. Each step provides `observation.image` and `observation.wrist_image`, reached state (XYZ, rotation vector, two finger positions), a seven-value absolute action (XYZ, rotation vector, gripper command), and `language_instruction` at step or episode level. Convert delta commands to absolute controller targets before using this adapter. The public GEAR-VLA vision-language dataset contains question-answering and grounding examples. [LIBERO decoder](../../src/gear_vla/datasets/libero_rlds.py) · [Training preset](../../configs/stage2/gear_vla_libero.yaml)

### 2. Compute statistics and train

```bash
python scripts/compute_norm_stats.py --config gear_vla_libero
examples/libero/run_post_training.sh
```

The statistics command writes `artifacts/libero/norm_stats.json` using the recipe's 20 Hz demonstrations and 30 Hz model targets. The first saved checkpoint is `runs/gear_vla_libero/5000/model.safetensors` with its own `assets/libero/norm_stats.json`. To train a single suite, use a preset such as `examples/libero/run_post_training.sh stage2 gear_vla_libero_spatial`. The supplied single-suite presets share statistics computed across all five suites. [Training presets](../../configs/README.md#training)

Resume an interrupted run with `examples/libero/run_post_training.sh --resume-step 5000` and its complete numbered training directory.

## Run the evaluation

**Model host.** Once training has saved a step, serve your own checkpoint. The server loads the latest saved step and its statistics. Append `--step 5000` to select that step.

```bash
python scripts/serve_policy.py --config gear_vla_libero --run-dir runs/gear_vla_libero
```

**Simulator host, once.** The launcher defaults to headless OSMesa rendering. On Ubuntu, install the `libosmesa6` system package if it is missing. Then prepare the LIBERO checkout and its Python environment. Rerun setup after moving the checkout to regenerate local asset paths. [MuJoCo rendering backends](https://mujoco.readthedocs.io/en/latest/programming/rendering.html)

```bash
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git ../LIBERO
examples/libero/setup.sh ../LIBERO
```

**Simulator host, each evaluation.** Keep the model server running. The first command checks the connection with a two-step rollout. The second runs all five suites.

```bash
examples/libero/run_evaluation.sh smoke
examples/libero/run_all_suites.sh
```

The scripts connect to `127.0.0.1:7000` by default. On separate hosts, append `--host model-host` to the smoke command and pass the model hostname as the first argument to `run_all_suites.sh`. The full evaluation runs one rollout per task with seed 7 and writes per-suite records and `runs/libero_eval/summary.json` for the served checkpoint. [Reported benchmark results](../../docs/libero_results.md)

## Try training and inference on CPU

These tests use generated examples and a small model for a two-step fine-tune, checkpoint loading, and WebSocket inference.

```bash
python -m pip install -e ".[dev]" -e ./packages/gear-vla-client
python -m pytest -q tests/training/test_stage2_smoke.py tests/serving/test_websocket_roundtrip.py
```
