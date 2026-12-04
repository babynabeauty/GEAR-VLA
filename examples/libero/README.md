# LIBERO

Run these commands from the GEAR-VLA repository root. Fine-tuning uses eight CUDA GPUs by default. The simulator setup targets x86-64 Linux with Python 3.10. [中文指南](../../docs/finetuning_zh.md#运行评测)

## Suite scripts

Each training script fine-tunes Base on the named suite. Use its paired evaluation script with `--serve` on the model host and run it again on the simulator to evaluate that suite.

| Suite | Training preset | Fine-tune | Evaluate |
| --- | --- | --- | --- |
| LIBERO-Spatial | `gear_vla_libero_spatial` | [spatial/finetune.sh](spatial/finetune.sh) | [spatial/evaluate.sh](spatial/evaluate.sh) |
| LIBERO-Object | `gear_vla_libero_object` | [object/finetune.sh](object/finetune.sh) | [object/evaluate.sh](object/evaluate.sh) |
| LIBERO-Goal | `gear_vla_libero_goal` | [goal/finetune.sh](goal/finetune.sh) | [goal/evaluate.sh](goal/evaluate.sh) |
| LIBERO-Long | `gear_vla_libero_long` | [long/finetune.sh](long/finetune.sh) | [long/evaluate.sh](long/evaluate.sh) |
| LIBERO-90 | `gear_vla_libero_90` | [90/finetune.sh](90/finetune.sh) | [90/evaluate.sh](90/evaluate.sh) |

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

Download the official demonstrations and convert all five suites on CPU. Run from the GEAR-VLA checkout with the `rlds` extra installed. If you already have the official `*_demo.hdf5` files, pass the directory containing the suite folders to the second command. [Official demonstrations](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets) · [Converter](convert_data.py)

```bash
hf download yifengzhu-hf/LIBERO-datasets --repo-type dataset --local-dir data/libero_hdf5
python examples/libero/convert_data.py data/libero_hdf5
```

Each suite gets its own TFDS `train` split under `data/libero_abs_rlds/<suite>/1.0.0/`. Long uses the source name `libero_10`. To convert one suite, append `--suite libero_spatial`. For a new export of a completed suite, choose a fresh `--output-dir`.

Each output step contains both camera images, the reached grip-site pose and finger positions, and the absolute XYZ, rotation vector and gripper command. The converter computes the grip-site pose from each demonstration’s Panda model and recorded joint positions. It applies the controller’s recorded action scaling at the pre-action pose and stores the resulting target with the post-action frame. A zero rotation command holds the preceding orientation goal. Conversion starts at the first observed turn and reports episodes with no reconstructible goal. [Official recording loop](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e/scripts/create_dataset.py#L164) · [OSC goal update](https://github.com/ARISE-Initiative/robosuite/blob/v1.4.0/robosuite/controllers/osc.py#L235) · [Training decoder](../../src/gear_vla/datasets/libero_rlds.py)

### 2. Compute statistics and train

Compute the shared statistics once with any suite preset. This reads demonstrations from all five suites and writes `artifacts/libero/norm_stats.json`. Then run your suite’s fine-tuning script. For Spatial, run these commands.

```bash
python scripts/compute_norm_stats.py --config gear_vla_libero_spatial
examples/libero/spatial/finetune.sh
```

Spatial trains on `libero_spatial` and writes its first weights to `runs/gear_vla_libero_spatial/5000/model.safetensors` with `assets/libero/norm_stats.json` alongside them. Each suite has its own run directory under `runs/<training preset>/`. Resume from a saved step with `examples/libero/spatial/finetune.sh --resume-step 5000`.

For a separate experiment, run `examples/libero/spatial/finetune.sh --exp-name trial2`. Serve it with `examples/libero/spatial/evaluate.sh --serve --exp-name trial2`. The training and serving commands accept the same suite preset.

## Run the evaluation

**Model host.** Run the evaluation script from the same row as your training script with `--serve`. It loads the latest saved step from that suite’s run directory and the statistics bundled with it. Append `--step 5000` to select a step or `--checkpoint` followed by the directory of a copied checkpoint. For Spatial, start the server and keep it running.

```bash
examples/libero/spatial/evaluate.sh --serve
```

**Simulator host, once.** The launcher defaults to headless OSMesa rendering. On Ubuntu, install the `libosmesa6` system package if it is missing. Then prepare the LIBERO checkout and its Python environment. Rerun setup after moving the checkout to regenerate local asset paths. [MuJoCo rendering backends](https://mujoco.readthedocs.io/en/latest/programming/rendering.html)

```bash
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git ../LIBERO
examples/libero/setup.sh ../LIBERO
```

**Simulator host, each evaluation.** Run that suite’s evaluation script in a second terminal. For Spatial, this runs its ten tasks.

```bash
examples/libero/spatial/evaluate.sh
```

The default server is `127.0.0.1:7000`. On separate hosts, append `--host model-host` to the simulator command. Each evaluation runs one rollout per task with seed 7 and saves `episodes.jsonl` and `summary.json` under `runs/libero/<suite>/<timestamp>/`. Long uses the simulator ID `libero_10`. [Five-suite project results](../../docs/libero_results.md#five-suite-project-evaluation)

## Try training and inference on CPU

These tests use generated examples and a small model for a two-step fine-tune, checkpoint loading, and WebSocket inference.

```bash
python -m pip install -e ".[dev]" -e ./packages/gear-vla-client
python -m pytest -q tests/training/test_stage2_smoke.py tests/serving/test_websocket_roundtrip.py
```
