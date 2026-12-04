# GEAR-VLA

**Learning Geometry-Aware Action Representations for Generalizable Robotic Manipulation**

[Project page](https://babynabeauty.github.io/gear-vla-p/) · [Paper](https://arxiv.org/abs/2606.08530) · [Models](#models) · [Vision-language dataset](https://huggingface.co/datasets/yuanzhang/GEAR-VLA-Dataset)

GEAR-VLA combines a vision-language backbone with multi-view 3D features and a flow-matching action expert. This repository provides PyTorch code for policy fine-tuning, serving, and evaluation on LIBERO.

[Fine-tune on your own robot data](examples/custom_robot/README.md) · [Deploy your checkpoint](docs/remote_inference.md) · [LIBERO scripts](examples/libero/README.md#suite-scripts) · [中文微调与部署指南](docs/finetuning_zh.md)

![GEAR-VLA connects the 2D and 3D vision encoders to the language model and the action expert.](https://huggingface.co/yuanzhang/GEAR-VLA/resolve/fef3809caab42dd736515354b355495459768763/images/gear-vla-overview.png)

## Models

| Model | Use | Weights |
| --- | --- | --- |
| GEAR-VLA Base (`gear_vla_base`) | Pretrained vision-language-action policy for fine-tuning | [Hugging Face](https://huggingface.co/yuanzhang/GEAR-VLA/tree/main/gear_vla_base) |
| GEAR-VLA-9B | Vision-language backbone, tokenizer and processor used by training and serving | [Hugging Face](https://huggingface.co/yuanzhang/GEAR-VLA/tree/fef3809caab42dd736515354b355495459768763) |

## Installation

The GPU training commands below target a Linux CUDA host. Clone the repository and install the model dependencies in a Python 3.10 or 3.11 environment.

```bash
git clone https://github.com/babynabeauty/GEAR-VLA.git
cd GEAR-VLA
python -m pip install -e .
python -m pip install -r requirements/vggt.txt
```

For fine-tuning, also install `python -m pip install -e ".[rlds,distributed]"`. For a separate robot process, install the [lightweight client](packages/gear-vla-client/README.md).

The recorded LIBERO training run used **8 × NVIDIA A800-SXM4 with 80 GB per GPU**, CUDA 12.4, PyTorch 2.6.0, bfloat16 and DeepSpeed ZeRO-3. These figures describe the training hardware. Peak memory and minimum inference memory have not been measured for this release. Demonstration conversion and normalization can run on CPU. [Training record](docs/libero_historical_run.json)

Training and serving use the GEAR-VLA-9B vision-language backbone, tokenizer, and processor. Download the pinned backbone once.

```bash
python scripts/download_backbone.py
```

## Fine-tune on your own data

Use `my_robot` to fine-tune Base on your demonstrations. The template covers a seven-joint arm recorded at 20 Hz with an external camera and a wrist camera. Place TFDS/RLDS episodes under `data/my_robot/` or use the included NPZ converter. The training recipe uses a frozen dual-frame LAPA tokenizer at `artifacts/lapa/tokenizer.ckpt`. [Custom robot template and input fields](examples/custom_robot/README.md)

Download GEAR-VLA Base, compute statistics from your demonstrations, then start the eight-GPU fine-tune.

```bash
hf download yuanzhang/GEAR-VLA gear_vla_base/model.safetensors gear_vla_base/config.json --local-dir checkpoints
python scripts/compute_norm_stats.py --config my_robot
torchrun --standalone --nproc-per-node=8 scripts/train.py --config my_robot
```

## Run a policy

After the first checkpoint is saved at step 5000, serve your training run. The server loads the latest saved step and its paired statistics. Add `--step 5000` to select that checkpoint explicitly.

```bash
python scripts/serve_policy.py --config my_robot --run-dir runs/my_robot
```

Send an example observation from a second terminal. The client prints `(30, 7)` for the predicted action chunk. [Remote deployment and observation fields](docs/remote_inference.md#send-one-observation)

```bash
python -m pip install ./packages/gear-vla-client
python examples/custom_robot/client.py
```

## Fine-tune on LIBERO

Convert the official HDF5 demonstrations once, then choose a suite to fine-tune Base and evaluate your checkpoint. All five presets use statistics computed from the five demonstration suites. [Download and convert the demonstrations](examples/libero/README.md#1-prepare-the-training-inputs)

| Suite | Training preset | Fine-tune | Evaluate |
| --- | --- | --- | --- |
| LIBERO-Spatial | `gear_vla_libero_spatial` | [spatial/finetune.sh](examples/libero/spatial/finetune.sh) | [spatial/evaluate.sh](examples/libero/spatial/evaluate.sh) |
| LIBERO-Object | `gear_vla_libero_object` | [object/finetune.sh](examples/libero/object/finetune.sh) | [object/evaluate.sh](examples/libero/object/evaluate.sh) |
| LIBERO-Goal | `gear_vla_libero_goal` | [goal/finetune.sh](examples/libero/goal/finetune.sh) | [goal/evaluate.sh](examples/libero/goal/evaluate.sh) |
| LIBERO-Long | `gear_vla_libero_long` | [long/finetune.sh](examples/libero/long/finetune.sh) | [long/evaluate.sh](examples/libero/long/evaluate.sh) |
| LIBERO-90 | `gear_vla_libero_90` | [90/finetune.sh](examples/libero/90/finetune.sh) | [90/evaluate.sh](examples/libero/90/evaluate.sh) |

Run the suite’s evaluation script with `--serve` to load its latest checkpoint. Run the same script in a second terminal to evaluate that suite. If the simulator is on a separate machine, add `--host model-host` to the simulator command. [Simulator setup and example commands](examples/libero/README.md#run-the-evaluation)

## Evaluation

The GEAR-VLA paper reports success rates for four standard LIBERO suites. [Paper, Table 8](https://arxiv.org/pdf/2606.08530v2#page=16)

| Spatial | Object | Goal | Long | Four-suite average |
| ---: | ---: | ---: | ---: | ---: |
| 99.7% | 99.8% | 98.4% | 96.8% | **98.7%** |

For **LIBERO-Plus**, the paper reports **88.7%** average zero-shot success across seven perturbation settings. [Paper, Table 9](https://arxiv.org/pdf/2606.08530v2#page=17)

In a separate project evaluation, **83 of 90 LIBERO-90 rollouts succeeded (92.22%)**. [Five-suite project results](docs/libero_results.md#five-suite-project-evaluation)

## Examples

- [LIBERO](examples/libero/README.md) trains a policy and evaluates it in simulation.
- [SPPRO](examples/sppro/README.md) runs offline inference from an observation file.
- [Custom robot data](examples/custom_robot/README.md) walks through single-arm data preparation, fine-tuning, and a first inference request.

## Citation and license

Cite the [GEAR-VLA paper](https://arxiv.org/abs/2606.08530) when using this work. GitHub's **Cite this repository** menu provides the citation.

GEAR-VLA code is distributed under [Apache-2.0](LICENSE). Included third-party components retain their [respective licenses](THIRD_PARTY_NOTICES.md). The model card lists the terms for the [9B weights](https://huggingface.co/yuanzhang/GEAR-VLA).
