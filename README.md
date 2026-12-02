# GEAR-VLA

**Learning Geometry-Aware Action Representations for Generalizable Robotic Manipulation**

[Project page](https://babynabeauty.github.io/gear-vla-p/) · [Paper](https://arxiv.org/abs/2606.08530) · [Model weights](https://huggingface.co/yuanzhang/GEAR-VLA) · [Dataset](https://huggingface.co/datasets/yuanzhang/GEAR-VLA-Dataset)

GEAR-VLA combines a vision-language backbone with multi-view 3D features and a flow-matching action expert. This repository provides PyTorch code for policy fine-tuning, serving, and evaluation on LIBERO.

[Fine-tune on LIBERO demonstrations](examples/libero/README.md#fine-tune) · [Deploy a LIBERO policy](docs/remote_inference.md) · [中文微调与部署指南](docs/libero_tutorial_zh.md)

![GEAR-VLA connects the 2D and 3D vision encoders to the language model and the action expert.](https://huggingface.co/yuanzhang/GEAR-VLA/resolve/fef3809caab42dd736515354b355495459768763/images/gear-vla-overview.png)

## Models

| Model | Use | Weights |
| --- | --- | --- |
| GEAR-VLA-9B | Embodied vision-language inference and backbone initialization | [Download on Hugging Face](https://huggingface.co/yuanzhang/GEAR-VLA) |
| LIBERO training warm start | Initialization for joint training and all five suite-specific recipes | Step 270000, 13 BF16 Safetensors shards. [Artifact manifest](configs/artifact_manifest.yaml) |
| GEAR-VLA-LIBERO | Policy used for the five-suite evaluation | Supply the final policy and its matching `norm_stats.json`. |

The LIBERO policy uses two camera views and an end-effector state to predict a one-second action chunk at 30 Hz. The simulator client executes the first 15 actions before requesting a new prediction. See the [LIBERO example](examples/libero/README.md) for artifact paths and the observation format.

## Installation

Clone the repository and install the model dependencies in a Python 3.10 or 3.11 environment.

```bash
git clone https://github.com/babynabeauty/GEAR-VLA.git
cd GEAR-VLA
python -m pip install -e .
python -m pip install -r requirements/vggt.txt
```

For fine-tuning, also install `python -m pip install -e ".[rlds,distributed]"`. For a separate robot process, install the [lightweight client](packages/gear-vla-client/README.md).

## Run a policy

Place the backbone in `checkpoints/gear_vla_9b/`. Put the evaluated policy and its matching `norm_stats.json` in `checkpoints/gear_vla_libero/`. For sharded Safetensors, keep `model.safetensors.index.json` and all shards together. The same command also accepts a directory containing `model.safetensors` or `model.pt`.

```bash
python scripts/serve_policy.py --config gear_vla_libero --checkpoint checkpoints/gear_vla_libero
```

The server listens on port 7000. To verify a deployment, send one observation from a second terminal or machine and inspect the returned action chunk. [Remote inference walkthrough](docs/remote_inference.md#send-one-observation)

To load the same policy in Python:

```python
from gear_vla.policies.policy_config import get_policy_config
from gear_vla.policies.policy_factory import create_trained_policy

policy = create_trained_policy(
    config=get_policy_config("gear_vla_libero"),
    checkpoint_path="checkpoints/gear_vla_libero",
)
```

## Fine-tune on LIBERO

The `gear_vla_libero_finetune` preset starts from a full VLA checkpoint and fine-tunes the action expert, a state projector, and selected backbone modules. Prepare absolute-pose RLDS demonstrations, the base policy, and the LAPA tokenizer. Then compute the statistics and launch the eight-GPU recipe. [Step-by-step fine-tuning guide](examples/libero/README.md#fine-tune)

```bash
python scripts/compute_norm_stats.py --config gear_vla_libero_finetune
examples/libero/run_post_training.sh
```

To serve step 5000 with the statistics saved by this run, use the training directory.

```bash
python scripts/serve_policy.py --config gear_vla_libero_finetune --run-dir runs/gear_vla_libero_finetune --step 5000
```

Omit `--step 5000` to serve the latest saved checkpoint. [Deployment guide](docs/remote_inference.md#serve-your-training-checkpoint)

For a single suite, choose `gear_vla_libero_spatial`, `gear_vla_libero_object`, `gear_vla_libero_goal`, `gear_vla_libero_long`, or `gear_vla_libero_90`. The [preset guide](configs/README.md) lists their warm starts and objectives.

## Evaluation

All five LIBERO suites used the same policy checkpoint. The overall score pools all 130 rollouts. Giving each suite equal weight yields a mean success rate of **94.44%**.

| Spatial | Object | Goal | Long | LIBERO-90 | Overall (all rollouts) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10/10 | 10/10 | 10/10 | 8/10 | 83/90 | **121/130 (93.08%)** |

[Evaluation details and run records](docs/libero_results.md)

## Examples

- [LIBERO](examples/libero/README.md) trains a policy and evaluates it in simulation.
- [SPPRO](examples/sppro/README.md) runs offline inference from an observation file.
- [Custom robot data](examples/canonical_eef/README.md) shows how to register an RLDS adapter and compute normalization statistics.

## Citation and license

Cite the [GEAR-VLA paper](https://arxiv.org/abs/2606.08530) when using this work. GitHub's **Cite this repository** menu provides the citation.

GEAR-VLA code is distributed under [Apache-2.0](LICENSE). Included third-party components retain their [respective licenses](THIRD_PARTY_NOTICES.md). The model card lists the terms for the [9B weights](https://huggingface.co/yuanzhang/GEAR-VLA).
