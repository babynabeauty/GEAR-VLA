# GEAR-VLA 在 LIBERO 上的训练与评测

本指南从仓库根目录运行命令。模型服务使用 PyTorch，模拟器使用独立的 x86-64 Linux 环境。两者可部署在不同机器上。

## 准备模型

[GEAR-VLA-9B](https://huggingface.co/yuanzhang/GEAR-VLA) 提供视觉语言骨干。连续控制还需要含动作专家和状态投影器的策略权重，以及同一次训练保存的归一化统计。公开下载的模型目前是 9B 骨干。

| 用途 | 位置 |
| --- | --- |
| 9B 骨干和 tokenizer | `checkpoints/gear_vla_9b/` |
| 历史评测使用的策略权重 | `checkpoints/gear_vla_libero/model.pt` |
| 与该策略配套的归一化统计 | `checkpoints/gear_vla_libero/norm_stats.json` |

安装依赖并按[下载示例](../examples/libero/README.md#prepare-the-model)获取骨干。已有策略权重可直接将原文件路径传给 `--checkpoint`。

```bash
python -m pip install -e .
python -m pip install -r requirements/vggt.txt
python scripts/serve_policy.py --config gear_vla_libero \
  --checkpoint checkpoints/gear_vla_libero/model.pt
```

## 运行评测

在模拟器机器上准备 LIBERO 源码和运行环境。默认连接本机的 7000 端口。跨机器部署时将 `--host` 换成模型服务器地址。

```bash
examples/libero/setup.sh /path/to/LIBERO
examples/libero/run_evaluation.sh --suite libero_spatial \
  --task-id 0 --trials-per-task 1 --max-steps 2 --no-video
```

上面的两步 rollout 用来检查相机、连接和动作接口。完整评测包含五套，每个任务运行一个 episode，使用相同的权重、统计文件和 seed。

```bash
for suite in libero_spatial libero_object libero_goal libero_10 libero_90; do
  examples/libero/run_evaluation.sh --suite "$suite" \
    --trials-per-task 1 --seed 7 --no-video \
    --output-dir "runs/libero_eval/$suite"
done
python examples/libero/summarize_results.py \
  --run-root runs/libero_eval --require-libero-90 --execute-steps 15 \
  --output runs/libero_eval/summary.json
```

相机提供头部和左腕视图，输入尺寸为 448 × 448。状态以 `osc_grip_site` 为基准。模型每次预测 30 个动作，客户端以 30 Hz 执行前 15 个后重新规划。

项目使用同一份策略权重评测五套任务，结果为 Spatial 10/10、Object 10/10、Goal 10/10、Long 8/10、LIBERO-90 83/90（92.22%）。按全部回合合计，成功率为 **121/130（93.08%）**。将五套各自的成功率等权平均，得到 **94.44%**。[评测明细和历史记录](libero_results.md)

## 使用自己的数据微调

完整微调使用 CUDA 和 DeepSpeed。先安装训练依赖，再准备绝对位姿 RLDS 数据、LAPA tokenizer 和与训练数据匹配的归一化统计。通用配方从完整 VLA 权重 `checkpoints/gear_vla_base/model.pt` 初始化。各套件的专项配方使用另一份预训练权重，由 `GEAR_VLA_WARM_START` 指定。[输入清单](../configs/artifact_manifest.yaml)

```bash
python -m pip install -e ".[rlds,distributed]"
STAGE2_GPUS=8 examples/libero/run_post_training.sh stage2 gear_vla_libero_finetune
```

例如，针对 Spatial 微调：

```bash
export GEAR_VLA_WARM_START=/path/to/pretrained-policy.pt
STAGE2_GPUS=8 examples/libero/run_post_training.sh stage2 gear_vla_libero_spatial
```

所有[训练配置](../configs/README.md)均使用稳定的名称。专项配方覆盖 Spatial、Object、Goal、Long 和 LIBERO-90，Long 对应基准中的 `libero_10`。训练把 20 Hz 的示范转换为 30 Hz 的模型目标，动作时域为一秒。新数据的统计应按同样的频率和坐标约定计算。[计算统计的示例](../examples/libero/README.md#fine-tune)

## 加载和恢复

以通用配方的第 5,000 步为例，训练会生成 `runs/gear_vla_libero_finetune/checkpoints/step-005000.pt` 和同名的 `step-005000.state/`。推理只读取模型文件和匹配的归一化统计。加载微调结果时使用 `gear_vla_libero_finetune`：

```bash
python scripts/serve_policy.py --config gear_vla_libero_finetune \
  --checkpoint runs/gear_vla_libero_finetune/checkpoints/step-005000.pt
```

恢复训练还需要对应的 `.state/` 目录，以及原来的优化器、并行布局和配置。旧版权重文件可以使用原文件名：

```bash
torchrun --standalone --nproc-per-node=8 scripts/train.py \
  --config gear_vla_libero_finetune \
  --resume-from runs/gear_vla_libero_finetune/checkpoints/step-005000.pt
```

[已评测模型的训练记录](libero_historical_run.json)保留了原始权重名、训练步数和运行环境，供核对实验来源。
