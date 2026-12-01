# GEAR-VLA 在 LIBERO 上的微调与部署

本指南从仓库根目录运行命令。模型服务使用 PyTorch，模拟器使用独立的 x86-64 Linux 环境。两者可部署在不同机器上。

[使用自己的数据微调](#使用自己的数据微调) · [部署微调得到的策略](#部署微调得到的策略) · [运行评测](#运行评测)

手头只有源码时，可以先运行 [CPU 示例测试](../examples/libero/README.md#try-training-and-inference-on-cpu)。它用小模型完成两步微调、保存与加载，并单独验证 WebSocket 请求。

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

在模拟器机器上准备 LIBERO 源码和运行环境。跨机器部署时，将 `POLICY_HOST` 设为模型服务器地址。同机部署可用下面的回环地址。

```bash
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git ../LIBERO
examples/libero/setup.sh ../LIBERO
export POLICY_HOST=127.0.0.1
curl -fsS "http://$POLICY_HOST:7000/healthz"
examples/libero/run_evaluation.sh --host "$POLICY_HOST" --port 7000 \
  --suite libero_spatial --task-id 0 --trials-per-task 1 --max-steps 2 --no-video \
  --output-dir runs/libero_smoke
```

健康检查返回 `OK`。两步 rollout 会写出 `runs/libero_smoke/summary.json`，可用来检查相机、连接和动作接口。完整评测另用一个输出目录，五套每个任务运行一个 episode，使用相同的权重、统计文件和 seed。

```bash
for suite in libero_spatial libero_object libero_goal libero_10 libero_90; do
  examples/libero/run_evaluation.sh --host "$POLICY_HOST" --port 7000 --suite "$suite" \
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

通用配方使用 CUDA、bfloat16 和 DeepSpeed ZeRO-1。除了 9B 骨干，还要准备起始策略 `checkpoints/gear_vla_base/model.pt` 和用于生成潜在动作训练目标的 `artifacts/lapa/tokenizer.ckpt`。这两项目前需要自行提供。[输入清单](../configs/artifact_manifest.yaml)

将示范数据放在 `data/libero_abs_rlds/`。每套任务应有 TFDS 的 `train` 划分、`dataset_info.json` 和 TFRecord 分片。每步包含外部和腕部两幅 RGB 图像、8 维实测状态、7 维绝对位姿指令，以及本步或本回合的语言指令。使用增量动作记录时，应先按控制器坐标系转换成绝对目标。[字段定义与目录示例](../examples/libero/README.md#1-prepare-the-training-inputs)

安装训练依赖，用同一批示范计算归一化统计，再启动微调。

```bash
python -m pip install -e ".[rlds,distributed]"
python scripts/compute_norm_stats.py \
  --source-root data/libero_abs_rlds --adapter libero \
  --source-action-frequency-hz 20 --target-action-frequency-hz 30 \
  --action-duration-seconds 1 --output artifacts/libero/norm_stats.json
STAGE2_GPUS=8 examples/libero/run_post_training.sh stage2 gear_vla_libero_finetune
```

专项配方另用一份预训练策略。以下以 Spatial 为例，假设该文件放在 `checkpoints/libero_warm_start/model.pt`。

```bash
export GEAR_VLA_WARM_START=checkpoints/libero_warm_start/model.pt
STAGE2_GPUS=8 examples/libero/run_post_training.sh stage2 gear_vla_libero_spatial
```

所有[训练配置](../configs/README.md)均使用稳定的名称。专项配方覆盖 Spatial、Object、Goal、Long 和 LIBERO-90，Long 对应基准中的 `libero_10`。训练把 20 Hz 的示范转换为 30 Hz 的模型目标，动作时域为一秒。新数据的统计应按同样的频率和坐标约定计算。[计算统计的示例](../examples/libero/README.md#fine-tune)

## 部署微调得到的策略

通用配方首次定期保存的权重是 `runs/gear_vla_libero_finetune/checkpoints/step-005000.pt`。把它和本次训练生成的 `runs/gear_vla_libero_finetune/norm_stats.json` 一起放到模型服务器，保留下面的目录关系，并准备好 9B 骨干。用本次运行的统计文件生成一份服务配置。

```bash
run=runs/gear_vla_libero_finetune
sed "s|^normalization_path:.*|normalization_path: $run/norm_stats.json|" \
  configs/policy/gear_vla_libero_finetune.yaml > "$run/serve.yaml"
python scripts/serve_policy.py --config "$run/serve.yaml" \
  --checkpoint "$run/checkpoints/step-005000.pt" --host 0.0.0.0 --port 7000
```

在客户端可先发送一次观测，打印服务实际加载的权重 SHA-256 和动作形状。默认配置下，返回值为 `(15, 7) absolute_target_pose`。15 行对应下一次规划前的控制步，每行包含 XYZ、旋转向量和夹爪指令。[可直接运行的 Python 客户端示例](remote_inference.md#send-one-observation)

## 恢复训练

继续原训练时，保留与权重配套的 `step-005000.state/` 目录，使用原来的优化器、并行布局和配方。

```bash
torchrun --standalone --nproc-per-node=8 scripts/train.py \
  --config gear_vla_libero_finetune \
  --resume-from runs/gear_vla_libero_finetune/checkpoints/step-005000.pt
```

[已评测模型的训练记录](libero_historical_run.json)保留了原始权重名、训练步数和运行环境，供核对实验来源。
