# GEAR-VLA 在 LIBERO 上的微调与部署

本指南从仓库根目录运行命令。模型服务使用 PyTorch，模拟器使用独立的 x86-64 Linux 环境。两者可部署在不同机器上。

[使用自己的数据微调](#使用自己的数据微调) · [部署微调得到的策略](#部署微调得到的策略) · [运行评测](#运行评测)

手头只有源码时，可以先运行 [CPU 示例测试](../examples/libero/README.md#try-training-and-inference-on-cpu)。它用小模型完成两步微调、保存与加载，并单独验证 WebSocket 请求。

## 准备模型

GEAR-VLA-9B 提供视觉语言骨干。部署还需要最终策略权重和同一次训练保存的归一化统计。策略包含视觉语言骨干、动作专家和状态投影器。[下载 9B 骨干](https://huggingface.co/yuanzhang/GEAR-VLA)

| 用途 | 位置 |
| --- | --- |
| 9B 骨干和 tokenizer | `checkpoints/gear_vla_9b/` |
| 最终评测策略的权重目录 | `checkpoints/gear_vla_libero/` |
| 与该策略配套的归一化统计 | `checkpoints/gear_vla_libero/assets/libero/norm_stats.json` |

安装依赖并下载骨干。把最终策略的 `model.safetensors` 和统计文件按表中的位置放好，运行最后一行启动服务。

```bash
python -m pip install -e .
python -m pip install -r requirements/vggt.txt
python scripts/download_backbone.py
python scripts/serve_policy.py --config gear_vla_libero --checkpoint checkpoints/gear_vla_libero
```

## 运行评测

在模拟器机器上准备 LIBERO 源码和运行环境。下面的命令连接本机的模型服务。

```bash
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git ../LIBERO
examples/libero/setup.sh ../LIBERO
curl -fsS http://127.0.0.1:7000/healthz
examples/libero/run_evaluation.sh smoke
```

健康检查返回 `OK`。两步 rollout 会写出 `runs/libero_smoke/summary.json`，可用来检查相机、连接和动作接口。要评测全部五套任务，保持同一策略服务运行，在模拟器机器上执行下面的命令。

```bash
examples/libero/run_all_suites.sh
```

脚本以种子 7 为每个任务运行一个回合，汇总写入 `runs/libero_eval/summary.json`。跨机器时，将健康检查中的 `127.0.0.1` 换成模型服务器地址，单套命令加 `--host 模型服务器地址`，五套脚本直接在脚本名后填写该地址。

相机提供头部和左腕视图，输入尺寸为 448 × 448。状态以 `osc_grip_site` 为基准。模型每次预测 30 个动作，客户端以 30 Hz 执行前 15 个后重新规划。

项目使用同一份策略权重评测五套任务，结果为 Spatial 10/10、Object 10/10、Goal 10/10、Long 8/10、LIBERO-90 83/90（92.22%）。按全部回合合计，成功率为 **121/130（93.08%）**。将五套各自的成功率等权平均，得到 **94.44%**。[评测明细和历史记录](libero_results.md)

## 使用自己的数据微调

通用配方使用 CUDA、bfloat16 和 DeepSpeed ZeRO-1。将 GEAR-VLA Base 放在 `checkpoints/gear_vla_base/model.safetensors`，将生成潜在动作训练目标所需的 LAPA tokenizer 放在 `artifacts/lapa/tokenizer.ckpt`。[训练输入清单](../configs/artifact_manifest.yaml)

在 [Hugging Face 文件列表](https://huggingface.co/yuanzhang/GEAR-VLA/tree/main) 看到 `gear_vla_base/` 后，从代码仓库根目录运行下面这条命令即可下载 Base 权重和配置。

```bash
hf download yuanzhang/GEAR-VLA gear_vla_base/model.safetensors gear_vla_base/config.json --local-dir checkpoints
```

将示范数据放在 `data/libero_abs_rlds/`。每套任务应有 TFDS 的 `train` 划分、`dataset_info.json` 和 TFRecord 分片。每步包含外部和腕部两幅 RGB 图像、8 维实测状态、7 维绝对位姿指令，以及本步或本回合的语言指令。使用增量动作记录时，应先按控制器坐标系转换成绝对目标。[字段定义与目录示例](../examples/libero/README.md#1-prepare-the-training-inputs)

安装训练依赖，用同一批示范计算归一化统计，再启动微调。

```bash
python -m pip install -e ".[rlds,distributed]"
python scripts/compute_norm_stats.py --config gear_vla_libero
examples/libero/run_post_training.sh
```

统计命令和训练读取同一份配方。自定义数据集时，将 `--config` 换成自己的训练 YAML，并在其中设置数据目录、任务子集和 `data.norm_stats` 输出文件。仓库的五份专项配方各训练一套任务，按 `data.norm_stats_subsets` 共用五套数据计算的参考统计。

所有 LIBERO 配方都从 GEAR-VLA Base 开始微调。训练单套任务时，选对应的配方即可。例如，下面的命令微调 Spatial。

```bash
examples/libero/run_post_training.sh stage2 gear_vla_libero_spatial
```

所有[训练配置](../configs/README.md)均使用稳定的名称。专项配方覆盖 Spatial、Object、Goal、Long 和 LIBERO-90，Long 对应基准中的 `libero_10`。训练把 20 Hz 的示范转换为 30 Hz 的模型目标，动作时域为一秒。新数据的统计应按同样的频率和坐标约定计算。[计算统计的示例](../examples/libero/README.md#fine-tune)

## 部署微调得到的策略

在模型服务器上准备好 9B 骨干。从仓库根目录运行这一行，即可部署通用配方保存的第 5000 步权重。

```bash
python scripts/serve_policy.py --config gear_vla_libero --run-dir runs/gear_vla_libero --step 5000
```

服务读取 `5000/model.safetensors` 和 `5000/assets/libero/norm_stats.json`，默认监听 7000 端口。换机器部署时，把这两个文件按原目录结构一起复制过去。省略 `--step 5000` 会加载已保存的最大步数。

在第二个终端安装轻量客户端后，发送一次测试观测。

```bash
python -m pip install ./packages/gear-vla-client
python examples/libero/client.py
```

客户端会打印服务实际加载的权重 SHA-256 和 `(15, 7) absolute_target_pose`。15 行对应下一次规划前的控制步，每行包含 XYZ、旋转向量和夹爪指令。跨机器连接时，在命令后加 `--host` 和模型服务器地址。[客户端示例源码](../examples/libero/client.py)

## 恢复训练

继续原训练时，保留完整的 `5000/` 目录，使用原来的优化器、并行布局和配方。旧版 `.pt` 权重仍可配合同名 `.state/` 目录续训。

```bash
examples/libero/run_post_training.sh --resume-step 5000
```

[已评测模型的训练记录](libero_historical_run.json)保留了原始权重名、训练步数和运行环境，供核对实验来源。
