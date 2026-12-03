# 用自己的数据微调和部署 GEAR-VLA

`my_robot` 是自有数据微调和部署共用的配置名。示例使用一台七关节单臂机器人、一台外部相机和一台腕部相机。所有命令都在仓库根目录运行。[可复制的机器人示例](../examples/custom_robot/README.md) · [LIBERO 训练和评测](#运行评测)

## 准备模型

在 Linux 训练机准备 Python 3.10 或 3.11 和匹配的 CUDA 环境，再安装依赖、下载 9B 骨干与 Base 策略。9B 目录提供模型配置、视觉处理器和文本 tokenizer，Base 提供微调的初始策略权重。[安装步骤](../README.md#installation) · [Base 权重](https://huggingface.co/yuanzhang/GEAR-VLA/tree/main/gear_vla_base)

```bash
python -m pip install -e ".[rlds,distributed]"
python -m pip install -r requirements/vggt.txt
python scripts/download_backbone.py
hf download yuanzhang/GEAR-VLA gear_vla_base/model.safetensors gear_vla_base/config.json --local-dir checkpoints
```

这套训练配方还使用冻结的双帧 LAPA tokenizer 生成训练目标。将兼容的文件放在 `artifacts/lapa/tokenizer.ckpt`，它需要单独提供。归一化统计由下一步用自己的数据计算。

## 使用自己的数据微调

将示范导出成 TFDS/RLDS 的 `train` 划分，放到 `data/my_robot/`。例如，`data/my_robot/1.0.0/` 下应同时有 `dataset_info.json` 和 TFRecord 分片。默认示例读取 20 Hz 的示范。

| 每步字段 | 内容 |
| --- | --- |
| `observation.eef_pose` | 机器人基座坐标系下实测的 `4 × 4` 末端位姿矩阵，平移单位为米 |
| `observation.gripper_open`、`observation.joint_position` | 0 到 1 的夹爪开度、按固定顺序排列的 7 个关节位置 |
| `observation.image`、`observation.wrist_image` | 外部相机、腕部相机的 RGB 图像，类型为 `uint8` |
| `language_instruction` | 当前步或整条示范的语言指令 |

如果原始记录是 NumPy 数组，可在 `recordings/` 下每条示范保存一份 `.npz`。数组名为 `eef_pose`、`gripper_open`、`joint_position`、`image`、`wrist_image`，第一维均为时间，另存一个标量字符串 `language_instruction`。运行下面的命令，生成可直接用于微调的 `train` 划分。已有上述 RLDS 数据可以直接计算统计量。[转换脚本](../examples/custom_robot/convert_data.py)

```bash
python examples/custom_robot/convert_data.py recordings
```

示例用后续实测位姿生成动作目标，模型预测 30 Hz 下未来一秒的动作。路径或采样率不同，改训练 YAML 的 `data.source`。字段或控制坐标系不同，在数据适配器中映射实测位姿、图像和指令，并让部署端使用同一坐标约定。[训练配置](../examples/custom_robot/train.yaml) · [数据适配器](../src/gear_vla/examples/minimal_rlds_adapter.py)

先计算统计量，再启动八卡微调。

```bash
python scripts/compute_norm_stats.py --config my_robot
torchrun --standalone --nproc-per-node=8 scripts/train.py --config my_robot
```

第一条命令输出 `normalization_complete`，并写入 `artifacts/my_robot/norm_stats.json`。训练到 5000 步后，`runs/my_robot/5000/` 下会同时出现 `model.safetensors` 和 `assets/my_robot/norm_stats.json`。

## 部署微调得到的策略

在装有模型依赖和 9B 骨干的机器启动服务。默认加载该次训练已保存的最新一步，监听 7000 端口。要选定某一步，在命令末尾加 `--step 5000`。

```bash
python scripts/serve_policy.py --config my_robot --run-dir runs/my_robot
```

在第二个终端发一条示例观测。成功时会打印 `(30, 7)`，每行是目标 XYZ、旋转向量和夹爪指令。连接另一台机器时，在客户端命令末尾加 `--host` 和模型服务器地址。

```bash
python -m pip install ./packages/gear-vla-client
python examples/custom_robot/client.py
```

接入实机时，把示例里的两幅图、TCP 位姿（XYZ 与 WXYZ 四元数）、夹爪开度、7 个关节位置和指令替换成实际观测。将输出映射到控制器的基座坐标系和夹爪符号。跨机器部署时，把权重和统计文件按原相对位置一起复制。[客户端示例](../examples/custom_robot/client.py) · [部署目录](remote_inference.md#serve-your-training-checkpoint)

要给自己的项目另起名字，可以复制 `examples/custom_robot/`，再用 `--config` 指向副本里的 `train.yaml` 或 `policy.yaml`。在两份配置里填写数据、统计文件和训练输出路径，并使用相同的 `asset_id`。转换器的 `--dataset-name` 可指定 TFDS 数据目录名，训练配置的 `data.source.path` 应指向该目录。示例里的 `sppro` 选择已有的机器人适配器和 Base 权重中的投影分支，只改数据集名称时可沿用。[训练配置](../examples/custom_robot/train.yaml) · [部署配置](../examples/custom_robot/policy.yaml)

## 运行评测

**在 LIBERO 上微调。** 准备好 Base、双帧 LAPA tokenizer 和 `data/libero_abs_rlds/` 下五套绝对位姿 RLDS 示范。用训练机执行下面两条命令。[示范字段和目录](../examples/libero/README.md#1-prepare-the-training-inputs) · [微调启动脚本](../examples/libero/run_post_training.sh)

```bash
python scripts/compute_norm_stats.py --config gear_vla_libero
examples/libero/run_post_training.sh
```

**启动自己的 LIBERO 策略。** 训练保存 checkpoint 后，保持模型服务运行。服务会加载该步的 `assets/libero/norm_stats.json`。

```bash
python scripts/serve_policy.py --config gear_vla_libero --run-dir runs/gear_vla_libero
```

**从模拟器发起评测。** 默认使用 OSMesa 无头渲染，Ubuntu 上需要系统库 `libosmesa6`。在 x86-64 Linux 上用 Python 3.10 完成一次环境安装，再运行两步连通性检查和五套评测。

```bash
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git ../LIBERO
examples/libero/setup.sh ../LIBERO
examples/libero/run_evaluation.sh smoke
examples/libero/run_all_suites.sh
```

默认连接本机 7000 端口。跨机器时，把模型机地址作为 `run_all_suites.sh` 的第一个参数。每个任务运行一个回合，种子为 7，本次 checkpoint 的结果写入 `runs/libero_eval/summary.json`。[评测脚本](../examples/libero/run_all_suites.sh) · [项目报告的成绩](libero_results.md)
