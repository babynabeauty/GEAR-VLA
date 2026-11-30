# GearVLA LIBERO 使用教程

本文把仓库中已经验证过的 LIBERO 流程整理成一条可复现的路径：先加载已有
checkpoint 做推理和评测，再用 RLDS 数据进行 8 卡 DeepSpeed 微调，最后加载新
checkpoint 重新评测。历史成绩和当前可启动的训练配方分开记录；没有公开下载地址
的内部资源会明确标为“待补公开获取方式”。

相关入口：

- [主 README](../README.md)
- [LIBERO 示例 README](../examples/libero/README.md)
- [历史结果与逐任务记录](libero_results.md) / [JSON 记录](libero_results.json)
- [配置索引](../configs/README.md) / [资源清单](../configs/artifact_manifest.yaml)

论文和基准： [iFlyBot-VLA 技术报告（arXiv:2511.01914）](https://arxiv.org/abs/2511.01914)、
[VGGT（arXiv:2503.11651）](https://arxiv.org/abs/2503.11651) 和
[LIBERO（arXiv:2306.03310）](https://arxiv.org/abs/2306.03310)。

## 1. 环境和资源

### 1.1 模型环境

推荐使用已经实际运行过模型训练的环境（Python 3.10.14）：

```bash
conda activate iflybot-cu124
python -m pip install -e ".[rlds,distributed,tracking]"
python -m pip install -r requirements/vggt.txt
python -m pip install -e packages/gear-vla-client
```

已核对的版本是 Python 3.10.14、PyTorch 2.6.0+cu124、Transformers 4.48.3、
Accelerate 1.4.0、DeepSpeed 0.16.4、TensorFlow 2.15.0 和 TFDS 4.9.3。仓库把
Transformers 固定在 `>=4.48,<4.49`，不要在这条流程中自动升级到其他内部 API
版本。训练使用 NVIDIA GPU；历史运行使用 8 张 A800-SXM4-80GB，驱动
590.48.01。模型推理也需要 CUDA GPU。

### 1.2 LIBERO 模拟器环境

准备一个包含 `setup.py` 的 LIBERO 源码 checkout，然后执行：

```bash
examples/libero/setup.sh /path/to/LIBERO
```

当前工作区记录的源码来源是内部 LIBERO checkout（绝对路径不写入公开文档），源码
fingerprint 为
`2189b51ac1953810cc8c19c91b6b45880cac032f5c2fe76f1bd667f60fe154da`。setup 脚本
会把源码复制到 `.venv/libero-source`，并创建独立的 `.venv/libero-runtime`。
已核对的模拟器依赖是 PyTorch 2.6.0、NumPy 1.24.4、MuJoCo 3.2.3、robosuite
1.4.0、bddl 1.0.1、gym 0.25.2、imageio 2.37.4、websockets 15.0.1 和 msgpack
1.2.1。评测统一通过 `examples/libero/run_evaluation.sh` 启动，并默认使用
`MUJOCO_GL=osmesa`。

### 1.3 资源清单

所有路径均相对于仓库根目录；外部用户需要把自己的文件链接到这些位置。

| 资源 | 用途 | 当前工作区实际路径 | 获取方式 |
| --- | --- | --- | --- |
| `checkpoints/iflybot_vlm_vggt/` | 固定词表的 iFlyBotVLM/VGGT base model 和 processors | 当前工作区链接目标已核对存在（绝对路径不写入公开文档） | 待补公开获取方式 |
| `checkpoints/libero_stage2_joint_latent_flow_270k/checkpoints/step-061439-epoch-00-loss=inf.pt` | 历史四套评测使用的权重 | 仓库 `checkpoints/`（被 Git 忽略） | 待补公开下载地址 |
| `checkpoints/libero_stage2_joint_latent_flow_270k/checkpoints/step-061439-epoch-00-loss=inf.state/` | 历史训练恢复状态 | 与上行 `.pt` 同目录 | 待补公开下载地址 |
| `artifacts/libero_30hz_norm_v5_reference_tail/norm.json` | 当前 per-suite 微调和新 checkpoint 部署使用的 canonical normalization | 当前工作区链接目标已核对存在（绝对路径不写入公开文档） | 待补公开获取方式 |
| `checkpoints/libero_stage2_joint_latent_flow_270k/norm_stats.json` | 历史 `step-061439` checkpoint 的配套 normalization；统计值与 canonical 文件逐项一致，但文件封装和 hash 不同 | 当前工作区实际存在 | 待补公开获取方式 |
| `checkpoints/pretrained-vla.pt` | 默认 `libero_stage2.yaml` 的 warm start | 当前工作区未提供 | 待补公开获取方式 |
| `${GEAR_VLA_PRETRAINED_270K}` | per-suite flow-only 配方的 warm start | 当前工作区已找到匹配的 `step-270000-epoch-00-loss=0.8113.pt`（外部路径不写入公开文档） | 待补公开获取方式 |
| `artifacts/dual.ckpt` | 在线 LAPA latent-action target tokenizer；只在训练时使用 | 当前工作区链接目标已核对存在（绝对路径不写入公开文档） | 待补公开获取方式 |
| `data/libero_abs_rlds/` | 20 Hz absolute EEF pose 的 LIBERO RLDS/TFDS | 当前链接目标不存在，无法用于训练 | 待补公开获取方式 |
| `.venv/libero-source/` | LIBERO 任务资产、BDDL 和初始状态 | 由 `setup.sh` 根据本地 checkout 创建；当前 fingerprint 已记录在 `.venv/libero-config/source.yaml` | 使用匹配版本的 LIBERO checkout |

资源版本、license、revision 和 SHA-256 仍未全部核实，不能从本教程推断公开
再分发许可。发布前请补齐 `configs/artifact_manifest.yaml` 的 `source_url`、
`revision`、`license` 和 `sha256`。不要用其他 base model、norm 或 LAPA 文件替换
上述配套文件。

当前 base 配置是 Qwen2 language model（hidden size 3584、28 层、28 个 attention
heads）加 InternViT-6B vision branch 和 VGGT geometry branch，权重为 4 个
`safetensors` shard，按 bfloat16 加载。LIBERO policy 的关键参数是 state 20D、
action 20D、action horizon 30、state-projector 输入 34D、图像 448×448、10 次
去噪和每次执行 15 个动作。这些参数来自
`configs/policy/libero_policy_joint270k.yaml`（历史模型）以及已保存的服务 metadata。

## 2. 先加载已有模型

推理只需要 base model、历史或其他匹配的 `.pt` checkpoint 和对应 norm；不需要
RLDS、LAPA tokenizer 或优化器状态。确认链接后启动服务：

```bash
CHECKPOINT=checkpoints/libero_stage2_joint_latent_flow_270k/checkpoints/step-061439-epoch-00-loss=inf.pt
python scripts/serve_policy.py \
  --config configs/policy/libero_policy_joint270k.yaml \
  --checkpoint "${CHECKPOINT}" \
  --host 0.0.0.0 --port 7000
```

另开终端做健康检查：

```bash
curl --noproxy '*' -f http://127.0.0.1:7000/healthz
```

单任务短 rollout 用于检查服务、模拟器、相机和动作接口，不计入正式成绩：

```bash
examples/libero/run_evaluation.sh \
  --suite libero_spatial --task-id 0 --trials-per-task 1 \
  --max-steps 2 --no-video \
  --output-dir runs/libero_smoke/spatial_task0
```

四套正式评测各用独立目录。默认每任务 1 trial、seed 7，运行完整 suite 时不要
设置 `--max-steps`：

```bash
for suite in libero_spatial libero_object libero_goal libero_10; do
  examples/libero/run_evaluation.sh \
    --suite "${suite}" --trials-per-task 1 --seed 7 \
    --host 127.0.0.1 --port 7000 --no-video \
    --output-dir "runs/libero_eval/step-061439/${suite}"
done
```

脚本的完整默认步数按 20 Hz 基准换算到 30 Hz：Spatial 330、Object 420、Goal
450、LIBERO-10 780。每次推理预测 30 个动作，扩散去噪 10 步，环境执行前 15
个动作后重新规划；模型和环境控制频率均为 30 Hz。模拟器输出 256×256 的
`agentview` 和左腕相机图像，client 按训练时的预处理转换为 448×448 的
`cam_head` 和 `cam_left` 输入；state 请求格式是
`libero_eef_site_rmat6d_v1`，参考系是 `osc_grip_site`，激活左臂，20D 双臂槽位
只启用左槽。RLDS 训练样本可以额外包含 `cam_right`，但当前 LIBERO 运行时不发送
右腕图像。动作是经过匹配 norm 反归一化后的绝对 EEF target pose；不要把短
rollout 的结果写入历史成绩。

汇总四套结果并检查是否完整：

```bash
python examples/libero/summarize_results.py \
  --run-root runs/libero_eval/step-061439 \
  --execute-steps 15 \
  --output runs/libero_eval/step-061439/summary.json
```

汇总程序要求每套恰好 10 个任务、每个任务的 episode 数等于 trial 数、完整步数、
统一 seed/控制频率/server metadata，并拒绝短 rollout 或错误 suite。

## 3. 使用 LIBERO 做 8 卡微调

### 3.1 历史成绩对应的训练配方

历史四套成绩属于 `configs/stage2/libero_stage2_flow_only.yaml` 这条训练路线
（文件名中的 `flow_only` 不能理解成只有 flow）。精确的历史参数以
`logs/libero-stage2-joint-latent-flow-270k/run_config.json` 为准；当前 YAML 是可
启动的相关配方，不应被当作 step-061439 的逐字段复现实验配置：

- warm start 是上表中的 `step-270000-epoch-00-loss=0.8113.pt`；
- subset 是 `libero_spatial`、`libero_object`、`libero_goal`、`libero_10`、
  `libero_90`；
- `latent_action_ce_weight=1.0`、`flow_matching_weight=1.0`，text/FAST CE 为 0；
- 在线使用 `lapa_dual`，`multi_noise_samples=5`，关闭 gradient checkpointing；
- 训练 action expert、`libero_abs_union` state projector、language model、
  geometry connector 和 VGGT；
- DeepSpeed ZeRO-3，每卡 batch 2，梯度累积 2，bfloat16，8 卡。

原始记录来自 `logs/libero-stage2-joint-latent-flow-270k/run_config.json`，同目录的
`metrics.jsonl` 和 `summary.json` 保存训练日志与摘要；训练 checkpoint 目录是
`checkpoints/libero_stage2_joint_latent_flow_270k/`，历史评测用的是 step 61439。
评测启动配置和任务清单保存在
`runs/evaluations/libero_joint270k_step061439_train_condition_maskfix_20260915/`
（其中的 `policy.yaml`、`training_config.yaml`、`progress.json` 为记录文件）。该
`run_config.json` 是历史运行的权威记录；当前仓库的
`libero_stage2_flow_only.yaml` 虽然 objective、subset 和 warm start 一致，但它的
`model.execution.detach_action_condition`、`modality_dropout_enabled`、dropout
概率和 `keep_probability` 与历史记录不同。要复现历史成绩，应取得归档的原始
配置并按其设置运行；不要把当前 YAML 宣称为 step-061439 的精确配置。
公开仓库随附的脱敏摘要见 [`docs/libero_historical_run.json`](libero_historical_run.json)；被
`.gitignore` 排除的原始日志、权重和运行目录不会自动进入源码包。

### 3.2 当前推荐的可重跑 per-suite 配方

当前仓库中四个 drop40 配方使用相同的 270k warm start、norm、模型模块和 ZeRO-3：

| suite | 配置 | subset | 目标步数 |
| --- | --- | --- | ---: |
| Spatial | `configs/stage2/libero_stage2_flow_only_libero_spatial_drop40.yaml` | `libero_spatial` | 50,000 |
| Object | `configs/stage2/libero_stage2_flow_only_libero_object_drop40.yaml` | `libero_object` | 50,000 |
| Goal | `configs/stage2/libero_stage2_flow_only_libero_goal_drop40.yaml` | `libero_goal` | 50,000 |
| Long | `configs/stage2/libero_stage2_flow_only_libero_10_drop40.yaml` | `libero_10` | 20,000 |

这些配置的 objective 是 `flow_matching_weight=1.0`，text、FAST 和 latent-action
CE 都为 0；在线 LAPA tokenizer 仍需要，因为数据读取器按配置产生目标字段。

先设置 270k warm start，并确认 RLDS 目录存在：

```bash
export GEAR_VLA_PRETRAINED_270K=/path/to/step-270000-epoch-00-loss=0.8113.pt
test -e data/libero_abs_rlds
test -e "$GEAR_VLA_PRETRAINED_270K"
```

先做短训练检查数据读取、参数更新、保存和加载。复制一个 suite 配置到临时文件，
把 `num_train_steps` 改为 2、`checkpoint_interval` 改为 2、`checkpoint_dir` 改为
`runs/libero_train_smoke`，并保持 DeepSpeed 和多进程设置：

```bash
cp configs/stage2/libero_stage2_flow_only_libero_spatial_drop40.yaml /tmp/gear-vla-libero-smoke.yaml
# 编辑 /tmp/gear-vla-libero-smoke.yaml：num_train_steps: 2，checkpoint_interval: 2，
# checkpoint_dir: runs/libero_train_smoke
STAGE2_GPUS=8 GEAR_VLA_PYTHON=/path/to/iflybot-cu124/bin/python \
  examples/libero/run_post_training.sh stage2 /tmp/gear-vla-libero-smoke.yaml
```

正式训练可以显式指定每个配置；launcher 会按配置自动检查默认 warm start 或
`${GEAR_VLA_PRETRAINED_270K}`，不会再把 270k 配方错误地当成
`checkpoints/pretrained-vla.pt`：

```bash
STAGE2_GPUS=8 GEAR_VLA_PYTHON=/path/to/iflybot-cu124/bin/python \
  examples/libero/run_post_training.sh stage2 \
  configs/stage2/libero_stage2_flow_only_libero_spatial_drop40.yaml
```

也可以直接调用训练入口：

```bash
torchrun --standalone --nproc-per-node=8 scripts/train.py \
  --config configs/stage2/libero_stage2_flow_only_libero_spatial_drop40.yaml
```

默认 `examples/libero/run_post_training.sh stage2` 仍然选择
`configs/stage2/libero_stage2.yaml`。这条默认配方使用 `checkpoints/pretrained-vla.pt`、
ZeRO-1、每卡 batch 1、梯度累积 4，并使用 text + latent + flow objective；它不是
历史 87.5% 结果的原始配置。Stage 2 真实模型要求 DeepSpeed 多进程，本教程不承诺
单卡全模型微调。

## 4. 保存、恢复和使用新 checkpoint

训练输出中的 `.pt` 是可部署的权重文件；同名 `.state/` 目录保存 optimizer、
scheduler、每 rank RNG、DeepSpeed 和 trainer 状态。只拿 `.pt` 可以推理或作为新的
warm start，精确恢复训练必须同时保留 `.state/`、原配置、相同的进程数和并行策略：

```bash
torchrun --standalone --nproc-per-node=8 scripts/train.py \
  --config configs/stage2/libero_stage2_flow_only_libero_spatial_drop40.yaml \
  --resume-from checkpoints/libero_stage2_flow_only_libero_spatial_drop40/checkpoints/step-025000-epoch-00-loss=inf.pt
```

将新 `.pt` 传给同一 policy 配置即可重新启动服务；必须继续使用训练时的
`artifacts/libero_30hz_norm_v5_reference_tail/norm.json`：

```bash
python scripts/serve_policy.py \
  --config configs/policy/libero_policy.yaml \
  --checkpoint checkpoints/libero_stage2_flow_only_libero_spatial_drop40/checkpoints/step-025000-epoch-00-loss=inf.pt
```

然后按上一节的四套评测命令运行，并把每次评测的 checkpoint、norm、seed、trial
数、去噪步数、执行步数和模拟器 fingerprint 一起保存在输出目录。

## 5. 历史四套结果

历史 `step-061439` 评测使用每任务 1 trial、seed 7、10 次去噪、每轮执行 15 个动作、
30 Hz 控制频率。四套任务的逐任务结果在 [`docs/libero_results.json`](libero_results.json)，
汇总如下：

| suite | 成功 | 任务数 | 成功率 |
| --- | ---: | ---: | ---: |
| `libero_spatial` | 10 | 10 | 100.0% |
| `libero_object` | 8 | 10 | 80.0% |
| `libero_goal` | 9 | 10 | 90.0% |
| `libero_10` | 8 | 10 | 80.0% |
| **总计** | **35** | **40** | **87.5%** |

这是已保存运行记录中的历史结果，不表示外部用户换用其他 checkpoint、seed 或
LIBERO 版本后必然得到相同数字。当前工作区缺少可用 RLDS，且公开下载资源尚未
完成，因此从干净环境重新跑完整训练和评测仍待资源发布后验证。
历史逐任务 `summary.json` 生成于旧评测入口，没有写入新的 simulator metadata、
checkpoint 路径、checkpoint SHA-256 和执行步数字段；`docs/libero_results.json` 与评测目录中的 `progress.json` 记录了协议参数。用当前 `evaluate.py` 重新评测时，服务 metadata 会写入 checkpoint 路径和 SHA-256，summary 还会写入 LIBERO fingerprint、模拟器版本和 `execute_steps_per_chunk`；汇总脚本会验证新记录中的这些字段在四套任务间一致。历史记录保留为结果依据，不使用当前严格汇总器重新校验。

## 6. 发布前检查

1. 补齐 base model/processors、warm start、policy checkpoint、norm、LAPA 和 RLDS 的
   公开地址、revision、license、SHA-256。
2. 发布与 `step-061439` 匹配的 `.pt` 和 `.state/`，或明确只支持推理的权重包。
3. 提供与源码 fingerprint 一致的 LIBERO checkout 和任务资产说明。
4. 在干净机器用本文完成一次“下载资源 → 健康检查 → 短 rollout → 8 卡短训练 →
   重新加载 → 四套评测”的闭环，并发布硬件、版本和逐任务结果。
