# LIBERO Results

完整的安装、资源、服务、8 卡微调、恢复和评测步骤见
[`中文 LIBERO 教程`](libero_tutorial_zh.md)。

历史训练和评测的脱敏配置摘要见
[`libero_historical_run.json`](libero_historical_run.json)。原始日志和权重目录被
`.gitignore` 排除，不随源码发布；摘要中的路径是仓库内的资源契约，公开资源发布时
应替换为下载地址和 SHA-256。

The repository uses the official four-suite naming from LIBERO:

| Suite | Repository name | Tasks | Status |
| --- | --- | ---: | --- |
| Spatial | `libero_spatial` | 10 | Dedicated 25k checkpoint available |
| Object | `libero_object` | 10 | Dedicated 20k checkpoint available |
| Goal | `libero_goal` | 10 | Dedicated 50k run prepared; waiting for RLDS data |
| Long | `libero_10` | 10 | Dedicated 20k checkpoint available |
| Average | arithmetic mean of the four suites | 40 | Calculated from one evaluation per task |

## Current verification

The latest complete joint-checkpoint evaluation used one trial per task,
`step-061439` from the joint latent-flow run, with 10 denoising steps and 15
executed actions per chunk:

| Suite | Successes | Episodes | Success rate |
| --- | ---: | ---: | ---: |
| Spatial | 10 | 10 | 100.0% |
| Object | 8 | 10 | 80.0% |
| Goal | 9 | 10 | 90.0% |
| Long (`libero_10`) | 8 | 10 | 80.0% |
| **Average** | **35** | **40** | **87.5%** |

Evidence: `runs/evaluations/libero_joint270k_step061439_train_condition_maskfix_20260915/summary.json`.
Runtime outputs are ignored by Git and are not required for installing the
source package. A redacted, machine-readable copy of the 40 task outcomes and
evaluation settings is tracked in [`libero_results.json`](libero_results.json).
The checkpoint itself remains an external artifact.

The legacy run predates the evaluator metadata fields and checkpoint file hashes.
Its protocol is recorded in `progress.json` and `libero_results.json`; the current
summarizer remains compatible with this legacy record and reports those fields as
unrecorded. New evaluations record `checkpoint_path` and `checkpoint_sha256` in
server metadata; run the summarizer on those new outputs:

```bash
python examples/libero/summarize_results.py \
  --run-root runs/libero_eval/step-061439 \
  --execute-steps 15
```

The summarizer requires complete task coverage, full episode lengths, and
matching checkpoint, normalization, policy, and simulator metadata.

The dedicated Goal run is configured with
`configs/stage2/libero_stage2_flow_only_libero_goal_drop40.yaml`. Its result
will be added here after the RLDS source is restored, the 50k checkpoint is
complete, and the same four-suite evaluation protocol is rerun. The attempted
launch on 2026-11-27 stopped before model initialization because
`data/libero_abs_rlds` points to an unavailable external path.

## Reproduce

Start a policy server with a selected checkpoint, then run:

```bash
for suite in libero_spatial libero_object libero_goal libero_10; do
  examples/libero/run_evaluation.sh \
    --suite "${suite}" \
    --trials-per-task 1 \
    --host 127.0.0.1 --port 7000 \
    --no-video
done
```

The average is the unweighted mean of the four suite success rates. For a
paper-quality number, use the same checkpoint, seed, trial count, and simulator
settings for all four suites.
