# LIBERO evaluation

## Paper results

The GEAR-VLA paper reports success rates for the four standard LIBERO suites in the `Ours` row of Table 8. [Paper, Table 8](https://arxiv.org/pdf/2606.08530v2#page=16)

| Spatial | Object | Goal | Long | Four-suite average |
| ---: | ---: | ---: | ---: | ---: |
| 99.7% | 99.8% | 98.4% | 96.8% | **98.7%** |

On LIBERO-Plus, the paper reports **88.7%** average zero-shot success across seven perturbation settings. [Paper, Table 9](https://arxiv.org/pdf/2606.08530v2#page=17)

## Five-suite project evaluation

The project separately evaluated one policy checkpoint across five suites, including LIBERO-90, for a total of 130 rollouts.

| Suite | LIBERO name | Successful rollouts | Success rate |
| --- | --- | ---: | ---: |
| Spatial | `libero_spatial` | 10 / 10 | 100% |
| Object | `libero_object` | 10 / 10 | 100% |
| Goal | `libero_goal` | 10 / 10 | 100% |
| Long | `libero_10` | 8 / 10 | 80% |
| LIBERO-90 | `libero_90` | 83 / 90 | 92.22% |
| **Overall (all rollouts)** | | **121 / 130** | **93.08%** |

The pooled success rate is 121 ÷ 130. The **mean across suites is 94.44%**, calculated as (10/10 + 10/10 + 10/10 + 8/10 + 83/90) ÷ 5. The table contains project-reported counts. The archived run below has its own task-level records.

## Run the evaluator

For a new fine-tuning run, use the evaluation script for its suite. It writes that suite’s results to `runs/libero/<suite>/<timestamp>/summary.json`. [Per-suite training and evaluation scripts](../examples/libero/README.md#suite-scripts)

For one served checkpoint across all five suites, the batch evaluator creates a fresh directory under `runs/libero_eval/` for each invocation. To choose a directory and recompute its combined summary, run the two commands below. [Single-checkpoint batch evaluator](../examples/libero/run_all_suites.sh)

```bash
examples/libero/run_all_suites.sh 127.0.0.1 runs/libero_eval/baseline
python examples/libero/summarize_results.py --run-root runs/libero_eval/baseline --require-libero-90
```

The JSON output includes `total.suite_count`, the pooled rate in `total.success_rate`, and the equally weighted rate in `total.unweighted_suite_average`.

Across suites, the summarizer checks `server_metadata.checkpoint_sha256`, normalization statistics, inference settings, and simulator metadata. The same weight file can be renamed or moved. Its display name is recorded in `checkpoint_path`. Archived records that identify weights only by training step retain their original location checks.

## Archived four-suite run

An earlier evaluation recorded 35 successes in 40 rollouts (87.5%) with seed 7 and one trial per task. It used the `gear_vla_libero` policy preset, ten denoising steps, a 30 Hz controller, and fifteen executed actions per prediction. Its [per-task outcomes](libero_results.json) and [training and evaluation record](libero_historical_run.json) identify that checkpoint by training step. New evaluations also record the checkpoint digest and normalization identity.
