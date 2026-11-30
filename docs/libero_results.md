# LIBERO evaluation

A single GEAR-VLA-LIBERO checkpoint completed 35 of 40 rollouts across the four standard LIBERO suites. Each suite has ten tasks. The evaluator ran one trial per task with seed 7.

| Suite | LIBERO name | Successful rollouts | Success rate |
| --- | --- | ---: | ---: |
| Spatial | `libero_spatial` | 10 / 10 | 100% |
| Object | `libero_object` | 8 / 10 | 80% |
| Goal | `libero_goal` | 9 / 10 | 90% |
| Long | `libero_10` | 8 / 10 | 80% |
| **Overall** | | **35 / 40** | **87.5%** |

The evaluation used the `gear_vla_libero` policy preset, ten denoising steps, a 30 Hz controller, and fifteen executed actions per prediction. These outcomes describe this single-trial run. The per-suite fine-tuning presets have separate weights.

## Reproduce the protocol

Prepare the evaluated policy, its normalization statistics, and the backbone as described in the [LIBERO example](../examples/libero/README.md). Start the server, run the four complete suites into separate directories, then aggregate the outputs:

```bash
python examples/libero/summarize_results.py \
  --run-root runs/libero_eval --execute-steps 15
```

The evaluator records the serving checkpoint digest and normalization identity for new runs. The original run recorded the training step but did not capture a file digest. The [per-task outcomes](libero_results.json) and the [training and evaluation record](libero_historical_run.json) preserve the original identifiers and settings.
