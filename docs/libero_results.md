# LIBERO evaluation

GEAR-VLA's reported success rate is **95%** across Spatial, Object, Goal, and Long, and **100%** on LIBERO-90. The four-suite overall pools the 40 rollouts from the first four rows.

| Suite | LIBERO name | Successful rollouts | Success rate |
| --- | --- | ---: | ---: |
| Spatial | `libero_spatial` | 10 / 10 | 100% |
| Object | `libero_object` | 10 / 10 | 100% |
| Goal | `libero_goal` | 10 / 10 | 100% |
| Long | `libero_10` | 8 / 10 | 80% |
| **Four-suite overall** | | **38 / 40** | **95%** |
| **LIBERO-90** | `libero_90` | **90 / 90** | **100%** |

The table contains project-reported aggregate counts. Task-level records in this repository cover the earlier evaluation described below.

## Run the evaluator

Prepare the policy, normalization statistics, and backbone as described in the [LIBERO example](../examples/libero/README.md). Start the server, run the four standard suites into separate directories, then aggregate their outputs:

```bash
python examples/libero/summarize_results.py \
  --run-root runs/libero_eval --execute-steps 15
```

Run LIBERO-90 into its own directory:

```bash
examples/libero/run_evaluation.sh --suite libero_90 --trials-per-task 1 \
  --output-dir runs/libero_eval/libero_90
```

## Archived four-suite run

An earlier evaluation recorded 35 successes in 40 rollouts (87.5%) with seed 7 and one trial per task. It used the `gear_vla_libero` policy preset, ten denoising steps, a 30 Hz controller, and fifteen executed actions per prediction. Its [per-task outcomes](libero_results.json) and [training and evaluation record](libero_historical_run.json) identify that checkpoint by training step. New evaluations also record the checkpoint digest and normalization identity.
