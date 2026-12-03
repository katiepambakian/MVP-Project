# Task 4 - Fusion (4.3 + 4.1 + 4.2)

## Train

```
python scripts/run_fusion.py --name full_s0 --train-split fusion_train_big --no-refine \
    attrs=cov12 tokens=all token_drop=0.5 epochs=10 seed=0
```

| config | arguments |
|---|---|
| `ctrl` | `attrs=none tokens=none` |
| `a41` (+4.1) | `attrs=cov12 tokens=none` |
| `t42` (+4.2) | `attrs=none tokens=all token_drop=0.5` |
| `full` (+4.1 +4.2) | `attrs=cov12 tokens=all token_drop=0.5` |

4.3 is a test-time refinement with nothing to train; evaluation applies it to every config.

## Evaluate

```
python scripts/eval_fusion.py --split test --baseline                                        # 4.3 alone
python scripts/eval_fusion.py --split test --runs ctrl_s0 a41_s0 --tta 2 1 --modes head+w
python scripts/eval_fusion.py --split test --runs t42_s0 full_s0 --tokens both --modes head+w
python scripts/fusion_report.py --split test                                                 # results table
```

Results are written to `outputs/`.
