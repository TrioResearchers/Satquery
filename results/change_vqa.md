# Change adapter: base model and adapter

Scores from `scripts/eval_adapter.py --task change_vqa` on 512 px tiles that we cut from LEVIR-CD. The answers are our own
wording. **They are not official LEVIR-CD results.**

- Backbone: `LiquidAI/LFM3-VL-2B`, float16. The adapter is not in this repository.
- Data: `prepare_change_data.py` with the official LEVIR-CD splits: 2,017 training rows (713 normal, 713 swapped, 591 no change).
- Training: 1 epoch, `config.yaml` unchanged. Mean training loss 0.992, evaluation loss 0.622.
- Rows: `normal` is before then after, `swapped` is the same pair in the other order, `no_change` has no changed buildings.

## Test tiles

| Rows | Model | Count | Parsed | Changed or not | Exact answer | Recall@0.5 | Precision@0.5 | Area IoU |
|---|---|---|---|---|---|---|---|---|
| all | base | 567 | 0.991 | 0.492 | 0.152 | 0.004 | 0.066 | 0.037 |
| all | adapter | 567 | 1.000 | 0.787 | 0.547 | 0.155 | 0.076 | 0.187 |
| normal | base | 204 | 0.985 | 0.422 | 0.000 | 0.006 | 0.071 | 0.059 |
| normal | adapter | 204 | 1.000 | 0.819 | 0.534 | 0.176 | 0.093 | 0.207 |
| swapped | base | 204 | 0.990 | 0.284 | 0.000 | 0.003 | 0.070 | 0.015 |
| swapped | adapter | 204 | 1.000 | 0.843 | 0.461 | 0.135 | 0.076 | 0.167 |
| no_change | base | 159 | 1.000 | 0.849 | 0.541 | n/a | 0.000 | n/a |
| no_change | adapter | 159 | 1.000 | 0.673 | 0.673 | n/a | 0.000 | n/a |

## Validation tiles

| Rows | Model | Count | Parsed | Changed or not | Exact answer | Recall@0.5 | Precision@0.5 | Area IoU |
|---|---|---|---|---|---|---|---|---|
| all | base | 308 | 0.987 | 0.497 | 0.153 | 0.004 | 0.050 | 0.038 |
| all | adapter | 308 | 1.000 | 0.795 | 0.555 | 0.220 | 0.120 | 0.249 |
| normal | base | 110 | 0.964 | 0.445 | 0.000 | 0.006 | 0.059 | 0.058 |
| normal | adapter | 110 | 1.000 | 0.873 | 0.582 | 0.266 | 0.178 | 0.283 |
| swapped | base | 110 | 1.000 | 0.282 | 0.000 | 0.002 | 0.045 | 0.018 |
| swapped | adapter | 110 | 1.000 | 0.836 | 0.455 | 0.174 | 0.102 | 0.214 |
| no_change | base | 88 | 1.000 | 0.830 | 0.534 | n/a | 0.000 | n/a |
| no_change | adapter | 88 | 1.000 | 0.648 | 0.648 | n/a | 0.000 | n/a |

## Read with care

- Always answering "changed" would give 0.720 for "changed or not" on test and 0.714 on validation. The adapter gets 0.787 and 0.795.
- The adapter is worse on tiles without a change: on test it is wrong on 33% of them, the base model on 15%.
- The boxes are still weak: on test, 15.5% of the true boxes are found, and 7.6% of the drawn boxes are right (IoU 0.5).
- The base model has never seen our answer wording, so "exact answer" is mainly for comparing adapters with each other.
- Only buildings count as a change. Tiles with more than 15 changed buildings are left out (455 train, 57 validation, 141 test).
- Some labels are wrong where a building was removed. The earlier photo is often brighter, so colour may give away the order.
