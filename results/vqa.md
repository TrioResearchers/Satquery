# VQA adapter: base model and adapter

Share of correct answers, from `scripts/eval_adapter.py --task vqa`. These scores are for our own samples of the data.
**They are not official VRSBench or BigEarthNet results.**

- Backbone: `LiquidAI/LFM3-VL-2B`, float16. The adapter is shared privately with the team, not in this repository.
- Data: `prepare_data.py --official-splits`, 3,509 VQA training rows, 1 epoch, 220 steps, `config.yaml` unchanged.
- Mean training loss 0.278, evaluation loss 0.135. Every answer of both models could be parsed.

## Validation (`val.jsonl`)

| Dataset | Answers | Rows | Base | Adapter |
|---|---|---|---|---|
| All | all | 393 | 0.481 | 0.684 |
| All | yes/no | 193 | 0.653 | 0.819 |
| All | yes | 103 | 0.738 | 0.825 |
| All | no | 90 | 0.556 | 0.811 |
| All | number | 57 | 0.298 | 0.684 |
| All | text | 143 | 0.322 | 0.503 |
| BigEarthNet | all | 194 | 0.448 | 0.763 |
| BigEarthNet | yes/no | 136 | 0.566 | 0.772 |
| BigEarthNet | yes | 52 | 0.615 | 0.654 |
| BigEarthNet | no | 84 | 0.536 | 0.845 |
| BigEarthNet | number | 26 | 0.231 | 0.846 |
| BigEarthNet | text | 32 | 0.125 | 0.656 |
| VRSBench | all | 199 | 0.513 | 0.608 |
| VRSBench | yes/no | 57 | 0.860 | 0.930 |
| VRSBench | yes | 51 | 0.863 | 1.000 |
| VRSBench | no | 6 | 0.833 | 0.333 |
| VRSBench | number | 31 | 0.355 | 0.548 |
| VRSBench | text | 111 | 0.378 | 0.459 |

## Test (`test.jsonl`)

| Dataset | Answers | Rows | Base | Adapter |
|---|---|---|---|---|
| All | all | 792 | 0.448 | 0.595 |
| All | yes/no | 367 | 0.629 | 0.722 |
| All | yes | 219 | 0.694 | 0.772 |
| All | no | 148 | 0.534 | 0.649 |
| All | number | 112 | 0.277 | 0.598 |
| All | text | 313 | 0.297 | 0.444 |
| BigEarthNet | all | 392 | 0.431 | 0.625 |
| BigEarthNet | yes/no | 257 | 0.572 | 0.665 |
| BigEarthNet | yes | 130 | 0.631 | 0.631 |
| BigEarthNet | no | 127 | 0.512 | 0.701 |
| BigEarthNet | number | 55 | 0.109 | 0.600 |
| BigEarthNet | text | 80 | 0.200 | 0.512 |
| VRSBench | all | 400 | 0.465 | 0.565 |
| VRSBench | yes/no | 110 | 0.764 | 0.855 |
| VRSBench | yes | 89 | 0.787 | 0.978 |
| VRSBench | no | 21 | 0.667 | 0.333 |
| VRSBench | number | 57 | 0.439 | 0.596 |
| VRSBench | text | 233 | 0.330 | 0.421 |

## Read with care

- VRSBench "no" questions got worse on test: 7 of 21 correct with the adapter, 14 of 21 with the base model. Always answering "yes" would give 0.809 on the VRSBench yes/no test rows; the adapter gets 0.855.
- Part of the gain is answer format. The base model often writes "d) 0 to 288000 sqm" where only "0 to 288000 sqm" counts. Without such format differences the test scores are 0.485 (base) and 0.598 (adapter).

## Most common mistakes

From 30 random wrong validation answers of the adapter:

1. BigEarthNet land cover (12): similar classes are mixed up, mostly broad-leaved, coniferous and mixed forest, and presence or area is misjudged.
2. VRSBench position (5): usually close but not exact, such as "Top-left" for "Middle-left".
3. Right meaning, different words (about 6, one of them also a position): "Gray" for "Grey", "smokestack" for "chimney".
4. Counting (2): over all wrong VRSBench counts the answer is usually too low (10 of 14 on validation, 17 of 23 on test).
5. Odd reference answers (2): "Are overpasses of the same size?" has the answer "bottom-most".
