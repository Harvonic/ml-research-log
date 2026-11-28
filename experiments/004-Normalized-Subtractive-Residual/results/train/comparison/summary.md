# Train results

Positive loss reduction favors NSR. Wall-time comparisons interpolate validation loss within both observed curves.

| Scale | Pairs | Test loss reduction | Equal-time validation loss reduction |
|---|---:|---:|---:|
| 1M | 5 | +1.26% | +1.27% |
| 10M | 5 | +1.53% | +1.30% |
| 200M | 1 | +0.29% | +0.26% |

| Scale | Variant | Seeds | Test loss | Test PPL | Test accuracy | Tokens/s | Peak MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| 1M | baseline | 5 | 4.7683 ± 0.0038 | 117.73 | 22.07% | 451,559 | 416 |
| 1M | nsr | 5 | 4.7083 ± 0.0056 | 110.87 | 23.08% | 450,422 | 416 |
| 10M | baseline | 5 | 2.6150 ± 0.0072 | 13.67 | 44.69% | 92,985 | 669 |
| 10M | nsr | 5 | 2.5749 ± 0.0053 | 13.13 | 45.32% | 89,209 | 670 |
| 10M | round43 | 5 | 2.6387 ± 0.0039 | 14.00 | 44.58% | 67,742 | 948 |
| 10M | round60 | 5 | 2.4395 ± 0.0034 | 11.47 | 47.55% | 107,794 | 790 |
| 200M | baseline | 1 | 1.7768 | 5.91 | 56.73% | 13,625 | 4,691 |
| 200M | nsr | 1 | 1.7716 | 5.88 | 56.79% | 13,326 | 4,691 |
| 200M | round60 | 1 | 1.7514 | 5.76 | 57.32% | 11,788 | 5,181 |

### Matched Round 43 comparisons

Positive values favor the complete Round 43 architecture. Timings exclude setup and compilation.

| Scale | Variant | Reference | Pairs | Backend | Test loss reduction | Accuracy gain (pp) | Equal-time validation loss reduction |
|---|---|---|---:|---|---:|---:|---:|
| 10M | round43 | baseline | 5 | eager | -0.91% | -0.11 | -3.05% |
| 10M | round43 | nsr | 5 | eager | -2.48% | -0.74 | -4.50% |

Quadratic FFN plots show a weight-trace diagnostic. GELU plots show the learned linear coefficient.
