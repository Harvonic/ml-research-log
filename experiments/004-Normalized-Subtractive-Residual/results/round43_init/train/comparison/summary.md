# Train results

| Scale | Variant | Seeds | Test loss | Test PPL | Test accuracy | Tokens/s | Peak MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| 10M | nsr | 1 | 2.4523 | 11.61 | 47.03% | 93,229 | 670 |
| 10M | round43 | 1 | 2.4130 | 11.17 | 47.71% | 69,959 | 948 |

### Matched Round 43 comparisons

Positive values favor the complete Round 43 architecture. Timings exclude setup and compilation.

| Scale | Variant | Reference | Pairs | Backend | Test loss reduction | Accuracy gain (pp) | Equal-time validation loss reduction |
|---|---|---|---:|---|---:|---:|---:|
| 10M | round43 | nsr | 1 | eager | +1.60% | +0.68 | -0.47% |

Quadratic FFN plots show a weight-trace diagnostic. GELU plots show the learned linear coefficient.
