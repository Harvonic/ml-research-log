# Verify results

Positive loss reduction favors NSR. Wall-time comparisons interpolate validation loss within both observed curves.

| Scale | Pairs | Test loss reduction | Equal-time validation loss reduction |
|---|---:|---:|---:|
| 1M | 1 | +0.40% | +0.52% |

| Scale | Variant | Seeds | Test loss | Test PPL | Test accuracy | Tokens/s | Peak MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| 1M | baseline | 1 | 8.3292 | 4142.93 | 0.04% | 407,691 | 416 |
| 1M | nsr | 1 | 8.2955 | 4005.86 | 0.21% | 480,748 | 416 |

Short hardware and pipeline checks only. These numbers do not establish a training benefit.
