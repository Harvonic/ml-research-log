# Benchmark results

Positive loss reduction favors NSR. Wall-time comparisons interpolate validation loss within both observed curves.

| Scale | Pairs | Test loss reduction | Equal-time validation loss reduction |
|---|---:|---:|---:|
| 10M | 1 | +0.99% | +1.04% |
| 30M | 1 | +0.52% | +0.02% |
| 200M | 1 | -0.96% | +1.44% |

| Scale | Variant | Seeds | Test loss | Test PPL | Test accuracy | Tokens/s | Peak MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| 10M | baseline | 1 | 7.1703 | 1300.30 | 7.85% | 92,376 | 669 |
| 10M | nsr | 1 | 7.0996 | 1211.48 | 8.12% | 88,210 | 670 |
| 10M | round43 | 1 | 7.6759 | 2155.74 | 8.69% | 59,597 | 948 |
| 10M | round60 | 1 | 6.8923 | 984.68 | 19.73% | 109,336 | 790 |
| 30M | baseline | 1 | 6.5192 | 678.04 | 11.73% | 40,218 | 925 |
| 30M | nsr | 1 | 6.4852 | 655.34 | 11.46% | 35,056 | 925 |
| 200M | baseline | 1 | 6.1307 | 459.74 | 11.63% | 13,240 | 4,691 |
| 200M | nsr | 1 | 6.1895 | 487.59 | 14.05% | 13,031 | 4,691 |
| 200M | round60 | 1 | 5.0619 | 157.89 | 25.51% | 11,763 | 5,181 |
| 200M | xsa | 1 | 5.7512 | 314.57 | 16.65% | 11,984 | 4,877 |
| 200M | xsa_nsr | 1 | 5.8012 | 330.68 | 15.88% | 11,810 | 4,877 |

### Matched Round 43 comparisons

Positive values favor the complete Round 43 architecture. Timings exclude setup and compilation.

| Scale | Variant | Reference | Pairs | Backend | Test loss reduction | Accuracy gain (pp) | Equal-time validation loss reduction |
|---|---|---|---:|---|---:|---:|---:|
| 10M | round43 | baseline | 1 | eager | -7.05% | +0.84 | -10.71% |
| 10M | round43 | nsr | 1 | eager | -8.12% | +0.57 | -11.90% |

Quadratic FFN plots show a weight-trace diagnostic. GELU plots show the learned linear coefficient.

### Effect of adding NSR to XSA

| Scale | Seed | Test loss reduction | Equal-time validation loss reduction | Interaction (nats/token) |
|---|---:|---:|---:|---:|
| 200M | 5 | -0.87% | -1.10% | +0.00883 |

Positive interaction means NSR reduced test loss more with XSA than with standard attention.

Short hardware and pipeline checks only. These numbers do not establish a training benefit.
