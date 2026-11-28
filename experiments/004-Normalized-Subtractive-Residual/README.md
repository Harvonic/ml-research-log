# Normalized Subtractive Residual

Does applying `−0.25 × LayerNorm(x)` to the first FFN residual improve TinyStories next-token prediction at equal token and wall-clock budgets? Both Transformers use the same untied embeddings, RoPE, pre-layer normalization, GELU FFNs and causal PyTorch SDPA. The NSR coefficient is fixed. The learned FFN coefficient reported in plots excludes the explicit subtraction.

## Run the experiment

From the project directory, with CUDA-enabled PyTorch, NumPy, pandas, matplotlib, datasets, filelock and tokenizers installed:

```powershell
python src/Train.py --scale 1M
python src/Results.py
```

Run the next scales with `--scale 10M` and `--scale 30M`. Running `python src/Train.py` selects all 30 runs in ascending scale order. To select individual runs, for example:

```powershell
python src/Train.py --scale 10M --variant baseline nsr --seed 12
```

Repeat the same command after an interruption. Each run resumes from the last completed validation checkpoint and skips a completed final result. Each checkpoint includes model weights, AdamW state, counters and history. Training examples are determined by seed and update number. Each process holds a lock for its run. A changed training script, model, tokenizer, hardware or configuration requires a new output directory, e.g. `--output results_v2`. Point Results.py to the corresponding mode folder with `--root results_v2/train`.

| Scale | Parameters | Width | Layers | Heads | Microbatch × accumulation | Updates | Tokens per run |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1M | 1,010,304 | 96 | 2 | 3 | 32 × 1 | 512 | 4,194,304 |
| 10M | 10,019,840 | 320 | 6 | 5 | 16 × 2 | 2,048 | 16,777,216 |
| 30M | 29,414,400 | 512 | 8 | 8 | 8 × 4 | 4,096 | 33,554,432 |

The budgets are laptop-scale comparisons. Each update uses 32 sequences of 256 tokens. The five seeds are 5, 12, 23, 42 and 71. Train.py exposes the scale settings and seed list near the top. Training uses AdamW, gradient clipping at 1.0, a 5% LR warmup and cosine decay from 0.0003 to 0.00003. CUDA runs use BF16 autocast and FP32 weights. Activation checkpointing is unnecessary at the measured microbatch sizes. The model supports it for larger custom configurations.

## Optional 200M scaling run

From the project directory, run the separate single-seed launcher and then rebuild the combined report:

```powershell
python src/Train200M.py
python src/Results.py
```

The launcher uses Train.py for both variants. It runs baseline then NSR with seed 5, 197,334,016 parameters, 15 layers, width 1,024 and 16 heads. Each gets 5,120 updates and 41,943,040 TinyStories tokens. A microbatch of 8 accumulates four times per update. Validation and resumable checkpoints occur every 256 updates. Repeating the launch command resumes the pair. Use `--mode benchmark` for the eight-update hardware check. Allow about one hour per variant on the measured RTX 5050 Laptop GPU. The fixed token budget preserves matched training and the LR schedule when laptop speed varies.

## Data and pairing

Train.py reuses the previous experiment's 4,096-entry tokenizer and the first 100,000 official training records used to fit it. It keeps the first copy of each whitespace-normalized story. Validation and test take the next two disjoint groups of 2,048 unique stories from the official validation split, excluding all training-story matches. EOS separates stories. Training samples contiguous windows with replacement. Evaluation covers deterministic, consecutive windows, dropping the incomplete tail. Exact duplicate checks do not detect paraphrases.

The generated little-endian uint16 streams live under `data/`. A manifest records source fingerprints, token-stream hashes, tokenizer hash and story counts. The local Hugging Face Arrow cache is used when available. On a fresh machine the dataset loader downloads TinyStories. Checkpoints for baseline and NSR carry separate paths. Their configuration files record the same initial-weight hash for each scale and seed. The report checks this before comparing completed pairs.

## Hardware checks

```powershell
python src/Train.py --mode verify --scale 1M
python src/Train.py --mode benchmark --scale 10M 30M
python src/Results.py --root results/verify
python src/Results.py --root results/benchmark
```

Both short modes run eight updates per variant and evaluate 32 windows per split. They use the full experiment's shapes, optimizer and effective batch size. Their outputs have separate directories. Use their measurements to check feasibility. A performance conclusion requires the full training runs.

Each run starts in a fresh process. Two discarded zero-learning-rate warmup updates prime kernels and optimizer code. Timed updates include batch creation, transfer, forward/backward, clipping and optimization, with CUDA synchronization. Throughput excludes evaluation, checkpoint I/O and the first two timed updates of each session. Mean step duration includes all training updates. Wall time includes initial validation, training, periodic validation, diagnostics and checkpoint writes during the session. It excludes setup, warmup, downtime and final held-out test evaluation. On resume, the clock restarts from the saved validation timestamp, so the last checkpoint write before an interruption is omitted. VRAM is peak allocated PyTorch tensor memory in MiB. Laptop power and thermal state can affect short timings.

## Reading the results

Read the [experiment report](report.pdf) or browse the [main training results](results/train/comparison/summary.md). Full training results cover 1M, 10M and 200M. The 30M runs are [short hardware benchmarks](results/benchmark/comparison/summary.md).

The [Round 43 alternate-initialization comparison](results/round43_init/train/comparison/summary.md) pairs Round 43 with NSR at 10M, seed 5. Both use the same 0.02 initialization. Round 43 reached 2.4130 test loss versus 2.4523 for NSR at equal tokens. It trained more slowly, and its interpolated validation loss was 0.47% higher at equal wall time. This pair is stored separately from the five default-initialization pairs. Its [per-run metrics](results/round43_init/train/10M) and [short verification run](results/round43_init/verify/10M) are also archived.

To rebuild the alternate-initialization summary from the saved metrics:

```powershell
python src/Results.py --root results/round43_init/train
```

Run Results.py after any completed run. It writes PNGs under `results/train/comparison/<scale>/`, with raw CSVs and a Markdown summary in the comparison directory. The final test metrics use the last update. Training loss and accuracy are interval averages. Validation and test metrics weight each target token equally.

- Loss curves show means and sample standard deviations. Wall-time curves interpolate each seed only inside its observed time range.
- The equal-time comparison uses the last validation timestamp shared by both members of each pair, with linear interpolation between evaluations. The equal-token comparison uses final test loss.
- The paired tables report NSR minus baseline in original units. Positive percentage gains indicate improvement, including lower loss or higher accuracy. A single pair has no sample standard deviation.
- Threshold tables give the first observed validation point at or below each fixed loss target. A missing time or token count means that run did not reach the threshold.
- Layer plots report β = trace(0.5 W₂ W₁) / width at initialization, every evaluation and the final step. Layer 1 receives NSR.
- Estimated training FLOPs count forward and backward dense projections, causal attention and the explicit NSR operation. They exclude embedding lookups, normalization, activations, softmax, optimizer and evaluation work. Measured timing and memory accompany this approximation.
