# Mini LLM Phase 1

An independent PyTorch experiment in character-level language modeling. All
model weights start from random initialization. Training and generation use PyTorch and the Python standard library.
Stage A uses psutil for process memory and Matplotlib for comparison charts.

## Setup

From the repository root, use Python 3.11 or newer with a PyTorch wheel for
your platform. Use the root [development setup](../README.md#run-tests) to
install both projects and run the full test suite. For Mini LLM work in a
dedicated environment, install its runtime dependencies as follows.

```sh
python3 -m venv mini_llm/.venv
source mini_llm/.venv/bin/activate
python -m pip install -r mini_llm/requirements.txt
```

The first training run downloads Tiny Shakespeare from the
[upstream char-rnn dataset](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt)
and checks its SHA-256. The cache is `mini_llm/data/tinyshakespeare.txt`.
Training uses the first 90% of the characters and validation uses the
remaining 10%. The vocabulary is sorted and fitted on the training split.
Input windows and their one-character-shifted targets stay within their split.

## Train

Reproduce the Stage A.3 baseline on Apple MPS.

```sh
python -m mini_llm.train --device mps --context 256 --layers 6 --heads 5 --width 320 --batch-size 8 --steps 3000 --warmup 100 --eval-every 500 --eval-batches 16 --seed 1337 --memory-interval-ms 20
```

For a quick smoke run, use:

```sh
python -m mini_llm.train --device auto --batch-size 4 --steps 5 --warmup 1 --eval-every 1 --eval-batches 2 --seed 1337
```

`--device auto` selects MPS when PyTorch reports it available and otherwise
uses CPU. `--device cpu` selects CPU explicitly. An explicit MPS request reports
an error when MPS is unavailable. Training uses float32, AdamW, linear warmup
followed by cosine decay, and gradient-norm clipping at 1.0. The default CPU
thread count is one. Adjust it with `--cpu-threads` when benchmarking CPU.

Each run gets its own ignored directory under `mini_llm/runs/`. If you pass
`--run-dir`, choose a new directory. The run saves:

- `config.json` with model and training settings, dataset checksum, split
  sizes, device, PyTorch version, and parameter count.
- `tokenizer.json` with the character vocabulary in token-ID order.
- `metrics.csv` with train loss, sampled validation loss, learning rate, and
  synchronized training-step time. Validation runs at evaluation steps and at
  the end. Each evaluation uses the same seeded validation-window sample.
- `checkpoint.pt` with model and optimizer state, vocabulary, architecture,
  and global step. The checkpoint is atomically replaced at evaluation steps.
  New checkpoints also include the state required to resume training.

Step timing includes sampling, transfer, forward and backward passes,
clipping, and the optimizer update. Evaluation, CSV writing, and checkpoint
saving happen outside that interval. MPS synchronizes around each measured
step. Seeds control initialization, sampling, and dropout where supported.
Exact numbers may differ across devices and PyTorch versions.

## Stage A.3 full training baseline

The later batch-16, seed-42 run has a [technical report](experiments/stage-a3/REPORT.md)
and [reproduction instructions](experiments/stage-a3/README.md). This section
records the earlier batch-8 experiment.

The run `20261202T124338Z-stage-a3-mps` finished on December 2, 2026,
using source commit `0477f9e99765408819aa95d44ea819864294b517`. It
started from random initialization and completed all 3,000 optimizer
updates in one session on an Apple M4 with 16 GiB unified memory,
macOS 27.2.1 (arm64), and PyTorch 2.15.0.

The reproduction command in [Train](#train) uses the pinned Tiny Shakespeare
corpus and the 65-character tokenizer, with 1,003,854 training characters and
111,540 validation characters. The dataset SHA-256 was
`86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`.
The float32 model has 7,501,120 parameters, 6 blocks, width 320, 5 heads,
context 256, and dropout 0.1. Training used batch size 8, seed 1337,
one CPU thread, AdamW with weight decay 0.1, and gradient clipping at 1.0.
The schedule uses 100 warmup steps and cosine decay from `3e-4` to `3e-5`.
Validation and checkpoint saving occur every 500 steps, with 16 fixed
sampled validation batches per evaluation. Memory sampling uses a nominal
interval of 20 ms.

| Step | Sampled validation loss (nats/token) |
| ---: | ---: |
| 500 | 2.403771 |
| 1000 | 2.094377 |
| 1500 | 1.905753 |
| 2000 | 1.819298 |
| 2500 | 1.765004 |
| 3000 | **1.732747** |

Training loss was **4.227722** on step 1 and **1.710800** on step 3,000.
The final sampled validation loss was also the best observed. These
validation measurements use fixed sampled batches. Full-split scoring of
this checkpoint belongs to Stage A.4.

| Metric | Measured value |
| --- | ---: |
| End-to-end training process wall time | 278.47 s |
| Sum of timed optimizer steps | 273.32 s |
| Mean / median step duration | 91.11 / 91.14 ms |
| Training target tokens, including repeated positions | 6,144,000 |
| Throughput across timed steps | 22,479 tokens/s |
| Native process lifetime peak RSS | 524.67 MiB |
| Sampled peak RSS | 524.67 MiB |
| Sampled peak live MPS tensor allocation | 510.17 MiB |
| Sampled peak MPS driver allocation | 1,132.41 MiB |
| Memory samples | 11,426 |

Wall time includes process startup, validation, checkpoint I/O and report
writing. Step throughput uses all 3,000 logged step durations and excludes
validation and checkpoint I/O. Memory counters overlap on Apple unified
memory. Sampled maxima can miss peaks between observations.

The final `checkpoint.pt` is 90,114,969 bytes (85.94 MiB), SHA-256
`d82df138eb5fbb0e5a82ad61a2392a628b4d3c9b3dc668c4c3ac0895f265eb02`.
It loaded on MPS with finite weights, global step 3,000, AdamW step counters
at 3,000, matching model and scheduler metadata, and saved RNG states.
There were no interruptions or resume events. The CSV contains all 3,000
steps, finite losses, and all six validation measurements.

The three generation prompts were `First Citizen:`, `ROMEO:`, and
`To be, or not to be`. Each produced 64 characters on MPS with temperature
0.8, top-k 20 and seed 1337 reset per prompt. The samples contain
Shakespeare-like speaker labels alongside malformed phrases. This check
verified generation from the trained checkpoint.

The local run directory under `mini_llm/runs/` holds the checkpoint, logs,
`baseline_summary.json`, `generation_samples.json`, raw memory samples, and
five plots covering training loss, sampled validation loss, learning rate,
step duration, and memory over time. The Mini LLM (18 tests) and backend
(6 tests) suites passed before and after training.

## Resume training

Resume an interrupted run from the latest published checkpoint in its run
directory. Keep `checkpoint.pt`, `config.json`, `tokenizer.json`, and
`metrics.csv` together.

```sh
python -m mini_llm.train --resume mini_llm/runs/RUN_ID/checkpoint.pt
```

The CLI restores settings from the checkpoint. `--steps` is the original
final target, including steps already completed. For example, a run started
with `--steps 3000` and checkpointed at step 500 resumes at step 501 and ends
at step 3000. An explicit matching `--steps 3000` is accepted. Changing the
target, warmup, or other training options would change the experiment and is
rejected. If the dataset cache moved, pass `--data /path/to/tinyshakespeare.txt`.
The corpus must still match the pinned SHA-256 and saved dataset identity.

The checkpoint stores model config and weights, ordered character vocabulary,
AdamW state, global step, training settings, dataset identity, scheduler
version, PyTorch CPU RNG state, training sampler RNG state, and the Apple MPS
RNG state for MPS runs. The training code uses PyTorch RNGs. Validation
recreates its own fixed-seed sampler each time. The optimizer restores its
moment tensors on the parameter device. The scheduler calculates the next
rate from the restored global step and original schedule.

Training validates the CSV through the saved step before appending. A suffix
after that step, including a partially written row, is discarded and replayed.
Missing or inconsistent rows at or before the saved step stop the run with an
error. The run directory is locked while training on macOS or Linux. Each
subsequent checkpoint records the source step and timestamp of the resume.
A checkpoint already at the target step exits without another update.

Legacy checkpoints remain usable for generation and evaluation. The training
CLI rejects them when the full resume state is absent. Resume requires the same
resolved device, PyTorch version, and platform recorded at the start of the run.
Use the same hardware and environment for reproducibility. CPU bitwise parity
was verified for the short deterministic experiment below. Apple MPS resume
was smoke-tested for successful continuation and RNG restoration. Bitwise
parity on MPS is unverified.

### Stage A.1 test results

- The CPU test interrupted a six-step run immediately after publishing the
  step-two checkpoint and then resumed at step three. The uninterrupted and
  resumed runs matched exactly at step six for weights, AdamW state, CPU
  and sampler RNG states, train and validation losses, and learning rates.
  The ending rate was `3e-5`. The CSV retained the saved prefix and contained
  exactly steps 1 through 6.
- The Apple MPS test resumed from step two, restored the saved MPS RNG state,
  and finished step six with finite weights and a complete metrics history.
- All 13 Mini LLM tests and all 6 backend tests passed on the Apple Silicon
  test machine. These checks used temporary run directories.

```sh
python -m unittest -v mini_llm.test_evaluation mini_llm.test_resume
python -m unittest discover -s tests -v
```

## Generate

Use the checkpoint path printed by the training command.

```sh
python -m mini_llm.generate mini_llm/runs/RUN_ID/checkpoint.pt \
  --device auto --prompt 'First Citizen:' --new-tokens 200 --temperature 0.8 --top-k 20
```

The prompt must use characters in the saved vocabulary. Generation samples
one character at a time and uses at most the last 256 characters with the
default configuration. Sampling is seeded. The baseline recomputes the
context each time and has no key-value cache.

## Stage A evaluation and benchmarking

Use an existing checkpoint and the local checksum-verified dataset cache.
These commands create fresh result directories under
`mini_llm/evaluations/`. Run each benchmark as its own CLI process.

```sh
first=$(python -m mini_llm.evaluate mini_llm/runs/RUN_A/checkpoint.pt --device auto)
python -m mini_llm.benchmark "$first/metrics.json"

second=$(python -m mini_llm.evaluate mini_llm/runs/RUN_B/checkpoint.pt --device auto)
python -m mini_llm.benchmark "$second/metrics.json"

python -m mini_llm.compare "$first/metrics.json" "$second/metrics.json"
python -m unittest -v mini_llm.test_evaluation
```

An evaluation directory contains `metrics.json`, `samples.json`, and
`benchmark.json` after benchmarking. The comparison command writes
`comparison.csv` and the available quality, speed, and memory charts in
`plots/` under a separate timestamped directory. `--output-root` changes
the evaluation or comparison destination. To rebenchmark with different
settings, create a new evaluation directory. An existing benchmark is
preserved. Use `--checkpoint` on the benchmark command if the same checkpoint
was moved. Its SHA-256 must match the report.

### Memory monitoring

Training and the inference benchmark enable memory monitoring by default.
Set `--memory-interval-ms` to change the nominal sampling interval (default
20 ms, minimum 1 ms). Use `--no-memory-monitor` to skip periodic sampling.
The inference benchmark still records the original point-in-time snapshots
with sampling disabled.

```sh
python -m mini_llm.train --device mps --batch-size 4 --steps 5 --warmup 1 \
  --eval-every 1 --eval-batches 2 --memory-interval-ms 20
python -m mini_llm.train --resume mini_llm/runs/RUN_ID/checkpoint.pt --memory-interval-ms 50
python -m mini_llm.benchmark mini_llm/evaluations/EVAL_ID/metrics.json --memory-interval-ms 20
```

- **Current process RSS** is resident process memory from psutil.
- **Native process lifetime peak RSS** is the OS high-water mark from
  `getrusage`, in bytes on macOS and converted from KiB on Linux. Reports
  show it at the start and end. The end value can include activity before
  the monitored window.
- **Live MPS tensor allocation** is PyTorch's current tensor allocation.
  **MPS driver allocation** is the larger driver-side footprint reported
  by PyTorch, including allocations such as allocator caches.
- **Sampled peaks** are maxima across periodic and boundary samples within
  the session. Scheduling jitter and short-lived spikes limit precision.
  PyTorch 2.15.0 on the tested Mac exposes current MPS counters and provides
  no native MPS peak counters. Unavailable measurements are JSON `null`.
  RSS and the MPS counters overlap on unified memory. Keep them separate.

Training writes one JSON file per invocation in `RUN_ID/memory/`, with
timestamped bytes, sampling interval, sample count, phases and peak summaries.
The window covers preprocessing, model initialization and optional state
restoration, forward/backward, optimizer, validation and checkpoint writes.
Checkpoint deserialization before resume validation can contribute to
lifetime RSS before the sampling window. Each resume profile records its
source step and leaves previous session reports intact. Sampling does not
change `metrics.csv`, checkpoint schema or saved training options.

Inference first runs the normal timing benchmark. A fresh spawned process
then repeats model loading, warmup and measured generation with the sampler.
The sampler does not synchronize MPS. `benchmark.json` preserves the original
timing fields and adds `memory_profile` with the timeline, peaks and timings
of the profiled pass for estimating sampling overhead. Comparison converts
bytes to MiB, leaves unavailable cells blank and plots sampled peaks,
lifetime RSS and available timelines. Old benchmark files remain supported.
A shorter interval increases sampling work. Training step times can include
sampling overhead. Inference profiling also adds a second pass to total
benchmark wall time.

#### Stage A.2 smoke measurements

Apple M4, PyTorch 2.15.0, 20 ms sampling. Training used the default model
with five steps, batch size 4 and two validation batches per step. Inference
used the existing step-five MPS checkpoint on both devices, three prompts,
64 new tokens per prompt, two warmups and five measured repetitions.

| Session | Samples | Sampled RSS peak (MiB) | Lifetime RSS at end (MiB) | Sampled MPS tensor peak (MiB) | Sampled MPS driver peak (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU training | 88 | 867.67 | 867.67 | — | — |
| MPS training | 88 | 495.58 | 495.58 | 233.96 | 350.61 |
| CPU inference profile | 162 | 335.44 | 335.44 | — | — |
| MPS inference profile | 253 | 475.06 | 475.48 | 29.78 | 42.03 |

| Device | Timing pass with profiling enabled (ms) | Separate profiled pass (ms) | Timing pass with profiling disabled (ms) |
| --- | ---: | ---: | ---: |
| CPU | 163.53 | 184.77 | 173.00 |
| MPS | 142.32 | 143.76 | 142.81 |

Values are median generation times. Relative to the unprofiled pass within
the same invocation, the profiled pass took about 13% longer on CPU and 1%
longer on MPS. Separate processes and run-to-run variation also affect these
differences. All 18 Mini LLM tests and all six backend tests passed, including
CPU/MPS sampling, exception cleanup, resume and legacy report compatibility.

### Validation protocol

The evaluator reconstructs the model and ordered character vocabulary
from the checkpoint and checks that vocabulary against the one fitted to
the original training split. It scores the held-out tail in order using
the original causal next-token objective. Windows have nonoverlapping
targets. Each window starts with the character immediately before its
first target and resets positional indices. The final partial window
is included. The first validation character supplies context only,
giving 111,539 scored targets for Tiny Shakespeare.

- **Validation loss** is the sum of target negative log-likelihoods in
  nats divided by the number of scored tokens. The shorter final window
  contributes in proportion to its target count.
- **Perplexity** is the exponential of the validation loss and depends
  on the token units used by the model.
- **Bits per byte** divides the same total negative log-likelihood by
  ln(2) and the UTF-8 byte count of the exact scored text. The character
  tokenizer has a lossless mapping to this text. The first validation
  character is excluded from both totals.

This is a blockwise full-split score. Context shrinks at block boundaries.
The sampled validation loss in training logs uses a different protocol.
The logged training time is the sum of recorded training-step durations
through the saved step and excludes validation and checkpoint I/O.
Reports record model and scoring context lengths separately, along with the
checkpoint, tokenizer and scored-text hashes. Use identical scoring context
(`--context`, no greater than the smallest checkpoint context) for matched
character-model comparisons. Keep the fixed prompts, seed, generation
settings, device and thread count consistent for controlled measurements.
Defaults are three fixed prompts, 64 new tokens per prompt, temperature
0.8, top-k 20, and seed 1337 reset for each prompt. Sampling is reproducible
within a matching execution environment. Device and library changes can
change numerical results or samples.

### Benchmark protocol

The benchmark reads its prompts and sampling settings from `metrics.json`.
It runs two warmups and five measured repetitions per prompt by default.
The report excludes warmups and stores each measured trial and the median
across all measured prompt-trials.
Load time is measured once per invocation and includes checkpoint
deserialization, model construction, weight loading and device transfer.
The checkpoint is hashed before timing, so load timing can benefit from
the filesystem cache. The checkpoint size includes optimizer state.

Time to first token starts before prompt encoding and ends when the first
sampled token ID is ready. Total generation time also includes decoding.
Throughput divides generated tokens or generated Unicode characters by
total generation time and excludes the prompt from the numerator. MPS
synchronizes at timing boundaries. The generation path samples on CPU and
recomputes context on every token.

Process RSS from psutil is resident process memory. MPS allocated memory
is the amount held by live PyTorch MPS tensors. These snapshots do not measure peak memory or total unified memory usage. Snapshots are taken before
loading, after loading, after warmup and after each timed trial. The
comparison shows median post-trial snapshots. CPU reports omit MPS
measurements and the comparison leaves unavailable values blank.

### Measured Stage A smoke reference

The MPS-trained checkpoint was saved after five smoke-training steps.
The model has 7,501,120 trainable parameters, six pre-normalized decoder
blocks, five causal SDPA heads, width 320, 256 positions, and tied input
and output embeddings. Its character vocabulary has 65 entries. Full-split
evaluation on MPS scored 111,539 tokens across 111,539 UTF-8 bytes, with
cross-entropy **3.441037 nats/token**, perplexity **31.2193**, and
**4.964366 bits/byte**.

Both benchmark columns use that same checkpoint on an Apple M4 with
16 GB unified memory and PyTorch 2.15.0. Settings were seed 1337,
temperature 0.8, top-k 20, 64 new tokens per prompt, two warmups and five
measured repetitions per prompt. The three prompts were `First Citizen:`,
`ROMEO:`, and `To be, or not to be`.

| Metric | CPU (one thread) | Apple MPS |
| --- | ---: | ---: |
| Model load (single measurement) | 105.8 ms | 121.5 ms |
| First token (median) | 2.38 ms | 2.22 ms |
| Total generation (median) | 192.95 ms | 145.44 ms |
| Generated tokens/s (median) | 331.7 | 440.1 |
| Generated characters/s (median) | 331.7 | 440.1 |
| Process RSS (median post-trial) | 342.6 MiB | 466.3 MiB |
| Live MPS tensor allocation (median post-trial) | — | 28.7 MiB |
| Checkpoint file | 85.9 MiB | 85.9 MiB |

MPS delivered approximately **1.33×** the CPU throughput on this workload.
The reference run predates memory profiling. Process RSS and live MPS allocation
describe separate quantities. The model-load measurement may benefit
from filesystem caching.

All six Stage A tests passed, including CPU and MPS smoke evaluation.
A repeated CPU evaluation reproduced the quality metrics and sample JSON
exactly. Checkpoint hashes remained unchanged. Both checkpoints in this smoke experiment
were trained for five steps. These results establish a pipeline and
inference performance reference.

### Before Stage B

Keep the pinned raw corpus and its character split boundary. Fit BPE on the
training text only, persist its complete tokenizer artifact and fingerprint,
and extend the checkpoint loader to reconstruct it. Define and verify a
shared scored UTF-8 span before comparing bits per byte across tokenizers.
Account explicitly for first-token context, special tokens and byte
boundaries. Report context in tokens and document how much raw text each
context covers. For inference, keep prompts and sampling settings fixed
and record any output-budget difference caused by tokenizer granularity.
Use characters per second alongside tokens per second. Plan matched
training budgets and a fully trained character reference before drawing
quality conclusions. The comparison tool accepts tokenizer identities
and warns when perplexity or token throughput spans different tokenizers.

## Architecture and comparison

The default baseline has 7,501,120 trainable parameters. It uses a
65-character vocabulary, 256 learned positions,
six pre-normalized decoder blocks, a width of 320, and five attention heads
of width 64. Each block adds attention and a 4× GELU feed-forward network
through separate residual connections. A final layer norm feeds a
next-character prediction head that shares the token embedding weights.

The fused projection produces query, key, and value vectors for each token
and head. Each query scores keys using a scaled dot product. The causal mask
excludes positions to the right of the query before softmax. Each output is a
weighted sum of the allowed values. Training cross-entropy compares the
logits at each position with the following character.

`GPT(config, attention_factory=...)` accepts a factory producing a module that
maps `[batch, time, width]` back to that shape with causal behavior. A later
comparison can swap the attention module while keeping the rest of the
model, tokenizer, data windows, and timing procedure fixed. Record parameter
counts, device, batch size, context length, precision, and data budget for
each variant. Standard attention has quadratic compute in context length.
The five-step smoke run verifies mechanics and timing, with too few steps
for conclusions about text quality.

## Verified smoke results

Two five-step runs completed on an Apple M4 Mac with 16 GB of unified
memory and PyTorch 2.15.0. Both used float32, batch size 4, context 256,
and seed 1337. The checksum-verified corpus yielded 1,003,854 training and
111,540 validation characters. Each evaluation used two fixed sampled
validation batches.

| Device | Train loss, step 1 → 5 | Validation loss, step 1 → 5 | First step | Median of steps 2–5 |
| --- | ---: | ---: | ---: | ---: |
| MPS | 4.2527 → 3.3708 | 3.6892 → 3.5028 | 2.1087 s | 43.4 ms |
| CPU, one thread | 4.2337 → 3.3693 | 3.6844 → 3.5043 | 0.1580 s | 137.2 ms |

Both runs produced `[4, 256, 65]` logits, finite losses and nonzero
gradients. Both step-five checkpoints loaded and generated text with
temperature and top-k sampling. Training backpropagates cross-entropy
through the model before clipping gradients and applying the AdamW update.

## Limitations and next steps

Stage A.3 completed the character-level training baseline. Generation samples
verify checkpoint inference. Text quality and conversational capability
remain unestablished, and the model is unsuitable for production chat.

1. Evaluate the final baseline checkpoint on the full validation split.
2. Implement a linear-attention variant and compare it with standard causal
   attention under matched training and measurement conditions.
3. Evaluate supervised fine-tuning (SFT) and possible model routing and
   integration with AI Assistant after the baseline comparison.
