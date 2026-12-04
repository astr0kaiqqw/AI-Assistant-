# Stage A.3 reproducibility

Run from the repository root with the [development environment](../../../README.md#run-tests). The recorded run used native arm64 Python 3.13.9 and PyTorch 2.15.0 on an Apple M4 with 16 GiB unified memory. [config.json](config.json) records the model, training options, Tiny Shakespeare checksum and split, and benchmark protocol.

Create a new directory under the ignored Mini LLM runs directory. The launcher checks MPS, the dataset, the model size, dependencies and tests. It runs the 50-step pilot first and stops on a training error or failed memory check. The full baseline starts from fresh weights. Add the pilot-only flag to stop after the pilot.

~~~sh
export PYTHONPATH=.
export PYTORCH_ENABLE_MPS_FALLBACK=0
experiment=mini_llm/runs/stage-a3-reproduction
.venv/bin/python mini_llm/experiments/stage-a3/run_training.py "$experiment"
~~~

The dataset loader reuses a checksum-verified cache and downloads it when absent. The CPU-side data sampler provides batches to MPS. Evaluation takes place every 100 steps, checkpointing every 500 and at completion. Keep the run directory on a filesystem that supports hard links for numbered snapshots.

If interrupted after a checkpoint, resume in the original directory. The checkpoint supplies the saved training settings and random number generator states.

~~~sh
.venv/bin/python -m mini_llm.train --resume "$experiment/baseline/checkpoint.pt" --memory-interval-ms 20
~~~

Evaluate the same final checkpoint on both devices. Append the optional smoke arguments when those local checkpoints are available.

~~~sh
.venv/bin/python mini_llm/experiments/stage-a3/run_evaluation.py \
  "$experiment/baseline/checkpoint.pt" "$experiment/evaluation" \
  --smoke-cpu mini_llm/runs/smoke.xDXBTh/cpu/checkpoint.pt \
  --smoke-mps mini_llm/runs/smoke.xDXBTh/mps/checkpoint.pt
.venv/bin/python -m pytest -v --durations=0
~~~

The evaluator writes held-out metrics, benchmark JSON and trial CSVs, memory profiles, and 18 generation samples. Memory profiling is performed by a separate benchmark process. Exact timings and samples can vary across systems.
