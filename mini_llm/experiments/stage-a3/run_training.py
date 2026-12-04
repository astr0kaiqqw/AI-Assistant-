"""Run the checksum-verified Stage A.3 pilot and full MPS baseline."""
import argparse
import csv
import json
import math
import os
import statistics
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import psutil
import torch

from mini_llm.data import DEFAULT_DATA, dataset_splits, load_dataset
from mini_llm.evaluate import file_sha256, write_json
from mini_llm.generate import read_checkpoint
from mini_llm.model import GPT, ModelConfig

CONFIG = Path(__file__).with_name("config.json")


def preflight(config):
    if sys.prefix == sys.base_prefix:
        raise SystemExit("Activate the repository virtual environment.")
    if not torch.backends.mps.is_available():
        raise SystemExit("Stage A.3 requires an available MPS device.")
    subprocess.run([sys.executable, "-m", "pip", "check"], check=True)
    subprocess.run([sys.executable, "-m", "pytest", "-q"], check=True)
    text = load_dataset(DEFAULT_DATA)
    tokenizer, train, validation = dataset_splits(text)
    digest = file_sha256(DEFAULT_DATA)
    dataset = config["dataset"]
    assert digest == dataset["sha256"]
    assert len(train) == dataset["train_characters"]
    assert len(validation) == dataset["validation_characters"]
    split = dataset["validation_boundary"]
    assert tokenizer.decode(train.tolist()) == text[:split]
    assert tokenizer.decode(validation.tolist()) == text[split:]
    assert len(tokenizer.vocabulary) == config["model"]["vocab_size"]
    model = GPT(ModelConfig(**config["model"]))
    assert sum(p.numel() for p in model.parameters()) == config["parameters"]
    if psutil.disk_usage(".").free < 2 * 1024**3:
        raise SystemExit("Insufficient free disk space for the checkpoint series.")
    return {"git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "git_status": subprocess.check_output(["git", "status", "--short"], text=True),
            "python": sys.version, "torch": str(torch.__version__), "memory": psutil.virtual_memory()._asdict(),
            "disk": psutil.disk_usage(".")._asdict(), "dataset": dataset}


def run(root, name, settings, interval):
    command = [sys.executable, "-m", "mini_llm.train", "--run-dir", str(root / name),
               "--memory-interval-ms", str(interval)]
    for key, value in settings.items():
        command.extend(("--" + key.replace("_", "-"), str(value)))
    start = perf_counter()
    with (root / f"{name}.log").open("x") as log:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, env={**os.environ, "PYTORCH_ENABLE_MPS_FALLBACK": "0"})
        with process:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            status = process.wait()
        if status:
            raise subprocess.CalledProcessError(status, command)
    wall = perf_counter() - start
    run_dir = root / name
    with (run_dir / "metrics.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    checkpoint = read_checkpoint(run_dir / "checkpoint.pt")
    assert checkpoint["step"] == settings["steps"]
    assert [int(row["step"]) for row in rows] == list(range(1, settings["steps"] + 1))
    seconds = [float(row["step_seconds"]) for row in rows]
    assert all(math.isfinite(value) and value > 0 for value in seconds)
    assert all(math.isfinite(float(row["train_loss"])) for row in rows)
    assert all(math.isfinite(float(row["validation_loss"])) for row in rows if row["validation_loss"])
    profile = json.loads(next((run_dir / "memory").glob("*.json")).read_text())
    assert profile["completed"] and profile["device"] == "mps"
    peaks = profile["sampled_peak_bytes"]
    assert all(value and value > 0 for value in peaks.values())
    tokens = len(rows) * settings["context"] * settings["batch_size"]
    summary = {"command": command, "wall_seconds": wall, "update_seconds": math.fsum(seconds),
               "mean_step_seconds": statistics.fmean(seconds), "processed_tokens": tokens,
               "update_tokens_per_second": tokens / math.fsum(seconds), "wall_tokens_per_second": tokens / wall,
               "sampled_peak_bytes": peaks}
    write_json(root / f"{name}-summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="New directory for this experiment")
    parser.add_argument("--pilot-only", action="store_true")
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text())
    env = preflight(config)
    args.run_dir.mkdir(parents=True, exist_ok=False)
    write_json(args.run_dir / "environment.json", env)
    train = config["training"]
    pilot = run(args.run_dir, "pilot", {**train, "steps": config["pilot_steps"]}, config["memory_interval_ms"])
    memory = psutil.virtual_memory()
    if max(pilot["sampled_peak_bytes"].values()) >= 0.8 * memory.total or memory.available <= 1024**3:
        raise SystemExit("Pilot exceeded the memory preflight limits.")
    if not args.pilot_only:
        run(args.run_dir, "baseline", train, config["memory_interval_ms"])


if __name__ == "__main__":
    main()
