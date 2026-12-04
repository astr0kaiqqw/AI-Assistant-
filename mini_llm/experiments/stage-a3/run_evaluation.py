"""Evaluate and benchmark each supplied checkpoint on CPU and MPS."""
import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

from mini_llm.evaluate import PROMPTS, write_json
from mini_llm.generate import generate, load_checkpoint


def execute(module, *args, capture=False):
    return subprocess.run([sys.executable, "-m", module, *map(str, args)], check=True,
                          text=True, capture_output=capture,
                          env={**os.environ, "PYTORCH_ENABLE_MPS_FALLBACK": "0"}).stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Final baseline checkpoint")
    parser.add_argument("output_dir", type=Path, help="New directory for reports")
    parser.add_argument("--smoke-cpu", type=Path)
    parser.add_argument("--smoke-mps", type=Path)
    args = parser.parse_args()
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    settings = config["benchmark"]
    eval_options = [arg for key in ("cpu_threads", "seed", "new_tokens", "temperature", "top_k", "batch_size")
                    for arg in ("--" + key.replace("_", "-"), settings[key])]
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for name, checkpoint in (("baseline", args.checkpoint), ("smoke-cpu", args.smoke_cpu),
                             ("smoke-mps", args.smoke_mps)):
        if checkpoint is None:
            continue
        for device in ("cpu", "mps"):
            output = args.output_dir / name / device
            evaluation = Path(execute("mini_llm.evaluate", checkpoint, "--device", device,
                                      "--output-root", output, *eval_options, capture=True).strip())
            execute("mini_llm.benchmark", evaluation / "metrics.json", "--device", device,
                    "--warmups", settings["warmups"], "--repetitions", settings["repetitions"],
                    "--memory-interval-ms", config["memory_interval_ms"])
            record = json.loads((evaluation / "benchmark.json").read_text())
            with (evaluation / "benchmark.csv").open("x", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=record["trials"][0].keys())
                writer.writeheader()
                writer.writerows(record["trials"])

    import torch

    device = torch.device("mps")
    torch.set_num_threads(settings["cpu_threads"])
    model, tokenizer, step = load_checkpoint(args.checkpoint, device)
    samples = [
        {"prompt": prompt, "temperature": temperature, "seed": seed,
         "full_text": generate(model, tokenizer, prompt, 128, temperature, 20, seed, device)}
        for temperature in (0.5, 0.8, 1.0)
        for seed in (42, 1337)
        for prompt in PROMPTS
    ]
    write_json(args.output_dir / "generation-samples.json",
               {"device": str(device), "step": step, "new_tokens": 128, "top_k": 20, "samples": samples})


if __name__ == "__main__":
    main()
