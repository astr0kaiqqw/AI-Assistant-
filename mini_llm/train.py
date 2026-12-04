import argparse
import csv
import fcntl
import json
import math
import os
import platform
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4
from statistics import median
from time import perf_counter

import torch

from mini_llm.data import (
    DATASET_SHA256, DATASET_URL, DEFAULT_DATA, PACKAGE_DIR, dataset_splits, load_dataset,
    sample_batch,
)
from mini_llm.generate import read_checkpoint
from mini_llm.memory import DEFAULT_INTERVAL_MS, MemoryMonitor, validate_interval
from mini_llm.model import GPT, ModelConfig
from mini_llm.runtime import select_device, synchronize


def learning_rate(step: int, steps: int, warmup: int, peak: float, floor: float) -> float:
    if step <= warmup:
        return peak * step / warmup
    progress = (step - max(warmup, 1)) / max(steps - max(warmup, 1), 1)
    return floor + (peak - floor) * (1 + math.cos(math.pi * progress)) / 2


@torch.no_grad()
def validation_loss(model, data, args, device) -> float:
    model.eval()
    generator = torch.Generator().manual_seed(args.seed + 1)
    losses = []
    for _ in range(args.eval_batches):
        inputs, targets = sample_batch(data, args.batch_size, args.context, generator, device)
        _, loss = model(inputs, targets)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


TRAINING_DEFAULTS = {
    "device": "auto", "cpu_threads": 1, "seed": 1337, "context": 256, "layers": 6,
    "heads": 5, "width": 320, "dropout": 0.1, "batch_size": 8, "steps": 3000,
    "weight_decay": 0.1, "checkpoint_every": 0,
    "warmup": 100, "lr": 3e-4, "min_lr": 3e-5, "eval_every": 500, "eval_batches": 16,
}
METRICS_HEADER = ("step", "train_loss", "validation_loss", "learning_rate", "step_seconds")


def training_settings(settings):
    return {"weight_decay": 0.1, "checkpoint_every": 0, **settings}


def step_rate(step, args):
    return learning_rate(step, args.steps, args.warmup, args.lr, args.min_lr)


def atomic_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def save_checkpoint(run_dir, model, optimizer, vocabulary, step, *, resume_state=None) -> None:
    temporary = run_dir / "checkpoint.tmp"
    checkpoint = {
        "format_version": 1,
        "attention": "causal_sdpa",
        "model_config": asdict(model.config),
        "vocabulary": vocabulary,
        "step": step,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
    }
    if resume_state is not None:
        checkpoint["resume_state"] = resume_state
    with temporary.open("wb") as file:
        torch.save(checkpoint, file)
        file.flush()
        os.fsync(file.fileno())
    temporary.replace(run_dir / "checkpoint.pt")


def resume_state(metadata, sampler, device, events):
    return {
        "version": 1,
        "schedule": "linear_warmup_cosine_v1",
        "run": metadata,
        "events": events,
        "cpu_rng": torch.get_rng_state(),
        "sampler_rng": sampler.get_state(),
        "mps_rng": torch.mps.get_rng_state() if device.type == "mps" else None,
    }


def resume_options(checkpoint, overrides):
    state = checkpoint.get("resume_state")
    if state is None:
        raise ValueError("Legacy checkpoint lacks full training state and cannot be resumed. "
                         "It remains usable for generation and evaluation.")
    if (not isinstance(state, dict)
            or not {"run", "cpu_rng", "sampler_rng", "mps_rng", "events"} <= state.keys()
            or not isinstance(state["run"], dict)
            or "optimizer_state" not in checkpoint):
        raise ValueError("Checkpoint is missing required training resume fields")
    if state.get("version") != 1 or state.get("schedule") != "linear_warmup_cosine_v1":
        raise ValueError("Unsupported training resume format or LR schedule")
    run = state["run"]
    settings = run.get("training")
    if not isinstance(settings, dict):
        raise ValueError("Checkpoint is missing training configuration")
    settings = training_settings(settings)
    if not TRAINING_DEFAULTS.keys() <= settings.keys():
        raise ValueError("Checkpoint is missing training configuration")
    for key in TRAINING_DEFAULTS:
        default = TRAINING_DEFAULTS[key]
        if type(settings[key]) is not type(default):
            raise ValueError(f"Invalid saved training option: --{key.replace('_', '-')}")
        if key in overrides and overrides[key] != settings[key]:
            raise ValueError(f"Resume configuration mismatch: --{key.replace('_', '-')} "
                             f"must remain {settings[key]!r}")
    return {key: settings[key] for key in TRAINING_DEFAULTS}


def restore_metrics(path, step, args):
    # The metrics row is flushed before its checkpoint is published. An interruption
    # can leave an uncheckpointed suffix, which must be replayed from the saved RNGs.
    with path.open("rb") as file:
        header = file.readline()
        if tuple(next(csv.reader([header.decode("utf-8")]), ())) != METRICS_HEADER:
            raise ValueError("Invalid metrics.csv header")
        for expected in range(1, step + 1):
            try:
                line = file.readline()
                row = next(csv.reader([line.decode("utf-8")], strict=True))
                recorded, loss, val, rate, seconds = row
                eval_step = expected % args.eval_every == 0 or expected == args.steps
                if (not line.endswith(b"\n") or int(recorded) != expected
                        or bool(val) != eval_step or float(rate) != step_rate(expected, args)
                        or not all(math.isfinite(float(value)) for value in (loss, seconds, val or "0"))
                        or float(seconds) < 0):
                    raise ValueError
            except (ValueError, StopIteration) as error:
                raise ValueError(f"metrics.csv is missing or inconsistent at saved step {expected}") from error
        boundary = file.tell()
        has_tail = bool(file.read(1))
        if has_tail:
            file.seek(0)
            prefix = file.read(boundary)
    if has_tail:
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as file:
            file.write(prefix)
            file.flush()
            os.fsync(file.fileno())
        temporary.replace(path)
        print(f"Discarded uncheckpointed metrics after step {step}; those steps will be replayed.", flush=True)


def train(args) -> None:
    interval = getattr(args, "memory_interval_ms", DEFAULT_INTERVAL_MS)
    validate_interval(interval)
    monitoring = not getattr(args, "no_memory_monitor", False)
    if not args.resume:
        validate_options(argparse.Namespace(**{**TRAINING_DEFAULTS, **vars(args)}))
    checkpoint_path = args.resume.resolve(strict=True) if args.resume else None
    if checkpoint_path:
        run_dir = checkpoint_path.parent
        if checkpoint_path.name != "checkpoint.pt" or (args.run_dir and args.run_dir.resolve() != run_dir):
            raise ValueError("Resume requires the original run directory and its checkpoint.pt")
    else:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        run_dir = (args.run_dir or PACKAGE_DIR / "runs" / stamp).resolve()
        run_dir.mkdir(parents=True, exist_ok=False)

    with (run_dir / ".training.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"Another training process is using {run_dir}") from error
        checkpoint = read_checkpoint(checkpoint_path) if checkpoint_path else None
        options = vars(args).copy()
        if checkpoint is not None:
            options.update(resume_options(checkpoint, options))
            if options.get("data") is None:
                options["data"] = Path(checkpoint["resume_state"]["run"].get("data", str(DEFAULT_DATA)))
        settings = {**TRAINING_DEFAULTS, **options}
        settings["data"] = (settings.get("data") or DEFAULT_DATA).resolve()
        args = argparse.Namespace(**settings)
        validate_options(args)
        device = select_device(args.device)
        monitor = MemoryMonitor(device, interval) if monitoring else None
        if monitor is None:
            run_training(args, run_dir, checkpoint, device, None)
        else:
            try:
                with monitor:
                    run_training(args, run_dir, checkpoint, device, monitor)
            finally:
                if monitor.completed is not None:
                    directory = run_dir / "memory"
                    directory.mkdir(exist_ok=True)
                    path = directory / f"session-{uuid4().hex}.json"
                    atomic_json(path, {
                        **monitor.report(),
                        "resumed_from_step": checkpoint["step"] if checkpoint else None,
                        "target_step": args.steps,
                    })
                    print(f"Memory report: {path}", flush=True)


def restore_training_state(model, optimizer, sampler, checkpoint, device, expected_lr):
    state = checkpoint["resume_state"]
    try:
        model.load_state_dict(checkpoint["model_state"])
        expected_groups = optimizer.state_dict()["param_groups"]
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        for group, expected in zip(optimizer.state_dict()["param_groups"], expected_groups, strict=True):
            if {**group, "lr": expected["lr"]} != expected:
                raise ValueError("Saved AdamW configuration does not match this run")
        if any(group["lr"] != expected_lr for group in optimizer.param_groups):
            raise ValueError("Saved optimizer learning rate does not match the scheduler")
        if not optimizer.state or any(
            entry["step"].item() != checkpoint["step"] or any(
                entry[key].device != parameter.device or entry[key].shape != parameter.shape
                for key in ("exp_avg", "exp_avg_sq")
            )
            for parameter, entry in optimizer.state.items()
        ) or len(optimizer.state) != len(list(model.parameters())):
            raise ValueError("Saved AdamW state does not match the model or global step")
        if device.type == "mps":
            if state["mps_rng"] is None:
                raise ValueError("Checkpoint is missing Apple MPS RNG state")
            torch.mps.set_rng_state(state["mps_rng"])
        torch.set_rng_state(state["cpu_rng"])
        sampler.set_state(state["sampler_rng"])
    except (KeyError, TypeError, AttributeError, RuntimeError) as error:
        raise ValueError(f"Invalid model, optimizer or RNG state: {error}") from error


def run_training(args, run_dir, checkpoint, device, monitor):
    if monitor:
        monitor.phase = "data_preprocessing"
    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(args.seed)
    sampler = torch.Generator().manual_seed(args.seed)
    tokenizer, training, validation = dataset_splits(load_dataset(args.data))
    config = ModelConfig(
        len(tokenizer.vocabulary), args.context, args.layers, args.heads, args.width, args.dropout
    )
    if args.context >= min(len(training), len(validation)):
        raise ValueError("Context must be shorter than both dataset splits")
    if monitor:
        monitor.phase = "model_initialization"
    model = GPT(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, foreach=False)
    if monitor:
        monitor.sample()
    params = sum(parameter.numel() for parameter in model.parameters())
    metadata = {
        "model": asdict(config),
        "training": {key: getattr(args, key) for key in TRAINING_DEFAULTS},
        "data": str(args.data),
        "dataset": {
            "source": DATASET_URL, "sha256": DATASET_SHA256,
            "train_characters": len(training), "validation_characters": len(validation),
        },
        "device": str(device),
        "torch": str(torch.__version__),
        "platform": platform.platform(),
        "attention": "causal_sdpa",
        "parameters": params,
    }

    saved_step = 0
    events = []
    metrics_path = run_dir / "metrics.csv"
    if checkpoint is not None:
        state = checkpoint["resume_state"]
        saved_step = checkpoint["step"]
        if not 0 < saved_step <= args.steps or (saved_step != args.steps and saved_step % (args.checkpoint_every or args.eval_every)):
            raise ValueError("Invalid checkpoint step for this training schedule")
        for key in ("model", "dataset", "device", "torch", "platform"):
            if state["run"].get(key) != metadata[key]:
                raise ValueError(f"Resume {key} mismatch with the saved run")
        if checkpoint["model_config"] != metadata["model"] or checkpoint["vocabulary"] != tokenizer.vocabulary:
            raise ValueError("Checkpoint architecture or tokenizer vocabulary does not match this run")
        config_file = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        tokenizer_file = json.loads((run_dir / "tokenizer.json").read_text(encoding="utf-8"))
        if not isinstance(config_file, dict):
            raise ValueError("Invalid run config.json")
        if isinstance(config_file.get("training"), dict):
            config_file["training"] = training_settings(config_file["training"])
        for key in ("model", "training", "dataset", "device", "torch", "platform"):
            if config_file.get(key) != metadata[key]:
                raise ValueError(f"Run config.json {key} does not match the checkpoint")
        if tokenizer_file != {"type": "character", "vocabulary": tokenizer.vocabulary}:
            raise ValueError("Run tokenizer.json does not match the checkpoint")
        if not isinstance(state["events"], list):
            raise ValueError("Invalid checkpoint resume history")
        if monitor:
            monitor.phase = "checkpoint_restore"
        restore_training_state(model, optimizer, sampler, checkpoint, device, step_rate(saved_step, args))
        if monitor:
            monitor.sample()
        restore_metrics(metrics_path, saved_step, args)
        if saved_step == args.steps:
            print(f"Run already reached target step {saved_step}.", flush=True)
            return
        events = [*state["events"], {"from_step": saved_step, "at_utc": datetime.now(UTC).isoformat()}]
        print(f"Resuming at step {saved_step + 1} of {args.steps}.", flush=True)
    else:
        atomic_json(run_dir / "config.json", metadata)
        atomic_json(run_dir / "tokenizer.json", {"type": "character", "vocabulary": tokenizer.vocabulary})

    print(f"Device: {device} | Parameters: {params:,} | Run: {run_dir}", flush=True)
    print(f"Dataset: {len(training):,} train / {len(validation):,} validation characters", flush=True)

    times = []
    model.train()
    with metrics_path.open("a" if checkpoint else "x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if checkpoint is None:
            writer.writerow(METRICS_HEADER)
        for step in range(saved_step + 1, args.steps + 1):
            rate = step_rate(step, args)
            optimizer.param_groups[0]["lr"] = rate
            synchronize(device)
            start = perf_counter()
            inputs, targets = sample_batch(training, args.batch_size, args.context, sampler, device)
            optimizer.zero_grad(set_to_none=True)
            sample_boundary = monitor is not None and step == saved_step + 1
            if monitor:
                monitor.phase = "forward"
            logits, loss = model(inputs, targets)
            if sample_boundary:
                monitor.sample()
            if monitor:
                monitor.phase = "backward"
            loss.backward()
            if sample_boundary:
                monitor.sample()
            if monitor:
                monitor.phase = "optimizer"
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            synchronize(device)
            elapsed = perf_counter() - start
            if sample_boundary:
                monitor.sample()
            times.append(elapsed)
            train_loss = loss.item()
            if step == 1:
                print(
                    f"Shapes: X {tuple(inputs.shape)}, Y {tuple(targets.shape)}, "
                    f"logits {tuple(logits.shape)} | initial gradient norm {norm.item():.4f}",
                    flush=True,
                )

            val = None
            if step % args.eval_every == 0 or step == args.steps:
                if monitor:
                    monitor.phase = "validation"
                val = validation_loss(model, validation, args, device)
                if monitor:
                    monitor.sample()
                print(f"Step {step}: train={train_loss:.4f} val={val:.4f} lr={rate:.3g}", flush=True)
            writer.writerow((step, train_loss, "" if val is None else val, rate, elapsed))
            file.flush()
            if step % (args.checkpoint_every or args.eval_every) == 0 or step == args.steps:
                if monitor:
                    monitor.phase = "checkpoint_save"
                os.fsync(file.fileno())
                save_checkpoint(
                    run_dir, model, optimizer, tokenizer.vocabulary, step,
                    resume_state=resume_state(metadata, sampler, device, events),
                )
                if args.checkpoint_every:
                    (run_dir / f"checkpoint-{step:06d}.pt").hardlink_to(run_dir / "checkpoint.pt")
                if monitor:
                    monitor.sample()

    typical = median(times[1:] or times)
    tokens_per_second = args.batch_size * args.context / typical
    print(
        f"Training steps: first={times[0]:.4f}s median after first={typical:.4f}s "
        f"({tokens_per_second:,.0f} tokens/s)",
        flush=True,
    )


def validate_options(args):
    if args.device not in ("auto", "cpu", "mps"):
        raise ValueError("Training device must be auto, cpu or mps")
    if min(args.steps, args.batch_size, args.eval_every, args.eval_batches, args.cpu_threads) < 1:
        raise ValueError("Steps, batch size, evaluation settings and CPU threads must be positive")
    if not 0 <= args.warmup < args.steps:
        raise ValueError("--warmup must be between zero and steps - 1")
    if args.checkpoint_every < 0:
        raise ValueError("Checkpoint interval must be nonnegative")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        raise ValueError("Weight decay must be finite and nonnegative")
    if not math.isfinite(args.lr) or not 0 <= args.min_lr <= args.lr or args.lr <= 0:
        raise ValueError("Learning rates must be finite with 0 <= min-lr <= lr and lr > 0")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train or resume a character-level GPT.")
    parser.add_argument("--memory-interval-ms", type=float, default=DEFAULT_INTERVAL_MS)
    parser.add_argument("--no-memory-monitor", action="store_true")
    parser.add_argument("--resume", type=Path, help="Resume the original run from its checkpoint.pt")
    parser.add_argument("--data", type=Path, help="Checksum-verified dataset cache")
    parser.add_argument("--run-dir", type=Path, help="Run directory")
    for key, default in TRAINING_DEFAULTS.items():
        kwargs = {"choices": ("auto", "mps", "cpu")} if key == "device" else {}
        if key == "steps":
            kwargs["help"] = "Final target step (fixed when resuming)"
        parser.add_argument("--" + key.replace("_", "-"), type=type(default),
                            default=argparse.SUPPRESS, **kwargs)
    args = parser.parse_args()
    try:
        train(args)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Training could not start or complete: {error}\n")


if __name__ == "__main__":
    main()
