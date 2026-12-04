import argparse
import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch

from mini_llm import train as trainer
from mini_llm.generate import read_checkpoint


class Interrupted(Exception):
    pass


class TrainingOptionsTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(patch.object(trainer, "load_dataset", return_value="abcdef" * 100))

    def start(self, directory, **overrides):
        options = dict(resume=None, run_dir=directory, device="cpu", steps=5, warmup=2,
                       context=8, width=16, layers=1, heads=2, batch_size=2, eval_every=3,
                       eval_batches=1, no_memory_monitor=True)
        trainer.train(argparse.Namespace(**(options | overrides)))

    def resume(self, checkpoint, **overrides):
        trainer.train(argparse.Namespace(resume=checkpoint, run_dir=None,
                                         no_memory_monitor=True, **overrides))

    def rows(self, directory):
        with (directory / "metrics.csv").open(newline="") as file:
            return list(csv.DictReader(file))

    def interrupt_before(self, step):
        original = trainer.step_rate

        def rate(current_step, args):
            if current_step == step:
                raise Interrupted
            return original(current_step, args)

        return patch.object(trainer, "step_rate", side_effect=rate)

    def test_weight_decay_is_recorded_and_validated(self):
        run = self.root / "custom"
        self.start(run, weight_decay=0.01)
        path = run / "checkpoint.pt"
        checkpoint = read_checkpoint(path)
        self.assertEqual(checkpoint["optimizer_state"]["param_groups"][0]["weight_decay"], 0.01)
        self.assertEqual(checkpoint["resume_state"]["run"]["training"]["weight_decay"], 0.01)
        with self.assertRaisesRegex(ValueError, "configuration mismatch"):
            self.resume(path, weight_decay=0.1)
        for invalid in (-0.1, float("nan"), float("inf")):
            with self.subTest(value=invalid), self.assertRaisesRegex(ValueError, "Weight decay"):
                self.start(self.root / "invalid", weight_decay=invalid)

    def test_checkpoint_and_validation_intervals_are_independent(self):
        run = self.root / "independent"
        self.start(run, checkpoint_every=2)
        snapshots = sorted(run.glob("checkpoint-*.pt"))
        self.assertEqual([read_checkpoint(path)["step"] for path in snapshots], [2, 4, 5])
        self.assertEqual([int(row["step"]) for row in self.rows(run) if row["validation_loss"]], [3, 5])
        self.assertEqual((run / "checkpoint.pt").read_bytes(), snapshots[-1].read_bytes())

    def test_resume_from_non_validation_checkpoint_matches_uninterrupted(self):
        uninterrupted, resumed = self.root / "reference", self.root / "resume"
        options = dict(checkpoint_every=2, weight_decay=0.01)
        self.start(uninterrupted, **options)
        with self.interrupt_before(3), self.assertRaises(Interrupted):
            self.start(resumed, **options)
        path = resumed / "checkpoint.pt"
        self.assertEqual(read_checkpoint(path)["step"], 2)
        self.assertEqual(self.rows(resumed)[-1]["validation_loss"], "")
        original_snapshot = (resumed / "checkpoint-000002.pt").read_bytes()
        self.resume(path)
        final, reference = read_checkpoint(path), read_checkpoint(uninterrupted / "checkpoint.pt")
        self.assertEqual(final["step"], 5)
        self.assertEqual(final["resume_state"]["events"][0]["from_step"], 2)
        for field in ("model_state", "optimizer_state"):
            torch.testing.assert_close(final[field], reference[field], rtol=0, atol=0)
        for left, right in zip(self.rows(resumed), self.rows(uninterrupted), strict=True):
            self.assertEqual({**left, "step_seconds": None}, {**right, "step_seconds": None})
        self.assertEqual((resumed / "checkpoint-000002.pt").read_bytes(), original_snapshot)

    def test_short_run_finishes_at_the_warmup_rate(self):
        run = self.root / "pilot"
        self.start(run, steps=3, warmup=10, lr=3e-4)
        self.assertEqual([float(row["learning_rate"]) for row in self.rows(run)],
                         [3e-4 * step / 10 for step in range(1, 4)])
        self.assertEqual(read_checkpoint(run / "checkpoint.pt")["step"], 3)

    def test_resume_accepts_older_configuration_without_new_fields(self):
        run = self.root / "legacy"
        with self.interrupt_before(4), self.assertRaises(Interrupted):
            self.start(run)
        path = run / "checkpoint.pt"
        previous = read_checkpoint(path)
        self.assertEqual(previous["step"], 3)
        config_path = run / "config.json"
        config = json.loads(config_path.read_text())
        for settings in (config["training"], previous["resume_state"]["run"]["training"]):
            del settings["weight_decay"]
            del settings["checkpoint_every"]
        config_path.write_text(json.dumps(config))
        torch.save(previous, path)

        self.resume(path)
        final = read_checkpoint(path)
        self.assertEqual(final["step"], 5)
        self.assertEqual(final["optimizer_state"]["param_groups"][0]["weight_decay"], 0.1)
        self.assertEqual(final["resume_state"]["run"]["training"]["checkpoint_every"], 0)
        self.assertFalse(list(run.glob("checkpoint-*.pt")))
