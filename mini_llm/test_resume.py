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

from mini_llm.generate import load_checkpoint, read_checkpoint
from mini_llm.model import GPT, ModelConfig
from mini_llm.train import save_checkpoint, train


class Interrupted(Exception):
    pass


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch("mini_llm.train.load_dataset", return_value="abcdef" * 100))
        self.output = self.enterContext(redirect_stdout(io.StringIO()))

    def start(self, directory, device="cpu"):
        train(argparse.Namespace(
            resume=None, run_dir=directory, device=device, steps=6, warmup=2,
            context=8, width=16, layers=1, heads=2, dropout=0.2, batch_size=2,
            eval_every=2, eval_batches=1,
        ))

    def interrupt(self, directory, device="cpu"):
        def save_and_interrupt(*args, **kwargs):
            save_checkpoint(*args, **kwargs)
            raise Interrupted

        with patch("mini_llm.train.save_checkpoint", side_effect=save_and_interrupt):
            with self.assertRaises(Interrupted):
                self.start(directory, device)
        return directory / "checkpoint.pt"

    def resume(self, checkpoint, **overrides):
        train(argparse.Namespace(resume=checkpoint, run_dir=None, **overrides))

    def rows(self, directory):
        with (directory / "metrics.csv").open(newline="") as file:
            return list(csv.DictReader(file))

    def test_cpu_resume_matches_uninterrupted_training(self):
        uninterrupted = self.root / "a"
        continued = self.root / "b"
        self.start(uninterrupted)
        checkpoint = self.interrupt(continued)
        self.assertEqual(read_checkpoint(checkpoint)["step"], 2)
        metrics = continued / "metrics.csv"
        prefix = metrics.read_bytes()
        with metrics.open("ab") as file:
            file.write(b"3,incomplete row from the interrupted process")
        torch.manual_seed(999)
        self.resume(checkpoint)
        self.assertTrue(metrics.read_bytes().startswith(prefix))
        expected = read_checkpoint(uninterrupted / "checkpoint.pt")
        actual = read_checkpoint(checkpoint)
        self.assertEqual(actual["step"], expected["step"])
        self.assertEqual(actual["step"], 6)
        self.assertEqual(actual["resume_state"]["events"][0]["from_step"], 2)
        for field in ("model_state", "optimizer_state"):
            torch.testing.assert_close(actual[field], expected[field], rtol=0, atol=0)
        for field in ("cpu_rng", "sampler_rng"):
            torch.testing.assert_close(actual["resume_state"][field],
                                       expected["resume_state"][field], rtol=0, atol=0)
        actual_rows = self.rows(continued)
        self.assertEqual([int(row["step"]) for row in actual_rows], list(range(1, 7)))
        for row, baseline in zip(actual_rows, self.rows(uninterrupted), strict=True):
            for field in ("train_loss", "validation_loss", "learning_rate"):
                self.assertEqual(row[field], baseline[field])
        self.assertEqual(actual_rows[-1]["learning_rate"], "3e-05")
        sessions = [json.loads(path.read_text()) for path in (continued / "memory").glob("*.json")]
        self.assertCountEqual([session["resumed_from_step"] for session in sessions], [None, 2])
        resumed = next(session for session in sessions if session["resumed_from_step"] == 2)
        self.assertTrue(resumed["completed"])
        self.assertTrue({"model_initialization", "forward", "backward", "optimizer", "validation",
                         "checkpoint_save"} <= {sample["phase"] for sample in resumed["samples"]})
        complete_metrics = metrics.read_bytes()
        complete_checkpoint = checkpoint.read_bytes()
        self.resume(checkpoint)
        self.assertEqual(metrics.read_bytes(), complete_metrics)
        self.assertEqual(checkpoint.read_bytes(), complete_checkpoint)

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS unavailable")
    def test_mps_resume_smoke(self):
        directory = self.root / "mps"
        checkpoint = self.interrupt(directory, device="mps")
        saved = read_checkpoint(checkpoint)
        restored_rng = torch.mps.set_rng_state
        with patch("torch.mps.set_rng_state", wraps=restored_rng) as restore:
            self.resume(checkpoint)
        restore.assert_called_once()
        torch.testing.assert_close(restore.call_args.args[0], saved["resume_state"]["mps_rng"],
                                   atol=0, rtol=0)
        result = read_checkpoint(checkpoint)
        self.assertEqual(result["step"], 6)
        self.assertEqual(result["resume_state"]["run"]["device"], "mps")
        self.assertEqual(len(self.rows(directory)), 6)
        self.assertTrue(all(torch.isfinite(weight).all() for weight in result["model_state"].values()))

    def test_rejects_configuration_changes(self):
        checkpoint = self.interrupt(self.root / "run")
        for options in ({"steps": 7}, {"width": 32}, {"lr": 0.001}, {"batch_size": 4}):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, "configuration mismatch"):
                self.resume(checkpoint, **options)

    def test_rejects_incompatible_checkpoint_state(self):
        checkpoint = self.interrupt(self.root / "run")
        for key, value, message in (
            ("schedule", "unknown", "LR schedule"),
            ("run", {}, "training configuration"),
            ("cpu_rng", None, "invalid model, optimizer or RNG state"),
        ):
            with self.subTest(key=key):
                payload = read_checkpoint(checkpoint)
                previous = payload["resume_state"][key]
                payload["resume_state"][key] = value
                torch.save(payload, checkpoint)
                with self.assertRaisesRegex(ValueError, "(?i)" + message):
                    self.resume(checkpoint)
                payload["resume_state"][key] = previous
                torch.save(payload, checkpoint)
        payload = read_checkpoint(checkpoint)
        payload["resume_state"]["run"]["dataset"]["sha256"] = "changed"
        torch.save(payload, checkpoint)
        with self.assertRaisesRegex(ValueError, "dataset mismatch"):
            self.resume(checkpoint)

    def test_rejects_missing_committed_metrics(self):
        directory = self.root / "run"
        checkpoint = self.interrupt(directory)
        metrics = directory / "metrics.csv"
        metrics.write_bytes(b"".join(metrics.read_bytes().splitlines(keepends=True)[:-1]))
        before = checkpoint.read_bytes()
        with self.assertRaisesRegex(ValueError, "inconsistent at saved step 2"):
            self.resume(checkpoint)
        self.assertEqual(checkpoint.read_bytes(), before)

    def test_invalid_checkpoint(self):
        checkpoint = self.root / "checkpoint.pt"
        checkpoint.write_bytes(b"not a PyTorch checkpoint")
        with self.assertRaisesRegex(ValueError, "Invalid checkpoint"):
            self.resume(checkpoint)

    def test_legacy_checkpoint_remains_loadable_for_inference(self):
        model = GPT(ModelConfig(2, context_length=4, layers=1, heads=1, width=8))
        optimizer = torch.optim.AdamW(model.parameters())
        save_checkpoint(self.root, model, optimizer, ["a", "b"], 0)
        checkpoint = self.root / "checkpoint.pt"
        loaded, tokenizer, step = load_checkpoint(checkpoint, torch.device("cpu"))
        torch.testing.assert_close(loaded.state_dict(), model.state_dict(), rtol=0, atol=0)
        self.assertEqual(tokenizer.vocabulary, ["a", "b"])
        self.assertEqual(step, 0)
        with self.assertRaisesRegex(ValueError, "Legacy checkpoint lacks full training state"):
            self.resume(checkpoint)
