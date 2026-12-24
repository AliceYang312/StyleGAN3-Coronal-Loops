"""CPU checks for wiring and failure handling; not a CUDA training test."""

import contextlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import local_pipeline
from local_utils import find_checkpoint, validate_split

ROOT = Path(__file__).resolve().parents[1]


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="checkpoint paths with spaces ")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.run = self.root / "00000-test"
        self.run.mkdir()
        (self.run / "training_options.json").write_text("{}")

    def checkpoint(self, name):
        # Opaque placeholder for discovery only; never deserialized as a model.
        file = self.run / name
        file.write_bytes(b"discovery fixture")
        return file

    def test_numeric_order_ignores_mtime_and_malformed_names(self):
        final = self.checkpoint("network-snapshot-100.pkl")
        self.checkpoint("network-snapshot-9.pkl")
        self.checkpoint("network-snapshot-final.pkl")
        self.assertEqual(find_checkpoint(self.root, 100), final)

    def test_incomplete_run_is_rejected(self):
        self.checkpoint("network-snapshot-000000.pkl")
        with self.assertRaisesRegex(RuntimeError, "did not reach"):
            find_checkpoint(self.root, 1)

    def test_empty_snapshot_is_rejected(self):
        (self.run / "network-snapshot-000100.pkl").touch()
        with self.assertRaisesRegex(RuntimeError, "No nonempty"):
            find_checkpoint(self.root, 100)

    def test_multiple_runs_are_rejected(self):
        other = self.root / "00001-other"
        other.mkdir()
        (other / "training_options.json").write_text("{}")
        with self.assertRaisesRegex(RuntimeError, "exactly one"):
            find_checkpoint(self.root, 100)


class DatasetTests(unittest.TestCase):
    def test_actual_included_splits(self):
        train = validate_split(ROOT / "data_train_test_gray/train")
        test = validate_split(ROOT / "data_train_test_gray/test", train["resolution"])
        self.assertEqual((train["count"], test["count"], train["resolution"]), (136, 16, 512))

    def test_orphan_pair_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            split = Path(tmp)
            (split / "images").mkdir()
            (split / "masks").mkdir()
            # No synthetic image: copy one actual image into an incomplete split.
            source = next((ROOT / "data_train_test_gray/train/images").glob("*.png"))
            (split / "images" / source.name).write_bytes(source.read_bytes())
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                validate_split(split)

    def test_resolution_mismatch_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Expected 256x256"):
            validate_split(ROOT / "data_train_test_gray/test", 256)


class PipelineTests(unittest.TestCase):
    def exercise(self, fail_training=False, omit_checkpoint=False, fail_test=False, smoke=False):
        with tempfile.TemporaryDirectory(prefix="pipeline output with spaces ") as tmp:
            outdir = Path(tmp)
            stale = outdir / "old-run/training/00000-old"
            stale.mkdir(parents=True)
            (stale / "training_options.json").write_text("{}")
            (stale / "network-snapshot-999999.pkl").write_bytes(b"old fixture")
            commands = []

            def run(command):
                commands.append(command)
                if command[1].endswith("train.py"):
                    if fail_training:
                        raise subprocess.CalledProcessError(7, command)
                    dest = Path(next(v.split("=", 1)[1] for v in command if v.startswith("--outdir=")))
                    child = dest / "00000-current"
                    child.mkdir(parents=True)
                    (child / "training_options.json").write_text("{}")
                    if not omit_checkpoint:
                        (child / f"network-snapshot-{1 if smoke else 100:06d}.pkl").write_bytes(b"current fixture")
                elif fail_test:
                    raise subprocess.CalledProcessError(8, command)

            report = {"packages": {"torch": "test-fixture"}}
            with patch.object(local_pipeline, "environment_report", return_value=report), \
                 patch.object(local_pipeline, "require_cuda"), \
                 patch.object(local_pipeline, "run_command", side_effect=run), \
                 contextlib.redirect_stdout(io.StringIO()):
                argv = ["--outdir", str(outdir)] + (["--smoke-test"] if smoke else [])
                if fail_training or omit_checkpoint or fail_test:
                    with self.assertRaises((subprocess.CalledProcessError, RuntimeError)):
                        local_pipeline.main(argv)
                else:
                    local_pipeline.main(argv)
            manifests = list(outdir.glob("*/pipeline.json"))
            self.assertEqual(len(manifests), 1)
            manifest = json.loads(manifests[0].read_text())
            self.assertEqual(manifest["status"], "failed" if fail_training or omit_checkpoint or fail_test else "completed")
            return commands, manifest

    def test_single_run_tests_only_its_own_checkpoint(self):
        commands, manifest = self.exercise()
        self.assertEqual(len(commands), 2)
        self.assertTrue(any(v.endswith("00000-current/network-snapshot-000100.pkl") for v in commands[1]))
        self.assertNotIn("old-run", manifest["checkpoint"])

    def test_training_failure_does_not_start_testing(self):
        commands, _ = self.exercise(fail_training=True)
        self.assertEqual(len(commands), 1)

    def test_missing_checkpoint_does_not_start_testing(self):
        commands, _ = self.exercise(omit_checkpoint=True)
        self.assertEqual(len(commands), 1)

    def test_inference_failure_is_reported(self):
        commands, _ = self.exercise(fail_test=True)
        self.assertEqual(len(commands), 2)

    def test_smoke_is_one_kimg_and_four_test_samples(self):
        commands, _ = self.exercise(smoke=True)
        self.assertIn("--kimg=1", commands[0])
        self.assertIn("--test-data=" + str(ROOT / "data_train_test_gray/test"), commands[0])
        self.assertIn("--max-samples=4", commands[1])


if __name__ == "__main__":
    unittest.main()
