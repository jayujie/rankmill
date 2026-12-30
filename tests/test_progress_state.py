"""Progress snapshots report the writer's last state, not process liveness."""

import json
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from rankmill.night import overnight

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "examples/tiny-offline"


def progress(out):
    process = subprocess.run(
        [sys.executable, "-m", "rankmill", "progress", "--out", str(out)],
        cwd=ROOT, capture_output=True, text=True, check=True, timeout=10,
    )
    return json.loads(process.stdout)


class ProgressStateTests(unittest.TestCase):
    def test_finished_snapshot_and_reader_during_final_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)

            def during_evaluation(*args, **kwargs):
                snapshot = progress(out)
                self.assertEqual(snapshot["state"], "running")
                self.assertIsNone(snapshot["live"])
                self.assertEqual(snapshot["completed_trials"], 2)

            with patch("rankmill.night.compare_run", side_effect=during_evaluation):
                overnight(DATA, out, 1, 2, 42)
            saved = json.loads((out / "progress.json").read_text())
            self.assertEqual(saved["state"], "finished")
            self.assertEqual(saved["completed_trials"], 2)
            self.assertTrue(datetime.fromisoformat(saved["updated_at"]).tzinfo)
            observed = progress(out)
            self.assertIs(observed["live"], False)
            self.assertGreaterEqual(observed["age_seconds"], 0)

    def test_failed_final_evaluation_updates_snapshot_and_preserves_trials(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            with patch("rankmill.night.compare_run", side_effect=ValueError("fixture failure")):
                with self.assertRaisesRegex(ValueError, "fixture failure"):
                    overnight(DATA, out, 1, 2, 42)
            saved = json.loads((out / "progress.json").read_text())
            self.assertEqual(saved["state"], "failed")
            self.assertEqual(saved["completed_trials"], 2)
            self.assertIs(progress(out)["live"], False)
            # Same-engine retry resumes the durable progress and reports finish.
            with patch("rankmill.night.compare_run"):
                overnight(DATA, out, 1, 3, 42)
            self.assertEqual(progress(out)["state"], "finished")
            self.assertEqual(progress(out)["completed_trials"], 3)

    def test_failed_before_first_trial_records_zero_completed(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            def fail_indexing(*args, **kwargs):
                self.assertEqual(progress(out)["completed_trials"], 0)
                self.assertIsNone(progress(out)["best_trial"])
                raise ValueError("fixture indexing failure")
            with patch("rankmill.night.evolve", side_effect=fail_indexing):
                with self.assertRaisesRegex(ValueError, "fixture indexing failure"):
                    overnight(DATA, out, 1, 2, 42)
            saved = json.loads((out / "progress.json").read_text())
            self.assertEqual(saved["state"], "failed")
            self.assertEqual(saved["completed_trials"], 0)

    def test_busy_second_writer_cannot_replace_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            def during_evaluation(*args, **kwargs):
                snapshot = out / "progress.json"
                before = snapshot.read_bytes()
                with self.assertRaisesRegex(ValueError, "cannot access checkpoint"):
                    overnight(DATA, out, 1, 3, 42)
                self.assertEqual(snapshot.read_bytes(), before)
            with patch("rankmill.night.compare_run", side_effect=during_evaluation):
                overnight(DATA, out, 1, 2, 42)
            self.assertEqual(progress(out)["state"], "finished")

    def test_stale_running_snapshot_and_legacy_snapshot_are_not_liveness_proofs(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            snapshot = out / "progress.json"
            snapshot.write_text(json.dumps({
                "completed_trials": 2,
                "state": "running",
                "updated_at": (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat(),
            }))
            observed = progress(out)
            self.assertEqual(observed["state"], "running")
            self.assertIsNone(observed["live"])
            self.assertGreaterEqual(observed["age_seconds"], 7200)
            snapshot.write_text(json.dumps({"completed_trials": 2}))
            observed = progress(out)
            self.assertEqual(observed["state"], "unknown")
            self.assertIsNone(observed["live"])
            self.assertIsNone(observed["age_seconds"])
