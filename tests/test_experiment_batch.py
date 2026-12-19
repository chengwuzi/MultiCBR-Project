import csv
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
from time import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from diffwbr import read_json, write_json
from experiments.run_experiments import Batch, ROOT, attempt_paths, expand_tasks, recipe, remaining_estimate


def small_plan():
    matrix = dict(diffusion_modes=["deletion"], scopes=["pool"], ratios=[.1, .3], gammas=[5])
    datasets = {name: {"config": {"seed": 0}} for name in ("Youshu", "NetEase")}
    return dict(
        batch_id="synthetic", purpose="exploration", matrix=matrix, datasets=datasets,
        tasks=expand_tasks(datasets, matrix), device="cpu", diffusion={"seed": 11},
        scoring={"seed": 17}, tie_seed=19,
    )


def receipt(directory, task_id, number, status, **payload):
    _, path = attempt_paths(directory, task_id, number)
    write_json(path, dict(task_id=task_id, number=number, status=status,
                          finished="2026-12-19T10:00:00+00:00", elapsed_seconds=1.0, **payload))


def fake_result(directory, task_id):
    change = .1 if not task_id.endswith("-01") else 0
    return dict(
        run_directory=str(directory / task_id), seconds=1.0, peak_cuda_bytes=None,
        best={"epoch": 1, "recall@20": .2 + change, "ndcg@20": .1 + change,
              "recall@40": .3 + change, "ndcg@40": .2 + change},
    )


class BatchTests(unittest.TestCase):
    def test_first_batch_matches_the_locked_matrix(self):
        plan = recipe(SimpleNamespace(
            plan=ROOT / "experiments" / "batch01.yaml", config=ROOT / "config.yaml",
            data_path=None, batch_id=None, command="plan",
        ))
        tasks = plan["tasks"]
        self.assertEqual(len({t["id"] for t in tasks}), 80)
        self.assertEqual(len(tasks), 80)
        for dataset in ("Youshu", "NetEase"):
            subset = [t for t in tasks if t["dataset"] == dataset and t["kind"] == "recommendation"]
            self.assertEqual(len(subset), 37)
            self.assertEqual({t["id"] for t in subset if not t["mode"]}, {f"{dataset}-01"})
            self.assertEqual({(t["ratio"], t["gamma"]) for t in subset if t["mode"]},
                             {(.1, 2), (.1, 5), (.1, 10), (.3, 2), (.3, 5), (.3, 10)})
            for mode in ("deletion", "gaussian", "binary"):
                group = [t for t in subset if t["mode"] == mode]
                self.assertEqual(len(group), 12)
                self.assertEqual({t["dependency"] for t in group}, {f"{dataset}-scores-{mode}"})
                self.assertEqual({t["scope"] for t in group}, {"pool", "pool_and_bi"})
        self.assertEqual(plan["datasets"]["Youshu"]["config"]["epochs"], 100)
        self.assertEqual(plan["datasets"]["NetEase"]["config"]["epochs"], 50)
        self.assertEqual(plan["diffusion"]["seed"], 11)
        self.assertEqual(plan["scoring"]["seed"], 17)
        self.assertEqual(plan["tie_seed"], 19)
        for dataset in plan["datasets"].values():
            self.assertEqual(dataset["config"]["seed"], 0)
            self.assertFalse(dataset["config"]["load_test"])
            self.assertTrue(dataset["config"]["validate_splits"])

    def test_exported_config_uses_task_mode_and_eta_shows_partial_coverage(self):
        with tempfile.TemporaryDirectory() as raw, redirect_stdout(StringIO()):
            directory = Path(raw)
            plan = small_plan()
            plan["matrix"]["diffusion_modes"] = ["gaussian", "binary"]
            plan["tasks"] = expand_tasks(plan["datasets"], plan["matrix"])
            batch = Batch(directory, plan, 1)

            def fake_child(argv, **kwargs):
                task_id, number = argv[-2], int(argv[-1])
                receipt(directory, task_id, number, "complete", result=fake_result(directory, task_id))
                return SimpleNamespace(wait=lambda timeout: 0)

            with patch("experiments.run_experiments.subprocess.Popen", side_effect=fake_child):
                for task in plan["tasks"]:
                    batch.run_attempt(task)
                    config = read_json(directory / "jobs" / task["id"] / "config.json")
                    if task["mode"]:
                        self.assertEqual(config["diffusion"], dict(seed=11, mode=task["mode"]))
                    else:
                        self.assertIsNone(config["diffusion"])
                        self.assertIsNone(config["scoring"])
                    if task["id"] == "NetEase-01":
                        estimate = remaining_estimate(plan, batch.jobs, {})
                        self.assertIn("8秒", estimate)
                        self.assertIn("4 项待测速", estimate)

    def test_four_failed_attempts_block_only_dependent_jobs(self):
        with tempfile.TemporaryDirectory() as raw, redirect_stdout(StringIO()):
            directory = Path(raw)
            plan = small_plan()
            batch = Batch(directory, plan, 1)
            invocations = []

            def fake_child(argv, **kwargs):
                task_id, number = argv[-2], int(argv[-1])
                invocations.append((task_id, number))
                kwargs["stdout"].write(b"per-attempt log\n")
                if task_id == "Youshu-scores-deletion":
                    receipt(directory, task_id, number, "failed", failure="injected failure")
                    code = 1
                else:
                    receipt(directory, task_id, number, "complete", result=fake_result(directory, task_id))
                    code = 0
                return SimpleNamespace(wait=lambda timeout: code)

            with patch("experiments.run_experiments.subprocess.Popen", side_effect=fake_child):
                self.assertEqual(batch.run(), 1)
            self.assertEqual([n for name, n in invocations if name == "Youshu-scores-deletion"], [1, 2, 3, 4])
            self.assertEqual(batch.jobs["Youshu-02"]["status"], "blocked")
            self.assertEqual(batch.jobs["Youshu-03"]["status"], "blocked")
            self.assertEqual(batch.jobs["NetEase-03"]["status"], "complete")
            self.assertTrue((directory / "jobs" / "Youshu-scores-deletion" / "attempt-004.log").is_file())
            with (directory / "summary.csv").open(encoding="utf-8", newline="") as stream:
                rows = {row["experiment_id"]: row for row in csv.DictReader(stream)}
            self.assertEqual(len(rows), 6)
            self.assertEqual(rows["Youshu-02"]["recall_20_improvement"], "")
            self.assertAlmostEqual(float(rows["NetEase-03"]["recall_20_improvement"]), 50)
            self.assertIn("前置失败", (directory / "progress.txt").read_text(encoding="utf-8"))
            with patch.object(Batch, "verify_completed"), patch(
                "experiments.run_experiments.subprocess.Popen", side_effect=AssertionError("reran a terminal task"),
            ):
                self.assertEqual(Batch(directory, plan, 1).run(), 1)

    def test_interrupted_attempt_recovers_without_resetting_failure_count(self):
        with tempfile.TemporaryDirectory() as raw, redirect_stdout(StringIO()):
            directory = Path(raw)
            plan = small_plan()
            batch = Batch(directory, plan, 1)
            name = "Youshu-01"
            jobs = batch.jobs
            jobs[name].update(status="running", attempts=[
                {"number": i, "status": "failed", "elapsed_seconds": 1.0} for i in range(1, 4)
            ] + [{"number": 4, "status": "running", "started_unix": time()}])
            batch.save()
            resumed = Batch(directory, plan, 1)
            resumed.recover_running()
            self.assertEqual(resumed.jobs[name]["status"], "interrupted")
            self.assertEqual(resumed.jobs[name]["attempts"][-1]["status"], "interrupted")
            attempt = dict(number=5, status="running", started_unix=time())
            resumed.jobs[name]["attempts"].append(attempt)
            resumed.jobs[name]["status"] = "running"
            receipt(directory, name, 5, "failed", failure="fourth confirmed failure")
            resumed.finish_attempt(plan["tasks"][0], "failed", "missing receipt")
            stored = read_json(directory / "state.json")["jobs"][name]
            self.assertEqual(stored["status"], "failed")
            self.assertEqual([a["status"] for a in stored["attempts"]].count("failed"), 4)

    def test_receipt_written_before_coordinator_exit_is_recovered(self):
        with tempfile.TemporaryDirectory() as raw, redirect_stdout(StringIO()):
            directory = Path(raw)
            plan = small_plan()
            batch = Batch(directory, plan, 1)
            task_id = "Youshu-01"
            batch.jobs[task_id].update(status="running", attempts=[
                dict(number=1, status="running", started_unix=time()),
            ])
            batch.save()
            receipt(directory, task_id, 1, "complete", result=fake_result(directory, task_id))
            resumed = Batch(directory, plan, 1)
            resumed.recover_running()
            self.assertEqual(resumed.jobs[task_id]["status"], "complete")
            self.assertEqual(len(resumed.jobs[task_id]["attempts"]), 1)
            self.assertIn("Youshu-01", (directory / "summary.txt").read_text(encoding="utf-8"))
            with self.assertRaisesRegex(ValueError, "plan.lock"):
                Batch(directory, dict(plan, tie_seed=42), 1)


if __name__ == "__main__":
    unittest.main()
