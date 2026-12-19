"""Run the fixed DiffWBR matrix, with one isolated process per attempt."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack, redirect_stdout
from dataclasses import asdict
from datetime import datetime, timezone
import errno
from io import StringIO
from itertools import product
import math
import os
from pathlib import Path
import re
import shutil
import signal
from statistics import median
import subprocess
import sys
from time import perf_counter, sleep, time
import traceback
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

import torch

from diffwbr import (
    DenoiseSettings, ScoreSettings, artifact_lock, choose_device, completed_run, data_version,
    execution_identity, file_hash, fingerprint, load_config, load_scores, prepare_scores,
    read_json, recommendation_config, run_recommendation, source_version, validate_score_method, write_json,
)
from experiments.batch_report import analysis_markdown, label, write_reports, write_text
from utility import Datasets, read_bundle_membership


FORMAT = 1
MAX_FAILURES = 4  # Initial attempt followed by three retries.
TERMINAL = {"complete", "failed", "blocked"}
STATUS = dict(pending="待运行", running="运行中", interrupted="已中断", retry="待重试",
              complete="成功", failed="重试用尽", blocked="前置失败")


def safe_name(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", value):
        raise ValueError(f"Invalid batch or dataset name: {value!r}")
    return value


def new_task(dataset, kind, task_id, mode=None, scope=None, ratio=None, gamma=None, dependency=None):
    return dict(id=task_id, dataset=dataset, kind=kind, mode=mode, scope=scope,
                ratio=ratio, gamma=gamma, dependency=dependency)


def expand_tasks(dataset_names, matrix):
    tasks = [new_task(name, "recommendation", f"{name}-01") for name in dataset_names]
    for name in dataset_names:
        number = 2
        for mode in matrix["diffusion_modes"]:
            cache_id = f"{name}-scores-{mode}"
            tasks.append(new_task(name, "scores", cache_id, mode=mode))
            for scope, ratio, gamma in product(matrix["scopes"], matrix["ratios"], matrix["gammas"]):
                tasks.append(new_task(name, "recommendation", f"{name}-{number:02d}",
                                      mode, scope, ratio, gamma, cache_id))
                number += 1
    return tasks


def recipe(args):
    design = load_config(args.plan)
    raw = load_config(args.config)
    matrix = {key: design[key] for key in ("diffusion_modes", "scopes", "ratios", "gammas")}
    for name, values in matrix.items():
        if not isinstance(values, list) or not values or len(set(values)) != len(values):
            raise ValueError(f"Expected a nonempty, unique list in {name}")
    if not set(matrix["scopes"]) <= {"pool", "pool_and_bi"}:
        raise ValueError("Invalid weighting scope")
    if not set(matrix["diffusion_modes"]) <= {"deletion", "gaussian", "binary"}:
        raise ValueError("Invalid diffusion mode")
    if any(not 0 < r <= 1 for r in matrix["ratios"]) or any(
        not math.isfinite(g) or not 1 <= g <= torch.finfo(torch.float32).max for g in matrix["gammas"]
    ):
        raise ValueError("Invalid ratio or gamma")

    diffusion = asdict(DenoiseSettings(**design["diffusion"]))
    scoring = asdict(ScoreSettings(**design["scoring"]))
    mode_default = diffusion.pop("mode")
    if mode_default != "deletion" or diffusion["fixed_mask_rate"] is not None or diffusion["max_batches"] is not None:
        raise ValueError("Use diffusion_modes to select modes. The main matrix uses a full denoising budget.")
    for mode in matrix["diffusion_modes"]:
        validate_score_method(mode, scoring["method"])

    datasets = {}
    for name, epochs in design["datasets"].items():
        safe_name(name)
        base = raw[name.split("_")[0]]
        data_path = args.data_path or args.config.resolve().parent / base["data_path"]
        opts = SimpleNamespace(dataset=name, data_path=data_path, seed=design["recommendation"]["seed"],
                               workers=None, quiet=True, epochs=epochs)
        config = recommendation_config(opts, raw)
        for key, planned in design["recommendation"].items():
            if config.get(key) != planned:
                raise ValueError(f"{name}: {key} in config.yaml is {config.get(key)!r}, expected {planned!r}")
        if config.get("max_train_batches") is not None:
            raise ValueError("The main matrix requires an unrestricted recommendation epoch")
        datasets[name] = {"config": config}
    if not datasets:
        raise ValueError("The plan needs at least one dataset")

    batch_id = safe_name(args.batch_id or design["batch_id"])
    tie_seed = design["tie_seed"]
    if not isinstance(tie_seed, int) or tie_seed < 0:
        raise ValueError("tie_seed must be a nonnegative integer")
    result = dict(format=FORMAT, batch_id=batch_id, purpose="exploration", matrix=matrix,
                  diffusion=diffusion, scoring=scoring, tie_seed=tie_seed, datasets=datasets,
                  tasks=expand_tasks(datasets, matrix))
    result["recipe_id"] = fingerprint(result)
    if args.command == "benchmark":
        result["batch_id"] += "-benchmark"
        result["purpose"] = "benchmark"
        result["formal_budget"] = dict(
            epochs={name: entry["config"]["epochs"] for name, entry in datasets.items()},
            recommendation_runs=1 + math.prod(len(values) for values in matrix.values()),
            diffusion_epochs=diffusion["epochs"], modes=len(matrix["diffusion_modes"]),
        )
        result["diffusion"] = dict(diffusion, epochs=1, max_batches=args.steps)
        mode = "gaussian" if "gaussian" in matrix["diffusion_modes"] else matrix["diffusion_modes"][0]
        scope = "pool_and_bi" if "pool_and_bi" in matrix["scopes"] else matrix["scopes"][0]
        result["tasks"] = []
        for name, entry in datasets.items():
            entry["config"].update(epochs=1, max_train_batches=args.steps)
            cache_id = f"{name}-scores-{mode}"
            result["tasks"].extend([
                new_task(name, "scores", cache_id, mode=mode),
                new_task(name, "recommendation", f"{name}-benchmark", mode, scope,
                         max(matrix["ratios"]), max(matrix["gammas"]), cache_id),
            ])
    return result


def check_inputs(plan, args):
    device = choose_device(args.device)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("The batch runner supports CPU and CUDA")
    torch.set_num_threads(args.threads)
    plan.update(device=str(device), threads=torch.get_num_threads(),
                execution=execution_identity(device), source=source_version())
    for name, entry in plan["datasets"].items():
        conf = entry["config"]
        # Use exactly the same split, graph and negative-sampling checks as training.
        with redirect_stdout(StringIO()):
            dataset = Datasets(conf)
        if max(conf["topk"]) > dataset.num_bundles:
            raise ValueError(f"{name}: requested evaluation cutoff exceeds the number of bundles")
        entry["data"] = data_version(conf)  # Train and tune only.
        batches = len(dataset.train_loader)
        entry["batches_per_epoch"] = batches
        limit = conf.get("max_train_batches")
        if limit is not None:
            batches = min(batches, limit)
        if not batches or not dataset.bundle_val_data.u_b_graph.nnz:
            raise ValueError(f"{name}: a nonempty training batch and validation split are required")
        entry.update(users=dataset.num_users, bundles=dataset.num_bundles, items=dataset.num_items,
                     steps=batches * conf["epochs"], validations=math.ceil(conf["epochs"] / conf["test_interval"]))
        del dataset
    return device


def print_plan(plan):
    counts = Counter((task["dataset"], task["kind"]) for task in plan["tasks"])
    print(f"{plan['batch_id']} · {sum(t['kind']=='recommendation' for t in plan['tasks'])} 组推荐 · "
          f"{sum(t['kind']=='scores' for t in plan['tasks'])} 个共享评分任务")
    for name, entry in plan["datasets"].items():
        detail = f" · 每组 {entry['steps']} 步 / {entry['validations']} 次验证" if "steps" in entry else ""
        print(f"{name} · {counts[name, 'recommendation']} 组推荐 · {counts[name, 'scores']} 个共享评分任务{detail}")


def print_preflight(plan, device, runs_root, *, check_memory=False):
    print_plan(plan)
    checkpoint_bytes = 0
    denoise = plan["diffusion"]
    for name, entry in plan["datasets"].items():
        tasks = [task for task in plan["tasks"] if task["dataset"] == name]
        recommendations = sum(t["kind"] == "recommendation" for t in tasks)
        caches = len(tasks) - recommendations
        dims = denoise["hidden"]
        columns = entry["items"]
        denoise_params = dims * (2*columns + denoise["time_dim"] + dims + 2) + (
            denoise["steps"] + 1
        ) * denoise["time_dim"] + columns
        embedding_params = (entry["users"] + entry["bundles"] + columns) * entry["config"]["embedding_size"]
        checkpoint_bytes += (4 * embedding_params * recommendations + 3 * denoise_params * caches) * 4
    root = runs_root
    while not root.exists():
        if root == root.parent:
            raise FileNotFoundError(f"No filesystem found for {runs_root}")
        root = root.parent
    free = shutil.disk_usage(root).free
    print(f"设备 {device} · 工作目录可用 {free/2**30:.1f} GiB · "
          f"checkpoint 张量估计 {checkpoint_bytes/2**30:.1f} GiB，另需权重、日志和临时空间")
    if device.type == "cuda" and check_memory:
        free_gpu, total_gpu = torch.cuda.mem_get_info(device)
        print(f"{torch.cuda.get_device_name(device)} · 当前空闲显存 {free_gpu/2**30:.1f}/{total_gpu/2**30:.1f} GiB")


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def attempt_paths(directory, task_id, number):
    job = directory / "jobs" / task_id
    return job / f"attempt-{number:03d}.log", job / f"attempt-{number:03d}.json"


def task_diffusion(plan, task):
    return dict(plan["diffusion"], mode=task["mode"]) if task["mode"] else None


def worker_result(plan, task, state, directory):
    name = task["dataset"]
    data = plan["datasets"][name]
    conf = data["config"]
    device = torch.device(plan["device"])
    torch.set_num_threads(plan["threads"])
    if source_version() != plan["source"] or execution_identity(device) != plan["execution"]:
        raise ValueError("Model source or execution environment differs from the locked plan")
    job = directory / "jobs" / task["id"]
    if task["kind"] == "scores":
        graph, _ = read_bundle_membership(conf["data_path"], name)
        if data_version(conf) != data["data"]:
            raise ValueError(f"Inputs changed since the batch was locked: {name}")
        denoise = DenoiseSettings(**task_diffusion(plan, task))
        score = prepare_scores(graph, denoise, ScoreSettings(**plan["scoring"]), directory / "cache", device)
        _, metadata = load_scores(score, graph)
        checkpoint = Path(metadata["checkpoint"])
        result = dict(score_path=str(score.resolve()), score_sha256=file_hash(score),
                      checkpoint=str(checkpoint), checkpoint_sha256=metadata["identity"]["checkpoint_sha256"],
                      scoring_seconds=metadata["seconds"], peak_cuda_bytes=metadata["peak_cuda_bytes"])
        if plan["purpose"] == "benchmark":
            epochs = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)["epochs"]
            result.update(denoising_seconds=sum(epoch["seconds"] for epoch in epochs),
                          denoising_batches=sum(epoch["updates"] for epoch in epochs))
        return result

    from train import fit, test

    source = state["jobs"][task["dependency"]]["result"] if task["dependency"] else None
    score = Path(source["score_path"]) if source else None
    if score and file_hash(score) != source["score_sha256"]:
        raise ValueError(f"Shared score cache changed since completion: {score}")
    options = dict(item_topk=None, ratio=task["ratio"], gamma=task["gamma"], seed=plan["tie_seed"])
    model = "DiffWBR" if source else "MultiCBR"
    validation_times, epoch_times, fit_times = [], [], []

    def evaluate(*args):
        start = perf_counter()
        result = test(*args)
        validation_times.append(perf_counter() - start)
        return result

    def measured_fit(*args, on_epoch, **kwargs):
        def epoch_callback(epoch, steps):
            start = perf_counter()
            on_epoch(epoch, steps)
            epoch_times.append(perf_counter() - start)

        start = perf_counter()
        fit(*args, on_epoch=epoch_callback, **kwargs)
        fit_times.append(perf_counter() - start)

    run, result = run_recommendation(
        conf, model, device, job / "artifacts", measured_fit, evaluate, score_path=score, options=options,
        scope=task["scope"] or "pool", versions=(data["data"], plan["source"]),
    )
    manifest, _ = completed_run(run, verify_weights=True)
    if result["epochs"] != conf["epochs"] or result["steps"] != data["steps"]:
        raise ValueError("Completed run disagrees with the locked training budget")
    return dict(
        run_directory=str(run), best=result["best"], seconds=result["seconds"],
        peak_cuda_bytes=result["peak_cuda_bytes"], checkpoint_sha256=result["checkpoint_sha256"],
        weight_hash=manifest["weight_hash"], validation_seconds=sum(validation_times),
        validation_count=len(validation_times), steps=result["steps"],
        optimization_seconds=max(0.0, sum(fit_times) - sum(epoch_times)),
        epoch_overhead_seconds=max(0.0, sum(epoch_times) - sum(validation_times)),
    )


def worker(directory, task_id, number):
    # The parent can be replaced while this process finishes writing its receipt.
    with artifact_lock(directory / "worker.lock"):
        plan = read_json(directory / "plan.lock.json")
        state = read_json(directory / "state.json")
        current = state["jobs"][task_id]
        if current["status"] != "running" or current["attempts"][-1]["number"] != number:
            return 0  # A stale worker dispatched just before a coordinator interruption.
        task, = (entry for entry in plan["tasks"] if entry["id"] == task_id)
        _, destination = attempt_paths(directory, task_id, number)
        start = perf_counter()
        try:
            result = worker_result(plan, task, state, directory)
            receipt = dict(status="complete", result=result)
        except KeyboardInterrupt:
            receipt = dict(status="interrupted", failure="任务被中断")
        except Exception as error:
            traceback.print_exc()
            receipt = dict(status="failed", failure=f"{type(error).__name__}: {error}",
                           systemic=getattr(error, "errno", None) in {errno.ENOSPC, getattr(errno, "EDQUOT", -1)})
        write_json(destination, dict(receipt, task_id=task_id, number=number, finished=timestamp(),
                                     finished_unix=time(), elapsed_seconds=perf_counter() - start))
        return {"complete": 0, "failed": 1, "interrupted": 130}[receipt["status"]]


def duration(seconds):
    if seconds < 60:
        return f"{math.ceil(seconds)}秒"
    minutes = math.ceil(seconds / 60)
    hours, minutes = divmod(minutes, 60)
    days, hours = divmod(hours, 24)
    if not days and not hours:
        return f"{minutes}分"
    return (f"{days}天 " if days else "") + f"{hours}小时 {minutes:02d}分"


def forecast_identity(plan):
    return fingerprint(dict(
        recipe_id=plan["recipe_id"], source=plan["source"], execution=plan["execution"], threads=plan["threads"],
        inputs={name: entry["data"] for name, entry in plan["datasets"].items()},
    ))


def load_forecast(directory, plan):
    if plan["purpose"] != "exploration":
        return {}
    path = directory.with_name(directory.name + "-benchmark") / "forecast.json"
    if not path.is_file():
        return {}
    forecast = read_json(path)
    return forecast["seconds_per_task"] if forecast["identity"] == forecast_identity(plan) else {}


def remaining_estimate(plan, jobs, forecast):
    samples = defaultdict(list)
    for task in plan["tasks"]:
        entry = jobs[task["id"]]
        if entry["status"] == "complete":
            samples[task["kind"], task["dataset"]].append(sum(
                attempt["elapsed_seconds"] for attempt in entry["attempts"]
            ))
    outstanding = [task for task in plan["tasks"] if jobs[task["id"]]["status"] not in TERMINAL]
    if not outstanding:
        return "0"
    eta = 0.0
    unmeasured = 0
    for task in outstanding:
        typical = samples[task["kind"], task["dataset"]]
        estimate = median(typical) if typical else forecast.get(task["dataset"], {}).get(task["kind"])
        if estimate is None:
            unmeasured += 1
            continue
        entry = jobs[task["id"]]
        elapsed = max(0.0, time() - entry["attempts"][-1]["started_unix"]) if entry["status"] == "running" else 0.0
        eta += max(0, estimate - elapsed)
    if unmeasured == len(outstanding):
        return "积累耗时样本中"
    if unmeasured:
        return f"已估算部分约 {duration(eta)}，另有 {unmeasured} 项待测速"
    return f"约 {duration(eta)}"


def progress(plan, jobs, *, detailed=False, forecast=None):
    rec = Counter(jobs[t["id"]]["status"] for t in plan["tasks"] if t["kind"] == "recommendation")
    caches = Counter(jobs[t["id"]]["status"] for t in plan["tasks"] if t["kind"] == "scores")
    current = next((label(t).strip() for t in plan["tasks"] if jobs[t["id"]]["status"] == "running"), "—")
    waiting = sum(rec[s] for s in ("pending", "interrupted", "retry"))
    ended = sum(rec[s] for s in TERMINAL)
    lines = [
        f"{plan['batch_id']} · 推荐已结束 {ended}/{sum(rec.values())} "
        f"| 成功 {rec['complete']} | 失败 {rec['failed']} | 前置阻塞 {rec['blocked']} "
        f"| 运行中 {rec['running']} | 待办 {waiting}（待重试 {rec['retry']}，已中断 {rec['interrupted']}）",
        f"共享扩散评分 {caches['complete']}/{sum(caches.values())} · 失败 {caches['failed']} "
        f"| 预计剩余 {remaining_estimate(plan, jobs, forecast or {})}",
        f"当前 {current}",
    ]
    recent = sorted(
        (t for t in plan["tasks"] if t["kind"] == "recommendation" and jobs[t["id"]]["status"] in TERMINAL),
        key=lambda t: jobs[t["id"]]["attempts"][-1]["finished"] if jobs[t["id"]]["attempts"] else "",
        reverse=True,
    )[:3]
    if recent:
        lines.append("最近结束 " + " · ".join(f"{t['id']} {STATUS[jobs[t['id']]['status']]}" for t in recent))
    if detailed:
        for status in STATUS:
            members = [t for t in plan["tasks"] if jobs[t["id"]]["status"] == status]
            if members:
                lines.extend(["", f"[{STATUS[status]}]"])
                for task in members:
                    error = jobs[task["id"]].get("failure")
                    lines.append(f"{label(task)}  {error}" if error else label(task))
    return "\n".join(lines)


def request_stop(process):
    if process is None or process.poll() is not None:
        return
    try:
        if os.name == "nt":
            process.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            os.killpg(process.pid, signal.SIGINT)
    except ProcessLookupError:
        pass
    except (OSError, ValueError):
        try:
            process.terminate()
        except ProcessLookupError:
            pass
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        try:
            if os.name == "nt":
                process.kill()
            else:
                os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


class Batch:
    def __init__(self, directory, plan, refresh_seconds):
        self.directory = directory
        self.plan = plan
        self.refresh_seconds = refresh_seconds
        self.forecast = load_forecast(directory, plan)
        self.state_path = directory / "state.json"
        locked = directory / "plan.lock.json"
        if locked.exists():
            if read_json(locked) != plan:
                raise ValueError(f"Plan, input data, source or device changed. Use a new batch ID: {locked}")
        else:
            if self.state_path.exists():
                raise ValueError(f"State exists without its locked plan: {directory}")
            write_json(locked, plan)
        self.state = dict(format=FORMAT, plan_id=fingerprint(plan),
                          jobs={task["id"]: dict(status="pending", attempts=[]) for task in plan["tasks"]})
        if self.state_path.exists():
            existing = read_json(self.state_path)
            if existing["plan_id"] != self.state["plan_id"] or existing["jobs"].keys() != self.state["jobs"].keys():
                raise ValueError(f"State and plan do not agree: {self.state_path}")
            self.state = existing
        elif (directory / "jobs").exists():
            raise ValueError(f"Job files exist but their state is missing: {self.state_path}")
        self.jobs = self.state["jobs"]
        self.save()

    def save(self):
        write_json(self.state_path, self.state)
        self.show(console=False)
        return write_reports(self.directory, self.plan, self.jobs)

    def show(self, *, console=True):
        text = progress(self.plan, self.jobs, detailed=True, forecast=self.forecast)
        write_text(self.directory / "progress.txt", f"{timestamp()}\n{text}\n")
        if console:
            line = f"{timestamp()}\n{progress(self.plan, self.jobs, forecast=self.forecast)}"
            print(line, flush=True)
            with (self.directory / "runner.log").open("a", encoding="utf-8") as log:
                log.write(line + "\n")

    def verify_completed(self):
        for task in self.plan["tasks"]:
            entry = self.jobs[task["id"]]
            if entry["status"] != "complete":
                continue
            result = entry["result"]
            if task["kind"] == "scores":
                for path, digest in (("score_path", "score_sha256"), ("checkpoint", "checkpoint_sha256")):
                    if file_hash(result[path]) != result[digest]:
                        raise ValueError(f"Completed cache artifact changed: {result[path]}")
            else:
                _, existing = completed_run(Path(result["run_directory"]), verify_weights=True)
                if existing["checkpoint_sha256"] != result["checkpoint_sha256"] or existing["best"] != result["best"]:
                    raise ValueError(f"Completed recommendation result changed: {task['id']}")

    def finish_attempt(self, task, fallback_status, failure, *, exit_code=None):
        entry = self.jobs[task["id"]]
        attempt = entry["attempts"][-1]
        _, receipt_path = attempt_paths(self.directory, task["id"], attempt["number"])
        if receipt_path.exists():
            receipt = read_json(receipt_path)
            if (receipt["task_id"] != task["id"] or receipt["number"] != attempt["number"]
                    or receipt["status"] not in {"complete", "failed", "interrupted"}):
                raise ValueError(f"Invalid attempt receipt: {receipt_path}")
        else:
            receipt = dict(status=fallback_status, failure=failure, finished=timestamp(),
                           elapsed_seconds=max(0.0, time() - attempt["started_unix"]))
        status = receipt["status"]
        elapsed = receipt["elapsed_seconds"]
        if "finished_unix" in receipt:
            elapsed = max(elapsed, receipt["finished_unix"] - attempt["started_unix"])
        attempt.update(status=status, finished=receipt["finished"], elapsed_seconds=elapsed,
                       failure=receipt.get("failure"), exit_code=exit_code)
        if status == "complete":
            entry.update(status="complete", result=receipt["result"], failure=None)
        elif status == "failed":
            failures = sum(a["status"] == "failed" for a in entry["attempts"])
            entry.update(status="failed" if failures >= MAX_FAILURES else "retry", failure=receipt["failure"])
        else:
            entry.update(status="interrupted", failure=receipt["failure"])
        self.save()
        self.show()
        if receipt.get("systemic"):
            raise RuntimeError("Storage is full or over quota. The batch has been paused.")
        return status

    def recover_running(self):
        for task in self.plan["tasks"]:
            if self.jobs[task["id"]]["status"] != "running":
                continue
            while True:
                with ExitStack() as lock:
                    try:
                        lock.enter_context(artifact_lock(self.directory / "worker.lock"))
                    except OSError as error:
                        if error.errno not in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                            raise
                    else:
                        self.finish_attempt(task, "interrupted", "上次调度中断，等待从 checkpoint 恢复")
                        break
                self.show()
                sleep(self.refresh_seconds)

    def run_attempt(self, task):
        entry = self.jobs[task["id"]]
        number = len(entry["attempts"]) + 1
        log, _ = attempt_paths(self.directory, task["id"], number)
        log.parent.mkdir(parents=True, exist_ok=True)
        dataset = self.plan["datasets"][task["dataset"]]
        write_json(log.parent / "config.json", dict(
            task=task, dataset=dataset, device=self.plan["device"], diffusion=task_diffusion(self.plan, task),
            scoring=self.plan["scoring"] if task["mode"] else None,
            tie_seed=self.plan["tie_seed"] if task["dependency"] else None,
        ))
        entry.update(status="running", failure=None)
        entry["attempts"].append(dict(number=number, status="running", started=timestamp(),
                                      started_unix=time(), log=str(log)))
        self.save()
        self.show()
        process = None
        flags = (dict(creationflags=subprocess.CREATE_NEW_PROCESS_GROUP) if os.name == "nt"
                 else dict(start_new_session=True))
        argv = [sys.executable, "-B", "-u", str(Path(__file__).resolve()), "_worker",
                str(self.directory), task["id"], str(number)]
        try:
            with log.open("xb") as output:
                process = subprocess.Popen(argv, cwd=ROOT, stdin=subprocess.DEVNULL,
                                           stdout=output, stderr=subprocess.STDOUT, **flags)
                while True:
                    try:
                        code = process.wait(timeout=self.refresh_seconds)
                        break
                    except subprocess.TimeoutExpired:
                        self.show()
        except KeyboardInterrupt:
            request_stop(process)
            self.finish_attempt(task, "interrupted", "调度器收到中断信号")
            raise
        except OSError as error:
            request_stop(process)
            self.finish_attempt(task, "failed", f"启动或监控子进程失败：{error}")
            if error.errno in {errno.ENOSPC, getattr(errno, "EDQUOT", -1)}:
                raise
            return
        status = self.finish_attempt(task, "failed", f"子进程退出码 {code}，查看 {log}", exit_code=code)
        if status == "interrupted":
            raise KeyboardInterrupt

    def run(self):
        self.recover_running()
        self.verify_completed()
        for task in self.plan["tasks"]:
            entry = self.jobs[task["id"]]
            if entry["status"] in TERMINAL:
                continue
            dependency = task["dependency"]
            if dependency and self.jobs[dependency]["status"] != "complete":
                entry.update(status="blocked", failure=f"共享评分任务 {dependency} 未完成")
                self.save()
                continue
            while entry["status"] not in TERMINAL:
                self.run_attempt(task)
        rows = self.save()
        if self.plan["purpose"] == "benchmark":
            write_benchmark(self.directory, self.plan, self.jobs)
        else:
            write_text(self.directory / "analysis.md", analysis_markdown(self.plan, rows))
        self.show()
        print(f"结果目录 {self.directory}", flush=True)
        return int(any(entry["status"] != "complete" for entry in self.jobs.values()))


def write_benchmark(directory, plan, jobs):
    budget = plan["formal_budget"]
    lines = ["# 服务器测速", "", "训练与评分使用独立短预算。下列估计以同一设备串行为口径。", ""]
    total = 0.0
    forecasts = {}
    for name, item in plan["datasets"].items():
        rec = jobs[f"{name}-benchmark"]
        cache, = (jobs[t["id"]] for t in plan["tasks"] if t["dataset"] == name and t["kind"] == "scores")
        if rec["status"] != "complete" or cache["status"] != "complete":
            lines.append(f"- {name} 测速未完整结束。")
            continue
        result = rec["result"]
        prep_result = cache["result"]
        if not result["validation_count"] or not result["optimization_seconds"] or not prep_result["denoising_batches"]:
            lines.append(f"- {name} 已完成测速，当前恢复记录不足以外推。")
            continue
        conf = item["config"]
        steps = item["batches_per_epoch"]
        per_step = result["optimization_seconds"] / result["steps"]
        per_val = result["validation_seconds"] / result["validation_count"]
        epochs = budget["epochs"][name]
        run_wall = sum(a["elapsed_seconds"] for a in rec["attempts"] if a["status"] == "complete")
        setup_seconds = max(0.0, run_wall - result["seconds"])
        rec_seconds = (
            setup_seconds + epochs * (steps * per_step + result["epoch_overhead_seconds"])
            + math.ceil(epochs / conf["test_interval"]) * per_val
        )
        scoring = prep_result["scoring_seconds"]
        full_steps = math.ceil(item["bundles"] / plan["diffusion"]["batch_size"]) * budget["diffusion_epochs"]
        cache_wall = sum(a["elapsed_seconds"] for a in cache["attempts"] if a["status"] == "complete")
        prep_overhead = max(0.0, cache_wall - scoring - prep_result["denoising_seconds"])
        prep_seconds = (scoring + prep_overhead
                        + prep_result["denoising_seconds"] / prep_result["denoising_batches"] * full_steps)
        forecasts[name] = dict(recommendation=rec_seconds, scores=prep_seconds)
        recommendation = budget["recommendation_runs"] * rec_seconds
        preprocessing = budget["modes"] * prep_seconds
        total += recommendation + preprocessing
        lines.append(f"- {name} 每训练步 {per_step:.3f}s，单次验证 {per_val:.2f}s，"
                     f"一次实测全量评分 {scoring:.2f}s，正式推荐约 {duration(recommendation)}。")
        lines.append(f"  扩散和评分粗估 {duration(preprocessing)}，按测速扩散方式外推其余方式。")
    if all(entry["status"] == "complete" for entry in jobs.values()) and total:
        lines.extend(["", f"可外推部分的单卡总耗时约 {duration(total)}。实际批次进度以已完成任务的耗时为准。"])
    write_text(directory / "benchmark.md", "\n".join(lines) + "\n")
    write_json(directory / "forecast.json", dict(identity=forecast_identity(plan), seconds_per_task=forecasts))


def positive(value):
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return parsed


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("plan", "check", "benchmark", "run", "status"):
        sub = commands.add_parser(command)
        sub.add_argument("--plan", type=Path, default=ROOT / "experiments" / "batch01.yaml")
        sub.add_argument("--batch-id")
        sub.add_argument("--runs-dir", type=Path, default=ROOT / "experiments" / "runs")
        if command == "status":
            sub.add_argument("--benchmark", action="store_true", help="read the benchmark journal")
            continue
        sub.add_argument("--config", type=Path, default=ROOT / "config.yaml")
        sub.add_argument("--data-path", type=Path)
        if command != "plan":
            sub.add_argument("--device", default="cuda:0")
            sub.add_argument("--threads", type=positive, default=4)
        if command in {"benchmark", "run"}:
            sub.add_argument("--refresh-seconds", type=positive, default=30)
        if command == "benchmark":
            sub.add_argument("--steps", type=positive, default=5)
    hidden = commands.add_parser("_worker")
    hidden.add_argument("directory", type=Path)
    hidden.add_argument("task_id")
    hidden.add_argument("number", type=positive)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.command == "_worker":
        return worker(args.directory, args.task_id, args.number)
    if args.command == "status":
        name = safe_name(args.batch_id or load_config(args.plan)["batch_id"])
        directory = args.runs_dir.resolve() / (name + "-benchmark" if args.benchmark else name)
        plan = read_json(directory / "plan.lock.json")
        state = read_json(directory / "state.json")
        if state["plan_id"] != fingerprint(plan):
            raise ValueError("State and plan do not agree")
        print(progress(plan, state["jobs"], detailed=True, forecast=load_forecast(directory, plan)))
        return 0
    plan = recipe(args)
    if args.command == "plan":
        print_plan(plan)
        for task in plan["tasks"]:
            print(label(task))
        return 0
    device = check_inputs(plan, args)
    print_preflight(plan, device, args.runs_dir.resolve(), check_memory=args.command == "check")
    if args.command == "check":
        return 0
    directory = args.runs_dir.resolve() / plan["batch_id"]
    with artifact_lock(directory / "batch.lock"):
        return Batch(directory, plan, args.refresh_seconds).run()


def interrupt(signum, frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    sys.stderr.reconfigure(encoding="utf-8", errors="backslashreplace")
    signal.signal(signal.SIGTERM, interrupt)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, interrupt)
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("运行已中断，再次执行同一条命令即可续跑。", file=sys.stderr, flush=True)
        raise SystemExit(130)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr, flush=True)
        raise SystemExit(1)
