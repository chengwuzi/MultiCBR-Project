"""Run the iFashion SetLoss and post-fusion contrastive weight sweeps from Fig. 5."""

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys

import yaml

from experiment_io import atomic_write_json
from run_ifashion_experiments import (
    PROJECT_ROOT,
    identifier,
    process_alive,
    resolve_path,
    round_lock,
    stop_process,
    timestamp,
    validate_config,
    validate_result,
)


DATASET = "iFashion"
SWEEPS = ("setloss", "clambda")
DEFAULT_PLAN = PROJECT_ROOT / "tuning_plans/hyperparameter_sensitivity_weights.yaml"


def load_experiments(plan_path):
    plan = yaml.safe_load(resolve_path(plan_path).read_text(encoding="utf-8"))
    if not isinstance(plan, dict) or set(plan) != {"base_config", "dataset", *SWEEPS}:
        raise ValueError("The plan requires base_config, dataset, setloss and clambda")
    if plan["dataset"] != DATASET:
        raise ValueError(f"This sensitivity experiment requires dataset: {DATASET}")
    base = yaml.safe_load(resolve_path(plan["base_config"]).read_text(encoding="utf-8"))[DATASET]
    if type(base.get("seed")) is not int:
        raise ValueError(f"{DATASET} requires a fixed integer seed")
    experiments = []
    for sweep in SWEEPS:
        values = plan[sweep]
        if (not isinstance(values, list) or not values
                or any(type(value) not in (int, float) or not math.isfinite(value) or value < 0
                       for value in values)
                or len(set(values)) != len(values)):
            raise ValueError(f"{sweep} requires distinct, finite, nonnegative weights")
        for index, value in enumerate(values, 1):
            config = copy.deepcopy(base)
            if sweep == "setloss":
                config["latent_rebuild"].update(enabled=True, latent_diffusion_set_loss_weight=value)
            else:
                config["c_lambdas"] = [value]
            experiments.append({"id": f"{DATASET}_{sweep}_{index:02d}", "dataset": DATASET,
                                "sweep": sweep, "value": value, "config": config})
    return experiments


def campaign_inputs(experiments):
    sources = hashlib.sha256()
    for name in ("train.py", "models/model.py", "utility.py", "experiment_io.py"):
        sources.update(name.encode())
        sources.update((PROJECT_ROOT / name).read_bytes())
    source_hash = sources.hexdigest()
    content = json.dumps({"experiments": experiments, "source_hash": source_hash},
                         sort_keys=True, allow_nan=False)
    return {"version": 1, "signature": hashlib.sha256(content.encode()).hexdigest(),
            "source_hash": source_hash}


def load_state(path, inputs):
    if not path.exists():
        return {**inputs, "experiments": {}}
    state = json.loads(path.read_text(encoding="utf-8"))
    if any(state.get(key) != value for key, value in inputs.items()):
        raise ValueError("The sweep configuration or training source changed; use a different --run-id")
    return state


def recover_interrupted(state):
    for record in state["experiments"].values():
        if record["status"] == "RUNNING":
            attempt = record["attempts"][-1]
            pid = attempt.get("pid")
            if pid and process_alive(pid):
                raise RuntimeError(f"Previous worker PID {pid} is still alive")
            record["status"] = "INTERRUPTED"
            attempt.update(status="INTERRUPTED", recovered_at=timestamp())


def execute(experiment, directory, gpu, state, state_path):
    eid, dataset, config = (experiment[key] for key in ("id", "dataset", "config"))
    record = state["experiments"].setdefault(eid, {"attempts": []})
    candidate_dir = directory / eid
    candidate_dir.mkdir(exist_ok=True)
    for retry in range(1, 4):
        number = len(record["attempts"]) + 1
        prefix = f"attempt_{number:03d}"
        snapshot = candidate_dir / f"{prefix}_config.yaml"
        output = candidate_dir / f"{prefix}_stdout.txt"
        result_path = candidate_dir / f"{prefix}_result.json"
        info = f"sensitivity_{directory.name}_{eid}_{prefix}"
        snapshot.write_text(yaml.safe_dump({dataset: config}, sort_keys=False), encoding="utf-8")
        command = [sys.executable, "-u", str(PROJECT_ROOT / "train.py"), "-d", dataset, "-g", gpu,
                   "--config", str(snapshot), "--result-json", str(result_path), "-i", info]
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, PYTHONHASHSEED=str(config["seed"]),
                           PYTHONIOENCODING="utf-8")
        options = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt"
                   else {"start_new_session": True})
        attempt = {"status": "RUNNING", "number": number, "gpu": gpu, "started_at": timestamp(),
                   "config_snapshot": str(snapshot), "stdout": str(output), "result_path": str(result_path)}
        record["attempts"].append(attempt)
        record["status"] = "RUNNING"
        atomic_write_json(state_path, state)
        print(f"[{eid}] weight={experiment['value']} | attempt {retry}/3 | {output}", flush=True)
        process = None
        try:
            with output.open("w", encoding="utf-8") as stream:
                process = subprocess.Popen(command, cwd=PROJECT_ROOT, env=environment, stdout=stream,
                                           stderr=subprocess.STDOUT, **options)
                attempt["pid"] = process.pid
                atomic_write_json(state_path, state)
                attempt["return_code"] = process.wait()
            if attempt["return_code"] != 0:
                raise RuntimeError(f"Training exited with code {attempt['return_code']}")
            result = validate_result(result_path, config, info)
            actual = result["config"]
            if actual.get("dataset") != dataset or str(actual.get("gpu")) != gpu:
                raise ValueError("Result dataset or GPU does not match the attempt")
        except KeyboardInterrupt:
            if process is not None:
                stop_process(process)
            record["status"] = attempt["status"] = "INTERRUPTED"
            raise
        except (OSError, ValueError, KeyError, TypeError, IndexError, RuntimeError) as error:
            if process is not None:
                stop_process(process)
            record["status"] = attempt["status"] = "FAILED"
            attempt["error"] = str(error)
            print(f"[{eid}] FAILED: {error}", flush=True)
        else:
            record.update(status="SUCCESS", result=result)
            attempt["status"] = "SUCCESS"
            metrics = result["metrics"]
            print(f"[{eid}] val R@20={metrics['val']['recall']['20']:.8f} | "
                  f"test R@20={metrics['test']['recall']['20']:.8f}", flush=True)
            return
        finally:
            attempt["ended_at"] = timestamp()
            atomic_write_json(state_path, state)


def export_recall(path, experiments, state):
    rows = []
    for experiment in experiments:
        row = {key: experiment[key] for key in ("id", "dataset", "sweep", "value")}
        record = state["experiments"].get(experiment["id"], {})
        row["status"] = record.get("status", "PENDING")
        if row["status"] == "SUCCESS":
            result = record["result"]
            row.update(best_epoch=result["best_epoch_1based"], selection_score=result["selection_score"],
                       val_recall_at_20=result["metrics"]["val"]["recall"]["20"],
                       test_recall_at_20=result["metrics"]["test"]["recall"]["20"],
                       result_path=record["attempts"][-1]["result_path"])
        rows.append(row)
    atomic_write_json(path, rows)


def run(plan_path, run_id, sweeps, gpu=None, dry_run=False):
    directory = PROJECT_ROOT / "log/hyperparameter_sensitivity" / identifier(run_id, "run_id")
    state_path = directory / "state.json"
    experiments = load_experiments(plan_path)
    selected = [item for item in experiments if item["sweep"] in sweeps]
    # Change execution order while preserving the experiment order used in the resume signature.
    selected.sort(key=lambda item: item["sweep"] != "clambda")
    for item in selected:
        config = item["config"]
        validate_config(config, config["seed"])
    inputs = campaign_inputs(experiments)
    if dry_run:
        state = load_state(state_path, inputs)
        print(f"DRY RUN | selected={len(selected)} | GPU {gpu or state.get('gpu', '0')} | {directory}")
        for item in selected:
            config = item["config"]
            rebuild = config["latent_rebuild"]
            status = state["experiments"].get(item["id"], {}).get("status", "PENDING")
            print(f"  {item['id']} | {item['sweep']}={item['value']} | {status} | "
                  f"seed={config['seed']} epochs={config['epochs']} rebuild={rebuild['enabled']} "
                  f"k={rebuild['rebuild_k']} setloss={rebuild['latent_diffusion_set_loss_weight']} "
                  f"c_lambda={config['c_lambdas'][0]}")
        return 0

    directory.mkdir(parents=True, exist_ok=True)
    with round_lock(directory / "controller.lock"):
        state = load_state(state_path, inputs)
        recover_interrupted(state)
        gpu = gpu or state.get("gpu", "0")
        state["gpu"] = gpu
        atomic_write_json(state_path, state)
        summary = directory / "recall_at_20.json"
        for item in selected:
            record = state["experiments"].get(item["id"], {})
            if record.get("status") == "SUCCESS":
                print(f"[{item['id']}] Skip completed experiment", flush=True)
                continue
            try:
                execute(item, directory, gpu, state, state_path)
            finally:
                export_recall(summary, experiments, state)
        export_recall(summary, experiments, state)
        successful = sum(state["experiments"][item["id"]]["status"] == "SUCCESS" for item in selected)
        print(f"Completed {successful}/{len(selected)} selected experiments | {summary}", flush=True)
        return int(successful < len(selected))


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN, help="YAML with source config and weight lists")
    parser.add_argument("--run-id", default="figure5_weights", help="same ID resumes; new ID starts a new sweep")
    parser.add_argument("--sweep", choices=SWEEPS, nargs="+", default=SWEEPS, help="weight subset")
    parser.add_argument("--gpu", "-g", help="physical GPU for pending jobs (defaults to the last GPU or 0)")
    parser.add_argument("--dry-run", action="store_true", help="check inputs and list jobs without training or writing")
    args = parser.parse_args()

    def interrupted(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    try:
        return run(args.plan, args.run_id, args.sweep, args.gpu, args.dry_run)
    except KeyboardInterrupt:
        print("Interrupted. Resume the pending experiments with the same run ID.", file=sys.stderr)
        return 130
    except (OSError, ValueError, KeyError, TypeError, IndexError, RuntimeError, yaml.YAMLError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
