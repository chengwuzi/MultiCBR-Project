"""Train ReCoBR with one static U-B graph reconstructed from history means."""

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
from random import SystemRandom
import sys

import yaml

from experiment_io import atomic_write_json
from run_ifashion_experiments import (
    GRID_KEYS,
    PROJECT_ROOT,
    identifier,
    resolve_path,
    round_lock,
    validate_result,
)


DATASETS = ("Youshu", "NetEase", "iFashion")
REPEATS = 2
RUN_ERRORS = (OSError, ValueError, KeyError, TypeError, IndexError, RuntimeError, yaml.YAMLError)


def prepare_configs(config_path, datasets, gpu, run_id):
    base = yaml.safe_load(resolve_path(config_path).read_text(encoding="utf-8"))
    digest = hashlib.sha256()
    for name in ("run_wo_diffusion.py", "train.py", "models/model.py", "utility.py", "experiment_io.py"):
        digest.update(name.encode())
        digest.update((PROJECT_ROOT / name).read_bytes())

    configs = []
    for name in datasets:
        config = copy.deepcopy(base[name])
        rebuild = config["latent_rebuild"]
        for key in GRID_KEYS:
            if not isinstance(config[key], list) or len(config[key]) != 1:
                raise ValueError(f"{name}.{key} must contain one fixed value")
        for key in ("rebuild_k", "latent_diffusion_infer_batch_size"):
            if type(rebuild[key]) is not int or rebuild[key] <= 0:
                raise ValueError(f"{name}.{key} must be a positive integer")
        if not 0 < config["test_interval"] <= config["epochs"] or not {20, 40}.issubset(config["topk"]):
            raise ValueError(f"{name} must evaluate at least once and include @20 and @40")

        data_dir = resolve_path(config["data_path"]) / name
        size_file = data_dir / f"{name}_data_size.txt"
        data_files = ("bundle_item.txt", "user_item.txt", "user_bundle_train.txt", "user_bundle_tune.txt",
                      "user_bundle_test.txt")
        bundle_embeddings = resolve_path(rebuild["latent_diffusion_bundle_embedding_path"])
        for path in (size_file, *(data_dir / file for file in data_files), bundle_embeddings):
            if not path.is_file():
                raise ValueError(f"Missing input file: {path}")
        if max(config["topk"]) > int(size_file.read_text(encoding="utf-8").split()[1]):
            raise ValueError(f"{name} topk exceeds the number of bundles")

        # Datasets supplies the original BPR pairs and masks. The worker replaces only its propagation graph.
        rebuild["enabled"] = False
        config.update(dataset=name, model="AnchorViewBundleNet", gpu=gpu, info=f"wo_diffusion_{run_id}",
                      ub_rebuild_strategy="history_mean", training_source_hash=digest.hexdigest())
        configs.append(config)
    return configs


def rebuild_with_history_mean(dataset, bundle_embeddings, rebuild_k, batch_size, device):
    import numpy as np
    import scipy.sparse as sp
    import torch
    import torch.nn.functional as F

    from train import build_observed_bundle_batch

    shape = (dataset.num_users, dataset.num_bundles)
    users = dataset.train_active_user_indices
    if len(users) == 0:
        return sp.csr_matrix(shape, dtype=np.float32)

    bundle_embeddings = bundle_embeddings.to(device)
    rows, columns = [], []
    with torch.no_grad():
        for start in range(0, len(users), batch_size):
            batch = build_observed_bundle_batch(dataset, users[start:start + batch_size], device)
            observed = batch["observed_indices"]
            mask = batch["observed_mask"]
            safe_indices = observed.clamp(min=0)
            vectors = bundle_embeddings[safe_indices]
            mean = (vectors * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp(min=1.0)
            scores = (F.normalize(mean, dim=-1).unsqueeze(1) * F.normalize(vectors, dim=-1)).sum(dim=-1)
            valid = observed.ge(0)
            scores = scores.masked_fill(~valid, float("-inf"))
            count = min(rebuild_k, observed.shape[1])
            positions = torch.topk(scores, k=count, dim=1).indices
            selected = safe_indices.gather(1, positions)
            keep = valid.gather(1, positions)
            rows.append(batch["user_indices"].unsqueeze(1).expand_as(selected)[keep].cpu().numpy())
            columns.append(selected[keep].cpu().numpy())

    row_indices = np.concatenate(rows)
    col_indices = np.concatenate(columns)
    return sp.csr_matrix((np.ones(len(row_indices), dtype=np.float32), (row_indices, col_indices)), shape=shape)


def train_dataset(config, result_path):
    import torch

    from train import Datasets, load_external_embedding_tensor, run_cbr_training, set_seed

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[{config['dataset']}] Training device: {device}", flush=True)
    dataset = Datasets(config)
    set_seed(config.get("seed"))
    rebuild = config["latent_rebuild"]
    embeddings = load_external_embedding_tensor(
        rebuild["latent_diffusion_bundle_embedding_path"], dataset.num_bundles, "bundle",
        required_ids=dataset.train_bundle_indices, fill_missing_with_zeros=True,
    )
    rebuilt = rebuild_with_history_mean(dataset, embeddings, rebuild["rebuild_k"],
                                        rebuild["latent_diffusion_infer_batch_size"], device)
    print(f"[{config['dataset']}] Static U-B graph: {dataset.graphs[0].nnz} -> {rebuilt.nnz} edges", flush=True)
    dataset.graphs = [rebuilt, *dataset.graphs[1:]]

    actual = dict(config, device=device, num_users=dataset.num_users,
                  num_bundles=dataset.num_bundles, num_items=dataset.num_items)
    run_cbr_training(actual, dataset, device, result_path=result_path)


def load_state(path):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    seeds = iter(SystemRandom().sample(range(1, 2**31), len(DATASETS) * REPEATS))
    return {"configs": {}, "runs": [
        {"dataset": name, "repeat": repeat, "seed": next(seeds), "status": "PENDING"}
        for name in DATASETS for repeat in range(1, REPEATS + 1)
    ]}


def save_progress(directory, state):
    atomic_write_json(directory / "state.json", state)
    rows = state["runs"]
    fields = ("recall_at_20", "ndcg_at_20", "recall_at_40", "ndcg_at_40")
    metric_header = "Recall@20\tNDCG@20\tRecall@40\tNDCG@40"
    completed = sum(row["status"] == "SUCCESS" for row in rows)
    lines = ["ReCoBR w/o Diffusion — 测试结果汇总", f"成功 {completed}/{len(rows)} 组", "",
             f"数据集\t运行\t随机种子\t状态\t{metric_header}"]
    for row in rows:
        values = [f"{row[key]:.4f}" if row["status"] == "SUCCESS" else "—" for key in fields]
        lines.append("\t".join([row["dataset"], str(row["repeat"]), str(row["seed"]), row["status"], *values]))

    lines.extend(["", "各数据集两次运行的均值", f"数据集\t{metric_header}"])
    for name in DATASETS:
        successful = [row for row in rows if row["dataset"] == name and row["status"] == "SUCCESS"]
        values = ["—"] * len(fields)
        if len(successful) == REPEATS:
            values = [f"{sum(row[key] for row in successful) / REPEATS:.4f}" for key in fields]
        lines.append("\t".join([name, *values]))

    errors = [f"{row['dataset']} 第 {row['repeat']} 次 {row['error']}" for row in rows if row.get("error")]
    if errors:
        lines.extend(["", "失败记录", *errors])
    atomic_write_json(directory / "summary.json", rows)
    temporary = directory / "summary.txt.tmp"
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temporary.replace(directory / "summary.txt")


def run_trial(config, trial, directory):
    name = trial["dataset"]
    repeat = trial["repeat"]
    config = dict(config, seed=trial["seed"], info=f"{config['info']}_run{repeat}")
    path = directory / f"{name}_run{repeat}_result.json"
    if path.exists():
        print(f"[{name} run {repeat}] Use completed result", flush=True)
    else:
        print(f"[{name} run {repeat}/{REPEATS}] seed={trial['seed']}", flush=True)
        train_dataset(config, path)

    metrics = validate_result(path, config, config["info"])["metrics"]["test"]
    trial.update(status="SUCCESS", result_path=str(path),
                 recall_at_20=metrics["recall"]["20"], ndcg_at_20=metrics["ndcg"]["20"],
                 recall_at_40=metrics["recall"]["40"], ndcg_at_40=metrics["ndcg"]["40"])


def run(config_path, datasets, gpu, run_id, dry_run=False):
    directory = PROJECT_ROOT / "log/wo_diffusion" / identifier(run_id, "run_id")
    configs = {config["dataset"]: config for config in prepare_configs(config_path, datasets, gpu, run_id)}
    if dry_run:
        print(f"DRY RUN | w/o Diffusion | {len(configs) * REPEATS} runs | GPU {gpu} | {directory}")
        for config in configs.values():
            print(f"  {config['dataset']} | history mean cosine Top-{config['latent_rebuild']['rebuild_k']} "
                  f"| {REPEATS} random seeds | epochs={config['epochs']} | eval every {config['test_interval']} epochs")
        return 0

    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    directory.mkdir(parents=True, exist_ok=True)
    with round_lock(directory / "controller.lock"):
        state = load_state(directory / "state.json")
        previous = state["configs"]
        source_hash = next(iter(configs.values()))["training_source_hash"]
        if any(config["training_source_hash"] != source_hash for config in previous.values()):
            raise ValueError("The training source changed; use a new --run-id")
        for name, config in configs.items():
            if name in previous and previous[name] != config:
                raise ValueError(f"The {name} configuration changed; use a new --run-id")
        previous.update(configs)
        for trial in state["runs"]:
            if trial["status"] == "RUNNING":
                trial["status"] = "INTERRUPTED"
        save_progress(directory, state)

        failed = False
        for trial in state["runs"]:
            name = trial["dataset"]
            if name not in configs or trial["status"] == "SUCCESS":
                continue
            trial["status"] = "RUNNING"
            trial.pop("error", None)
            save_progress(directory, state)
            try:
                run_trial(configs[name], trial, directory)
            except KeyboardInterrupt:
                trial["status"] = "INTERRUPTED"
                raise
            except RUN_ERRORS as error:
                failed = True
                trial.update(status="FAILED", error=str(error))
                print(f"[{name} run {trial['repeat']}] FAILED: {error}", file=sys.stderr, flush=True)
            finally:
                save_progress(directory, state)
    print(f"Test metrics: {directory / 'summary.txt'}", flush=True)
    return int(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"), help="base ReCoBR configuration")
    parser.add_argument("--dataset", choices=DATASETS, nargs="+", default=DATASETS, help="datasets to train twice")
    parser.add_argument("--gpu", "-g", default="0", help="physical GPU index")
    parser.add_argument("--run-id", default="table3_random2", help="output directory name under log/wo_diffusion")
    parser.add_argument("--dry-run", action="store_true", help="check the data and settings without training or writing")
    args = parser.parse_args()
    os.chdir(PROJECT_ROOT)
    try:
        return run(args.config, args.dataset, args.gpu, args.run_id, args.dry_run)
    except KeyboardInterrupt:
        print("Interrupted. Completed datasets can be resumed with the same arguments.", file=sys.stderr)
        return 130
    except RUN_ERRORS as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
