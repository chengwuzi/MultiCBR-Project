"""Shared MultiCBR and DiffWBR validation runs, resume, and locked final evaluation."""

from __future__ import annotations

import argparse
import csv
import io
import math
import os
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import scipy.sparse as sp
import torch
from torch.utils.tensorboard import SummaryWriter
import yaml

from diffwbr.pipeline import load_scores
from diffwbr.storage import VERSION, artifact_lock, atomic_open, file_hash, fingerprint, read_json, save_tensor
from diffwbr.storage import sparse_hash, write_json
from diffwbr.weights import build_weights, control_scores
from models.MultiCBR import MultiCBR
from utility import Datasets


def choose_device(name):
    if name == "auto":
        name = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda" and (
        not torch.cuda.is_available() or (device.index is not None and device.index >= torch.cuda.device_count())
    ):
        raise ValueError(f"CUDA device {name} is unavailable in this PyTorch environment")
    return device


def add_recommendation_args(parser, *, single=True):
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--data-path")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--threads", type=int, help="CPU threads for PyTorch")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size-train", type=int)
    parser.add_argument("--batch-size-test", type=int)
    parser.add_argument("--test-interval", type=int, help="validation frequency in epochs")
    parser.add_argument("--max-train-batches", type=int, help="engineering runs only")
    parser.add_argument("--drop-last", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--output", default="runs_diffwbr")
    if single:
        parser.add_argument("--scores", type=Path)
        parser.add_argument("--control", choices=("random", "popularity"))
    k = parser.add_mutually_exclusive_group()
    k.add_argument("--item-topk", type=int)
    k.add_argument("--item-ratio", type=float)
    parser.add_argument("--gamma", type=float)
    parser.add_argument("--scope", choices=("pool", "pool_and_bi"))
    parser.add_argument("--tie-seed", type=int)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)


def load_config(path):
    with open(path, encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def recommendation_config(args, config):
    defaults = config.get("diffwbr", {}).get("recommendation", {})
    base = dict(config[args.dataset.split("_")[0]])
    single = dict(lr="lrs", l2_reg="l2_regs", embedding_size="embedding_sizes", num_layers="num_layerss",
                  UB_ratio="UB_ratios", UI_ratio="UI_ratios", BI_ratio="BI_ratios", c_temp="c_temps",
                  c_lambda="c_lambdas")
    for key, source in single.items():
        values = base.pop(source)
        if len(values) != 1:
            raise ValueError(f"The validation protocol requires one {source} value per run")
        base[key] = values[0]
    for key in ("epochs", "batch_size_train", "batch_size_test", "test_interval", "max_train_batches", "drop_last"):
        value = getattr(args, key, None)
        if value is not None:
            base[key] = value
        elif key in defaults:
            base[key] = defaults[key]
    workers = args.workers if args.workers is not None else defaults.get("workers", 0)
    seed = args.seed if args.seed is not None else defaults.get("seed", 0)
    base.update(
        dataset=args.dataset, data_path=str(Path(args.data_path or base["data_path"]).resolve()),
        workers_train=workers, workers_test=workers, seed=seed,
        load_test=False, binary_bi=True, validate_splits=True, quiet=args.quiet, strict_loss=True,
    )
    if base["aug_type"] == "OP" and any(base[name] != 0 for name in ("UB_ratio", "UI_ratio", "BI_ratio")):
        raise ValueError("OP requires all augmentation ratios to be zero")
    if any(base[key] < 1 for key in ("epochs", "batch_size_train", "batch_size_test", "test_interval", "ed_interval")):
        raise ValueError("Epoch counts, batch sizes and intervals must be positive")
    if workers < 0 or seed < 0 or (base.get("max_train_batches") is not None and base["max_train_batches"] < 1):
        raise ValueError("Invalid worker count, seed or engineering batch limit")
    if not {20, 40}.issubset(base["topk"]):
        raise ValueError("Validation protocol evaluates Recall and NDCG at 20 and 40")
    return base


def run_from_args(args, fit, evaluate):
    if getattr(args, "gpu", None) is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    if args.threads is not None:
        torch.set_num_threads(args.threads)
    device = choose_device(args.device)
    config = load_config(args.config)
    conf = recommendation_config(args, config)
    defaults = config.get("diffwbr", {}).get("weights", {})
    item_topk = args.item_topk
    ratio = args.item_ratio
    if item_topk is None and ratio is None and args.model == "DiffWBR":
        item_topk = defaults.get("initial_k", {}).get(args.dataset.split("_")[0])
    options = dict(item_topk=item_topk, ratio=ratio,
                   gamma=args.gamma if args.gamma is not None else defaults.get("gamma", 3.0),
                   seed=args.tie_seed if args.tie_seed is not None else defaults.get("tie_seed", 19))
    return run_recommendation(
        conf, args.model, device, Path(args.output), fit, evaluate, score_path=args.scores, control=args.control,
        options=options, scope=args.scope or defaults.get("scope", "pool"), resume=args.resume,
    )


def source_version():
    root = Path(__file__).resolve().parents[1]
    files = [root / name for name in ("train.py", "utility.py", "models/MultiCBR.py", "diffwbr_cli.py")]
    files.extend(sorted((root / "diffwbr").glob("*.py")))
    return {file.relative_to(root).as_posix(): file_hash(file) for file in files}


def data_version(conf):
    root = Path(conf["data_path"]) / conf["dataset"]
    names = (f"{conf['dataset'].split('_')[0]}_data_size.txt", "bundle_item.txt", "user_item.txt",
             "user_bundle_train.txt", "user_bundle_tune.txt")
    return {name: file_hash(root / name) for name in names}


def write_csv(path, rows):
    if not rows:
        return
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    with atomic_open(path) as target:
        target.write(stream.getvalue().encode("utf-8"))


def seed_run(seed):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def numpy_rng_state(rng):
    algorithm, keys, offset, has_gauss, cached = rng.get_state()
    return algorithm, keys.tolist(), offset, has_gauss, cached


def set_numpy_rng_state(rng, state):
    algorithm, keys, offset, has_gauss, cached = state
    rng.set_state((algorithm, np.asarray(keys, dtype=np.uint32), offset, has_gauss, cached))


def rng_state(device, sampler):
    return dict(python=random.getstate(), numpy=numpy_rng_state(np.random), sampler=numpy_rng_state(sampler),
                torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)


def restore_rng(state, device, sampler):
    random.setstate(state["python"])
    set_numpy_rng_state(np.random, state["numpy"])
    set_numpy_rng_state(sampler, state["sampler"])
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def prepare_weights(graph, name, path, control, options):
    if name == "MultiCBR":
        if path is not None or control is not None:
            raise ValueError("Use DiffWBR for score-based or control weighting")
        return None, {"method": "mean"}
    if (path is None) == (control is None):
        raise ValueError("Provide exactly one --scores or --control")
    if control is not None:
        scores = control_scores(graph, control, options["seed"])
        reference = dict(method=control)
    else:
        path = Path(path)
        scores, meta = load_scores(path, graph)
        reference = dict(method="diffusion", cache=str(path.resolve()),
                         score_hash=meta["score_hash"], identity=meta["identity"])
    weighted, stats = build_weights(graph, scores, **options)
    return weighted, dict(reference, options=options, statistics=stats)


def metric_row(metrics):
    return {f"{metric}@{k}": value for metric, values in metrics.items() for k, value in values.items()}


def checkpoint_order(row):
    return row["recall@20"], row["ndcg@20"], -row["epoch"]


ED_GRAPH_NAMES = ("UB_propagation_graph", "UI_propagation_graph", "UI_aggregation_graph",
                  "BI_propagation_graph", "BI_aggregation_graph")


def saved_weights(directory, manifest):
    if manifest["model"] == "MultiCBR":
        if manifest["binary_graph"] != manifest["weight_hash"]:
            raise ValueError(f"Mean run has an unexpected weight identity: {directory}")
        return None
    weighted = sp.load_npz(directory / "weights.npz")
    if not sp.isspmatrix_csr(weighted) or sparse_hash(weighted) != manifest["weight_hash"]:
        raise ValueError(f"Saved weights do not match the run manifest: {directory}")
    return weighted


def completed_run(directory, *, verify_weights=False):
    manifest = read_json(directory / "manifest.json")
    result = read_json(directory / "result.json")
    if (result["status"] != "complete" or result["run_id"] != fingerprint(manifest)[:16]
            or file_hash(directory / "best.pt") != result["checkpoint_sha256"]):
        raise ValueError(f"Run manifest or best checkpoint disagrees with the completed result: {directory}")
    if verify_weights:
        saved_weights(directory, manifest)
    return manifest, result


def publish_best(directory, digest):
    best = directory / "best.pt"
    if best.exists() and file_hash(best) == digest:
        return
    pending = directory / "best.pending.pt"
    if not pending.exists() or file_hash(pending) != digest:
        raise ValueError(f"Best checkpoint is missing or inconsistent with the committed epoch: {directory}")
    os.replace(pending, best)


def run_recommendation(conf, name, device, root, fit, evaluate, *, score_path=None, control=None,
                       options=None, scope="pool", resume=True, dataset=None, prepared=None,
                       versions=None):
    conf = dict(conf, load_test=False, validate_splits=True, binary_bi=True, strict_loss=True)
    data_hashes, source = versions if versions is not None else (data_version(conf), source_version())
    graph_data = dataset if dataset is not None else Datasets(conf)
    if dataset is None and data_version(conf) != data_hashes:
        raise ValueError("Recommendation inputs changed while loading the dataset")
    if max(conf["topk"]) > graph_data.num_bundles:
        raise ValueError("Evaluation topk exceeds the size of the candidate set")
    graph = graph_data.graphs[2]
    if graph_data.bi_duplicate_edges:
        print(f"{conf['dataset']}: {graph_data.bi_duplicate_edges} duplicate B-I input edges; "
              "validation runs use binary membership")
    weighted, weight_info = prepared if prepared is not None else prepare_weights(
        graph, name, score_path, control, options,
    )
    manifest = dict(version=VERSION, protocol="validation", config=conf, model=name,
                    device=str(device), torch=str(torch.__version__), threads=torch.get_num_threads(),
                    scope=scope, source=source, data=data_hashes,
                    binary_graph=sparse_hash(graph), duplicate_bi_edges=graph_data.bi_duplicate_edges,
                    weights=weight_info, weight_hash=sparse_hash(graph if weighted is None else weighted))
    run_id = fingerprint(manifest)[:16]
    directory = Path(root).resolve() / conf["dataset"] / f"{name}-{run_id}"
    result_path = directory / "result.json"
    with artifact_lock(directory / "run.lock"):
        latest = directory / "latest.pt"
        if result_path.exists():
            result = read_json(result_path)
            if result["status"] == "complete":
                return directory, completed_run(directory, verify_weights=True)[1]
        if not resume and (result_path.exists() or latest.exists()):
            raise FileExistsError(f"Run already exists. Enable resume or use a new output path: {directory}")
        write_json(directory / "manifest.json", manifest)
        if weighted is not None:
            with atomic_open(directory / "weights.npz") as stream:
                sp.save_npz(stream, weighted)
        device_conf = dict(conf, device=device, num_users=graph_data.num_users,
                           num_bundles=graph_data.num_bundles, num_items=graph_data.num_items)
        seed_run(conf["seed"])
        sampler = np.random.RandomState(conf["seed"] % (2**32))
        graph_data.bundle_train_data.sampling_rng = sampler
        model = MultiCBR(device_conf, graph_data.graphs, weighted, scope).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=conf["lr"], weight_decay=conf["l2_reg"])
        best, history, start_epoch, elapsed, peak_so_far = None, [], 0, 0.0, 0
        best_sha256, completed_epoch, completed_steps = None, 0, 0
        if latest.exists():
            state = torch.load(latest, map_location="cpu", weights_only=True)
            if state["run_id"] != run_id:
                raise ValueError(f"Resume checkpoint belongs to a different configuration: {latest}")
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            for attr, tensor in state["ed_graphs"].items():
                setattr(model, attr, tensor.to(device))
            restore_rng(state["rng"], device, sampler)
            best, history, start_epoch = state["best"], state["history"], state["epoch"]
            elapsed, peak_so_far = state["seconds"], state["peak"] or 0
            completed_epoch, completed_steps = start_epoch, state["steps"]
            best_sha256 = state["best_sha256"]
            if best_sha256 is not None:
                publish_best(directory, best_sha256)
        tic = perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        def peak_memory():
            return max(peak_so_far, torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None

        def check_epoch(epoch, steps):
            nonlocal best, best_sha256, completed_epoch, completed_steps
            new_best = False
            if epoch % conf["test_interval"] == 0 or epoch == conf["epochs"]:
                metrics = evaluate(model, graph_data.val_loader, device_conf)
                row = dict(epoch=epoch, steps=steps, **metric_row(metrics))
                if not all(math.isfinite(value) for value in row.values()):
                    raise ValueError(f"Non-finite validation metrics: {row}")
                history.append(row)
                print(f"{directory.name} validation {row}", flush=True)
                for key, value in metric_row(metrics).items():
                    writer.add_scalar(f"val/{key}", value, steps)
                if best is None or checkpoint_order(row) > checkpoint_order(best):
                    best = row
                    pending = directory / "best.pending.pt"
                    save_tensor(pending, dict(run_id=run_id, model=model.state_dict(), metrics=row))
                    best_sha256 = file_hash(pending)
                    new_best = True
            graphs = {attr: getattr(model, attr) for attr in ED_GRAPH_NAMES} if conf["aug_type"] == "ED" else {}
            save_tensor(latest, dict(
                model=model.state_dict(), optimizer=optimizer.state_dict(), run_id=run_id,
                rng=rng_state(device, sampler),
                best=best, best_sha256=best_sha256, history=history, epoch=epoch, steps=steps, ed_graphs=graphs,
                seconds=elapsed + perf_counter() - tic, peak=peak_memory(),
            ))
            completed_epoch, completed_steps = epoch, steps
            if new_best:
                publish_best(directory, best_sha256)
            write_csv(directory / "validation.csv", history)

        write_json(result_path, dict(status="running", run_id=run_id, resumed_from_epoch=start_epoch))
        try:
            with SummaryWriter(str(directory / "tensorboard")) as writer:
                fit(model, graph_data, device_conf, optimizer, writer, start_epoch=start_epoch, on_epoch=check_epoch)
            if completed_epoch != conf["epochs"] or best_sha256 is None:
                raise RuntimeError("Recommendation finished without its final epoch and a validation checkpoint")
            write_csv(directory / "validation.csv", history)
            result = dict(status="complete", run_id=run_id, best=best, epochs=completed_epoch, steps=completed_steps,
                          seconds=elapsed + perf_counter() - tic, peak_cuda_bytes=peak_memory(),
                          checkpoint_sha256=best_sha256)
            write_json(result_path, result)
        except (Exception, KeyboardInterrupt) as error:
            write_json(result_path, dict(status="failed", run_id=run_id,
                                        seconds=elapsed + perf_counter() - tic, peak_cuda_bytes=peak_memory(),
                                        failure=f"{type(error).__name__}: {error}"))
            raise
    return directory, result


def lock_result(directory):
    directory = Path(directory).resolve()
    with artifact_lock(directory / "run.lock"):
        manifest, result = completed_run(directory, verify_weights=True)
        locked = dict(run_id=result["run_id"], manifest_sha256=fingerprint(manifest),
                      checkpoint_sha256=result["checkpoint_sha256"], validation=result["best"])
        path = directory / "locked.json"
        if path.exists() and read_json(path) != locked:
            raise ValueError("An existing lock refers to a different checkpoint")
        write_json(path, locked)
        return path


def final_test(directory, device, evaluate):
    directory = Path(directory).resolve()
    with artifact_lock(directory / "run.lock"):
        return evaluate_locked_run(directory, device, evaluate)


def locked_run(directory):
    lock = read_json(directory / "locked.json")
    manifest, completed = completed_run(directory)
    if (lock["manifest_sha256"] != fingerprint(manifest) or lock["checkpoint_sha256"] != completed["checkpoint_sha256"]
            or lock["run_id"] != completed["run_id"] or lock["validation"] != completed["best"]):
        raise ValueError("Final test requires the exact locked manifest and checkpoint")
    return manifest, lock


def evaluate_locked_run(directory, device, evaluate):
    manifest, lock = locked_run(directory)
    conf = dict(manifest["config"], load_test=True, validate_splits=True, strict_loss=True)
    weighted = saved_weights(directory, manifest)
    if manifest["data"] != data_version(conf):
        raise ValueError("Training inputs changed since the locked run")
    test_file = Path(conf["data_path"]) / conf["dataset"] / "user_bundle_test.txt"
    test_hash = file_hash(test_file)
    output = directory / "final-test.json"
    if output.exists():
        report = read_json(output)
        if report["lock"] != lock or report["test_sha256"] != test_hash:
            raise ValueError("Test data or selection changed after final-test")
        return report
    if manifest["source"] != source_version():
        raise ValueError("Recommendation source changed since the locked run")
    data = Datasets(conf)
    if manifest["data"] != data_version(conf) or test_hash != file_hash(test_file):
        raise ValueError("Recommendation inputs changed while loading the final-test dataset")
    graph = data.graphs[2]
    if manifest["binary_graph"] != sparse_hash(graph):
        raise ValueError("B-I graph or saved weights do not match the locked checkpoint")
    conf.update(device=device, num_users=data.num_users, num_bundles=data.num_bundles, num_items=data.num_items)
    model = MultiCBR(conf, data.graphs, weighted, manifest["scope"]).to(device)
    state = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
    if state["run_id"] != lock["run_id"] or state["metrics"] != lock["validation"]:
        raise ValueError("Best checkpoint metadata disagrees with the lock")
    model.load_state_dict(state["model"])
    tic = perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    result = dict(lock=lock, test_sha256=test_hash, metrics=metric_row(evaluate(model, data.test_loader, conf)),
                  seconds=perf_counter() - tic, device=str(device),
                  peak_cuda_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None)
    write_json(output, result)
    return result
