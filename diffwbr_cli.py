"""Command-line entry point for DiffWBR precomputation and validation experiments."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from statistics import mean, stdev

import torch

from diffwbr.edge_scores import ScoreSettings
from diffwbr.experiment import add_recommendation_args, choose_device, final_test, load_config, lock_result
from diffwbr.experiment import locked_run, saved_weights
from diffwbr.pipeline import DenoiseSettings, prepare_scores, train_denoiser
from diffwbr.storage import json_text, read_json, write_json
from utility import read_bundle_membership


def add_diffusion_args(parser):
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--mode", choices=("deletion", "gaussian", "binary"))
    parser.add_argument("--steps", type=int)
    parser.add_argument("--hidden", type=int)
    parser.add_argument("--time-dim", type=int)
    parser.add_argument("--denoise-lr", type=float)
    parser.add_argument("--denoise-batch-size", type=int)
    parser.add_argument("--denoise-epochs", type=int)
    parser.add_argument("--denoise-seed", type=int)
    parser.add_argument("--denoise-max-batches", type=int, help="engineering runs only")
    parser.add_argument("--gaussian-decay", type=float)
    parser.add_argument("--binary-prior", choices=("sparse", "symmetric"))
    parser.add_argument("--pos-weight", type=float)
    parser.add_argument("--fixed-mask-rate", type=float, help="fixed deletion-rate control")
    parser.add_argument("--score-method", choices=("grouped", "natural_masked", "direct"))
    parser.add_argument("--score-seed", type=int)
    parser.add_argument("--score-repeats", type=int)
    parser.add_argument("--score-groups", type=int)
    parser.add_argument("--score-batch-size", type=int)
    parser.add_argument("--direct-fraction", type=float)
    parser.add_argument("--rebuild-training", action="store_true")
    parser.add_argument("--rebuild-scores", action="store_true")


def settings_from_args(args, config):
    options = config.get("diffwbr", {})
    denoise = dict(options.get("diffusion", {}))
    score = dict(options.get("scoring", {}))
    flags = {
        "lr": "denoise_lr", "batch_size": "denoise_batch_size", "epochs": "denoise_epochs",
        "seed": "denoise_seed", "max_batches": "denoise_max_batches",
    }
    for key in asdict(DenoiseSettings()):
        value = getattr(args, flags.get(key, key), None)
        if value is not None:
            denoise[key] = value
    for key in asdict(ScoreSettings()):
        value = getattr(args, "direct_fraction" if key == "direct_fraction" else f"score_{key}", None)
        if value is not None:
            score[key] = value
    return DenoiseSettings(**denoise), ScoreSettings(**score), Path(args.cache or options.get("cache", "runs_diffwbr/cache"))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("train-denoiser", "score"):
        command = commands.add_parser(name)
        command.add_argument("-d", "--dataset", default="Youshu")
        command.add_argument("--config", default="config.yaml")
        command.add_argument("--data-path")
        command.add_argument("--device", default="auto")
        command.add_argument("--threads", type=int)
        add_diffusion_args(command)
        if name == "score":
            command.add_argument("--train-missing", action="store_true")
    for name in ("grid", "search", "compare"):
        command = commands.add_parser(name)
        add_recommendation_args(command, single=False)
        add_diffusion_args(command)
        command.add_argument("--datasets", nargs="+")
        command.add_argument("--seeds", nargs="+", type=int)
        command.add_argument("--modes", nargs="+", choices=("deletion", "gaussian", "binary"))
        command.add_argument("--execute", action="store_true")
        command.add_argument("--retries", type=int, default=0)
        command.add_argument("--estimate-gflops", type=float)
        command.add_argument("--report", type=Path)
        if name in {"search", "compare"}:
            command.add_argument("--from-report", type=Path, required=True)
        if name == "search":
            command.add_argument("--search-modes", type=int, default=1, help="number of promising modes per dataset")
        if name == "compare":
            command.add_argument("--uniform-mode", choices=("deletion", "gaussian", "binary"))
    lock = commands.add_parser("lock")
    lock.add_argument("run", type=Path)
    final = commands.add_parser("final-test")
    final.add_argument("run", type=Path)
    final.add_argument("--device", default="auto")
    final.add_argument("--threads", type=int)
    summary = commands.add_parser("final-summary")
    summary.add_argument("runs", type=Path, nargs="+")
    summary.add_argument("--output", type=Path)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.command == "lock":
        print(lock_result(args.run))
        return
    if args.command == "final-summary":
        print(json_text(summarize_final(args.runs, args.output)))
        return
    if args.threads is not None:
        torch.set_num_threads(args.threads)
    device = choose_device(args.device)
    if args.command == "final-test":
        from train import test
        print(json_text(final_test(args.run, device, test)))
        return
    config = load_config(args.config)
    denoise, score, cache = settings_from_args(args, config)
    if args.command in {"train-denoiser", "score"}:
        data_path = args.data_path or config[args.dataset.split("_")[0]]["data_path"]
        graph, duplicates = read_bundle_membership(data_path, args.dataset)
        print(f"{args.dataset} B-I shape={graph.shape} edges={graph.nnz} duplicates={duplicates}", flush=True)
        if args.command == "train-denoiser":
            checkpoint, *_ = train_denoiser(graph, denoise, cache, device, rebuild=args.rebuild_training)
        else:
            checkpoint = prepare_scores(graph, denoise, score, cache, device, rebuild=args.rebuild_scores,
                                        rebuild_training=args.rebuild_training,
                                        train_missing=args.train_missing or args.rebuild_training)
        print(checkpoint.resolve(), flush=True)
        return
    from diffwbr.study import run_study
    from train import fit, test
    run_study(args, config, device, denoise, score, cache, fit, test)


def summarize_final(runs, output):
    trials = []
    for run in runs:
        manifest, lock = locked_run(run)
        saved_weights(run, manifest)
        result = read_json(run / "final-test.json")
        if result["lock"] != lock:
            raise ValueError(f"Final test no longer matches its lock: {run}")
        config = dict(manifest["config"])
        seed = config.pop("seed")
        # Recommendation seeds may differ. Require identical data, graphs, and training settings.
        identity = (config, manifest["model"], manifest["scope"], manifest["data"],
                    manifest["weight_hash"], manifest["source"], result["test_sha256"],
                    manifest["torch"], manifest["device"], manifest["threads"], result["device"])
        if trials and identity != trials[0][0]:
            raise ValueError("Summarize one matched configuration and dataset at a time")
        trials.append((identity, seed, result["metrics"]))
    seeds = [trial[1] for trial in trials]
    if len(seeds) != len(set(seeds)):
        raise ValueError("Final summary requires distinct recommendation seeds")
    metrics = {}
    for key in trials[0][2]:
        values = [trial[2][key] for trial in trials]
        metrics[key] = dict(mean=mean(values), sample_sd=stdev(values) if len(values) > 1 else None)
    result = dict(dataset=trials[0][0][0]["dataset"], model=trials[0][0][1], seeds=seeds,
                  runs=[str(run.resolve()) for run in runs], metrics=metrics)
    if output is not None:
        write_json(output, result)
    return result


if __name__ == "__main__":
    main()
