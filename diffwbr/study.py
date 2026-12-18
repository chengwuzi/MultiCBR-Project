"""Serial paired experiments, validation-only searches, and matched controls."""

from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean, stdev
from types import SimpleNamespace

from diffwbr.experiment import completed_run, data_version, prepare_weights, recommendation_config, run_recommendation
from diffwbr.experiment import source_version, write_csv
from diffwbr.pipeline import execution_identity, prepare_scores, train_denoiser
from diffwbr.storage import artifact_lock, fingerprint, json_text, read_json, sparse_hash, write_json
from utility import Datasets, read_data_size


def variant(mode=None, *, k=None, ratio=None, gamma=3.0, scope="pool", control=None, method=None, fixed_mask=None):
    return dict(mode=mode, item_topk=k, ratio=ratio, gamma=gamma, scope=scope, control=control,
                method=method, fixed_mask=fixed_mask)


def validation_order(group):
    return group["recall@20_mean"], group["ndcg@20_mean"]


def summarize(jobs, seeds):
    groups = {}
    for row in jobs:
        groups.setdefault((row["dataset"], fingerprint(row["variant"])), {})[row["seed"]] = row
    summary = []
    for (dataset, _), entries in groups.items():
        if any(seed not in entries or entries[seed]["status"] != "complete" for seed in seeds):
            continue
        trial = [entries[seed] for seed in seeds]
        group = dict(dataset=dataset, variant=trial[0]["variant"], seeds=seeds,
                     runs=[entry["run"] for entry in trial])
        for metric in ("recall@20", "ndcg@20", "recall@40", "ndcg@40"):
            values = [entry["best"][metric] for entry in trial]
            group[f"{metric}_mean"] = mean(values)
            group[f"{metric}_sd"] = stdev(values) if len(values) > 1 else None
        summary.append(group)
    return summary


def uniform_choice(groups, datasets, modes):
    if set(datasets) != {"Youshu", "NetEase", "iFashion"} or set(modes) != {"deletion", "gaussian", "binary"}:
        return None
    baselines = {g["dataset"]: g["recall@20_mean"] for g in groups
                 if g["variant"]["mode"] is None and g["variant"]["control"] is None}
    if any(baselines.get(dataset, 0) <= 0 for dataset in datasets):
        return None
    gains = []
    for mode in modes:
        relative = []
        for dataset in datasets:
            candidates = [g for g in groups if g["dataset"] == dataset and g["variant"]["mode"] == mode]
            if candidates:
                best = max(candidates, key=validation_order)["recall@20_mean"]
                relative.append(best / baselines[dataset] - 1)
        if len(relative) == len(datasets):
            gains.append(dict(mode=mode, average_relative_recall20_gain=mean(relative)))
    if len(gains) != len(modes):
        return None
    return dict(selected=max(gains, key=lambda g: g["average_relative_recall20_gain"])["mode"], gains=gains)


def selection_report(path, command):
    report = read_json(path)
    plan = report["plan"]
    permitted = {"grid"} if command == "search" else {"grid", "search"}
    if (plan["command"] not in permitted or report["study_id"] != fingerprint(plan)
            or report.get("status", "complete") != "complete" or not report["jobs"]
            or any(job["status"] != "complete" for job in report["jobs"])):
        raise ValueError(f"Selection requires a completed validation study: {path}")
    if not plan.get("input_hashes"):
        raise ValueError(f"The source study has no recorded dataset fingerprints: {path}")
    groups = summarize(report["jobs"], plan["seeds"])
    if plan["command"] == "grid" and len(groups) != len(plan["datasets"]) * (1 + 2 * len(plan["modes"])):
        raise ValueError(f"Selection requires all source grid groups and paired seeds: {path}")
    checked = {}
    for job in report["jobs"]:
        directory = Path(job["run"])
        if directory not in checked:
            checked[directory] = completed_run(directory, verify_weights=True)
        manifest, completed = checked[directory]
        if (job["best"] != completed["best"] or job["dataset"] != manifest["config"]["dataset"]
                or job["seed"] != manifest["config"]["seed"] or job["variant"]["scope"] != manifest["scope"]
                or manifest["data"] != plan["input_hashes"][job["dataset"]]):
            raise ValueError(f"Selection journal disagrees with the completed run: {directory}")
    report["validation_summary"] = groups
    return report


def comparable_budget(conf):
    return {key: value for key, value in conf.items()
            if key not in {"seed", "quiet", "workers_train", "workers_test", "data_path", "validate_splits"}}


def estimate(dataset, conf, denoise, score, jobs, modules, device, gflops):
    users, bundles, items = read_data_size(conf["data_path"], dataset)
    params = 2 * items * denoise.hidden + denoise.hidden**2
    train_batches = (bundles + denoise.batch_size - 1) // denoise.batch_size
    train_rows = min(bundles, train_batches * denoise.batch_size)
    if denoise.max_batches is not None:
        train_rows = min(train_rows, denoise.max_batches * denoise.batch_size)
    diffusion_work = modules * (train_rows * denoise.epochs * 6 * params
                                + bundles * score.groups * score.repeats * 2 * items * denoise.hidden)
    embed = conf["embedding_size"]
    rank_work = jobs * ((conf["epochs"] - 1) // conf["test_interval"] + 1) * users * bundles * embed * 2
    peak_diffusion = 4 * (4 * params + 12 * denoise.batch_size * items)
    peak_recommendation = 4 * (
        14 * (users + bundles + items) * embed + 3 * conf["batch_size_test"] * bundles
        + 4 * conf["batch_size_train"] ** 2
    )
    return dict(dataset=dataset, device=str(device), recommendation_runs=jobs, denoiser_runs_at_most=modules,
                diffusion_tensor_gib_approx=round(peak_diffusion / 2**30, 2),
                recommendation_tensor_gib_approx_excluding_sparse_graphs=round(peak_recommendation / 2**30, 2),
                denoising_scoring_and_ranking_hours_approx=round((diffusion_work + rank_work) / (gflops * 3.6e12), 3),
                assumed_gflops=gflops, timing_excludes_recommender_training=True)


class Study:
    def __init__(self, args, config, device, denoise, scoring, cache, fit, evaluate, report_path, plan):
        self.args, self.config, self.device = args, config, device
        self.denoise, self.scoring, self.cache = denoise, scoring, cache
        self.fit, self.evaluate = fit, evaluate
        self.path, self.plan = report_path, plan
        self.study_id = fingerprint(plan)
        self.jobs = {}
        self.cache_paths = {}
        self.rebuilt_denoisers = set()
        self.equivalent = {}
        self.dataset_name = None
        self.source = plan["source"]
        if self.path.exists():
            previous = read_json(self.path)
            if previous["study_id"] != self.study_id:
                raise ValueError(f"Report already belongs to a different plan: {self.path}")
            for job in previous["jobs"]:
                key = (job["dataset"], fingerprint(job["variant"]), job["seed"])
                if job["status"] != "complete":
                    self.jobs[key] = job
                    continue
                directory = Path(job["run"])
                manifest, result = completed_run(directory, verify_weights=True)
                if job["best"] != result["best"]:
                    raise ValueError(f"Study metrics disagree with their completed run: {directory}")
                identity = (job["dataset"], job["seed"], job["variant"]["scope"], manifest["weight_hash"])
                self.equivalent[identity] = directory, result
                self.jobs[key] = job

    def recommend(self, dataset, choice, seed):
        key = (dataset, fingerprint(choice), seed)
        if key in self.jobs and self.jobs[key]["status"] == "complete":
            return self.jobs[key]
        config = recommendation_config(SimpleNamespace(**dict(vars(self.args), dataset=dataset, seed=seed)), self.config)
        entry = dict(dataset=dataset, seed=seed, variant=choice, status="failed")
        for attempt in range(self.args.retries + 1):
            try:
                if self.dataset_name != dataset:
                    self.dataset = None
                    self.dataset_name = None
                    self.dataset = Datasets(config)
                    self.data_hashes = self.plan["input_hashes"][dataset]
                    if data_version(config) != self.data_hashes:
                        raise ValueError(f"Recommendation inputs changed while loading {dataset}")
                    self.dataset_name = dataset
                graph = self.dataset.graphs[2]
                mode, control = choice["mode"], choice["control"]
                score_path = None
                if mode is not None:
                    denoise = replace(self.denoise, mode=mode, fixed_mask_rate=choice["fixed_mask"])
                    score = replace(self.scoring, method=choice["method"] or self.scoring.method)
                    cache_key = (dataset, denoise, score)
                    if cache_key not in self.cache_paths:
                        denoiser_key = (dataset, denoise)
                        if self.args.rebuild_training and denoiser_key not in self.rebuilt_denoisers:
                            train_denoiser(graph, denoise, self.cache, self.device, rebuild=True)
                            self.rebuilt_denoisers.add(denoiser_key)
                        self.cache_paths[cache_key] = prepare_scores(
                            graph, denoise, score, self.cache, self.device, rebuild=self.args.rebuild_scores,
                        )
                    score_path = self.cache_paths[cache_key]
                name = "MultiCBR" if mode is None and control is None else "DiffWBR"
                options = dict(item_topk=choice["item_topk"], ratio=choice["ratio"], gamma=choice["gamma"],
                               seed=self.plan["tie_seed"])
                prepared = prepare_weights(graph, name, score_path, control, options)
                weight = prepared[0]
                identity = (dataset, seed, choice["scope"], sparse_hash(graph if weight is None else weight))
                reused = identity in self.equivalent
                if reused:
                    directory, result = self.equivalent[identity]
                else:
                    directory, result = run_recommendation(
                        config, name, self.device, Path(self.args.output), self.fit, self.evaluate,
                        scope=choice["scope"], resume=self.args.resume, dataset=self.dataset, prepared=prepared,
                        versions=(self.data_hashes, self.source),
                    )
                    self.equivalent[identity] = directory, result
                entry.update(status="complete", run=str(directory), best=result["best"], attempts=attempt + 1,
                             reused_equivalent=reused, weight_statistics=prepared[1].get("statistics"),
                             score_cache=str(score_path) if score_path is not None else None)
                entry.pop("failure", None)
                break
            except (OSError, RuntimeError, ValueError) as error:
                entry.update(attempts=attempt + 1, failure=f"{type(error).__name__}: {error}")
                print(f"Failed {dataset} seed={seed} {choice} attempt={attempt + 1}: {error}", flush=True)
        self.jobs[key] = entry
        self.save()
        return entry

    def run_group(self, dataset, choice):
        for seed in self.plan["seeds"]:
            self.recommend(dataset, choice, seed)
        return self.group(dataset, choice)

    def group(self, dataset, choice):
        rows = [entry for (name, key, _), entry in self.jobs.items() if name == dataset and key == fingerprint(choice)]
        groups = summarize(rows, self.plan["seeds"])
        return groups[0] if groups else None

    def save(self, *, complete=False):
        jobs = list(self.jobs.values())
        groups = summarize(jobs, self.plan["seeds"])
        decision = None
        expected = len(self.plan["datasets"]) * (1 + 2 * len(self.plan["modes"]))
        if self.plan["command"] == "grid" and len(groups) == expected:
            decision = uniform_choice(groups, self.plan["datasets"], self.plan["modes"])
        report = dict(study_id=self.study_id, plan=self.plan, jobs=jobs, validation_summary=groups, uniform=decision,
                      status="complete" if complete else "incomplete")
        write_json(self.path, report)
        rows = []
        for entry in jobs:
            best = entry.get("best", {})
            rows.append(dict(
                dataset=entry["dataset"], seed=entry["seed"], **entry["variant"], status=entry["status"],
                epoch=best.get("epoch"), steps=best.get("steps"), recall20=best.get("recall@20"),
                ndcg20=best.get("ndcg@20"), recall40=best.get("recall@40"), ndcg40=best.get("ndcg@40"),
                equivalent=entry.get("reused_equivalent"), run=entry.get("run"), failure=entry.get("failure"),
            ))
        write_csv(self.path.with_suffix(".csv"), rows)


def search_candidates(study, dataset, start, space):
    choice = start["variant"]
    axis = "item_topk" if choice["item_topk"] is not None else "ratio"
    values = space["fixed_k"][dataset] if axis == "item_topk" else space["ratios"]
    first = [study.run_group(dataset, dict(choice, **{axis: value})) for value in sorted(set(values + [choice[axis]]))]
    if any(trial is None for trial in first):
        return
    winner = max(first, key=validation_order)["variant"]
    second = [study.run_group(dataset, dict(winner, gamma=gamma))
              for gamma in sorted(set(space["gammas"] + [winner["gamma"]]))]
    if any(trial is None for trial in second):
        return
    winner = max(first + second, key=validation_order)["variant"]
    # Refine at neighboring values on the two axes, keeping the same seeds and training budget.
    axis_neighbors = sorted(values, key=lambda value: abs(value - winner[axis]))[:2]
    gamma_neighbors = sorted(space["gammas"], key=lambda value: abs(value - winner["gamma"]))[:2]
    for value in axis_neighbors:
        for gamma in gamma_neighbors:
            study.run_group(dataset, dict(winner, gamma=gamma, **{axis: value}))


def run_study(args, config, device, denoise, scoring, cache, fit, evaluate):
    options = config["diffwbr"]
    space, weights = options["search"], options["weights"]
    datasets = args.datasets or space["datasets"]
    seeds = args.seeds or ([args.seed] if args.seed is not None else space[
        "paired_seeds" if args.command == "compare" else "seeds"
    ])
    modes = args.modes or space["modes"]
    if (len(set(seeds)) != len(seeds) or min(seeds) < 0 or args.retries < 0
            or len(set(datasets)) != len(datasets) or len(set(modes)) != len(modes)):
        raise ValueError("Datasets, modes and seeds must be unique; seeds and retries must be nonnegative")
    if args.command == "search" and args.search_modes < 1:
        raise ValueError("search-modes must be positive")
    scope = args.scope or weights["scope"]
    gamma = args.gamma if args.gamma is not None else weights["gamma"]
    initial_k = {name: args.item_topk if args.item_topk is not None else weights["initial_k"][name]
                 for name in datasets}
    initial_ratio = args.item_ratio if args.item_ratio is not None else weights["initial_ratio"]
    source = selection_report(args.from_report, args.command) if args.command != "grid" else None
    if source is not None and args.command == "search":
        if seeds != source["plan"]["seeds"]:
            raise ValueError("Search must use the paired seeds from its source grid")
    plan = dict(command=args.command, datasets=datasets, seeds=seeds, modes=modes, gamma=gamma, scope=scope,
                denoise=asdict(denoise), scoring=asdict(scoring),
                tie_seed=args.tie_seed if args.tie_seed is not None else weights["tie_seed"],
                device=str(device), config={}, from_study=source["study_id"] if source else None,
                selection_sha256=fingerprint(source["validation_summary"]) if source else None,
                source=source_version(), input_hashes={},
                initial_k=initial_k, initial_ratio=initial_ratio, execution=execution_identity(device),
                cache=str(cache.resolve()),
                search_space=space, search_modes=getattr(args, "search_modes", None),
                uniform_mode=getattr(args, "uniform_mode", None))
    print("Estimates use assumed dense throughput; exact training time and CUDA peaks are measured in each run.")
    gflops = args.estimate_gflops or (1000 if device.type == "cuda" else 30)
    if gflops <= 0:
        raise ValueError("Throughput estimate must be positive")
    for dataset in datasets:
        conf = recommendation_config(SimpleNamespace(**dict(vars(args), dataset=dataset, seed=seeds[0])), config)
        plan["config"][dataset] = conf
        if args.execute:
            plan["input_hashes"][dataset] = data_version(conf)
        if source is not None:
            if dataset not in source["plan"]["config"]:
                raise ValueError(f"The source study did not cover {dataset}")
            if (comparable_budget(source["plan"]["config"][dataset]) != comparable_budget(conf)
                    or source["plan"]["denoise"] != asdict(denoise) or source["plan"]["scoring"] != asdict(scoring)
                    or (args.execute and source["plan"]["input_hashes"][dataset] != plan["input_hashes"][dataset])):
                raise ValueError("Follow-up studies require the source data and matching training and scoring budgets")
            target_modes = {args.uniform_mode} if getattr(args, "uniform_mode", None) else set(modes)
            if not any(group["dataset"] == dataset and group["variant"]["mode"] in target_modes
                       for group in source["validation_summary"]):
                raise ValueError(f"No completed candidate for {dataset} in {args.from_report}")
        if args.command == "grid":
            runs, new_denoisers = 1 + 2 * len(modes), len(modes)
        elif args.command == "compare":
            runs, new_denoisers = 7, 2
        else:
            runs = 1 + args.search_modes * (max(len(space["fixed_k"][dataset]), len(space["ratios"]))
                                           + len(space["gammas"]) + 6)
            new_denoisers = args.search_modes
        print(json_text(estimate(dataset, conf, denoise, scoring, runs * len(seeds), new_denoisers, device, gflops)))
    print("Planned seeds:", seeds, flush=True)
    if not args.execute:
        return
    path = args.report or Path(args.output) / f"{args.command}-{fingerprint(plan)[:12]}.json"
    if path.suffix.lower() != ".json":
        raise ValueError("A study report needs a .json path. The adjacent .csv is generated separately.")
    with artifact_lock(path.with_suffix(".lock")):
        study = Study(args, config, device, denoise, scoring, cache, fit, evaluate, path, plan)
        execute_study(study, args, datasets, modes, initial_k, initial_ratio, gamma, scope, source, space)
    print(path.resolve())


def execute_study(study, args, datasets, modes, initial_k, initial_ratio, gamma, scope, source, space):
    for dataset in datasets:
        study.run_group(dataset, variant())
        if args.command == "grid":
            for mode in modes:
                study.run_group(dataset, variant(mode, k=initial_k[dataset], gamma=gamma, scope=scope))
                study.run_group(dataset, variant(mode, ratio=initial_ratio, gamma=gamma, scope=scope))
            continue
        candidates = [group for group in source["validation_summary"]
                      if group["dataset"] == dataset and group["variant"]["mode"] in modes]
        if args.command == "search":
            starts = []
            for mode in modes:
                same_mode = [g for g in candidates if g["variant"]["mode"] == mode]
                if same_mode:
                    starts.append(max(same_mode, key=validation_order))
            for start in sorted(starts, key=validation_order, reverse=True)[:args.search_modes]:
                search_candidates(study, dataset, start, space)
            continue
        if args.uniform_mode:
            candidates = [g for g in candidates if g["variant"]["mode"] == args.uniform_mode]
        chosen = max(candidates, key=validation_order)["variant"]
        main_method = chosen["method"] or study.scoring.method
        alternative = "natural_masked" if chosen["mode"] == "deletion" else "direct"
        method = "grouped" if main_method == alternative else alternative
        autoencoder_method = "natural_masked" if main_method == "direct" else main_method
        for recipe in (
            chosen, dict(chosen, mode=None, control="random"), dict(chosen, mode=None, control="popularity"),
            dict(chosen, mode="deletion", fixed_mask=0.25, method=autoencoder_method),
            dict(chosen, method=method),
            dict(chosen, scope="pool_and_bi" if chosen["scope"] == "pool" else "pool"),
        ):
            study.run_group(dataset, recipe)
    if any(entry["status"] != "complete" for entry in study.jobs.values()):
        study.save()
        raise RuntimeError(f"Some runs failed. See {study.path} and rerun the same command to resume.")
    study.save(complete=True)
