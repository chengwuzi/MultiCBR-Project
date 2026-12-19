"""Produce the batch journal's CSV, text and exploratory analysis."""

from collections import Counter
from statistics import mean, median

from diffwbr import atomic_open, write_csv


METRICS = {"recall_20": "recall@20", "ndcg_20": "ndcg@20", "recall_40": "recall@40", "ndcg_40": "ndcg@40"}


def write_text(path, content):
    with atomic_open(path) as stream:
        stream.write(content.encode("utf-8"))


def display(value):
    return "—" if value is None else f"{value:.6f}"


def label(task):
    if task["kind"] == "scores":
        return f"{task['id']}  {task['dataset']} {task['mode']} 扩散与评分"
    if task["mode"] is None:
        return f"{task['id']}  {task['dataset']} MultiCBR"
    return (f"{task['id']}  {task['dataset']} {task['mode']} {task['scope']} "
            f"r={task['ratio']} γ={task['gamma']}")


def result_rows(plan, jobs):
    baselines = {}
    for task in plan["tasks"]:
        entry = jobs[task["id"]]
        if task["kind"] == "recommendation" and task["mode"] is None and entry["status"] == "complete":
            baselines[task["dataset"]] = entry["result"]["best"]
    rows = []
    for task in plan["tasks"]:
        if task["kind"] != "recommendation":
            continue
        entry = jobs[task["id"]]
        result = entry.get("result", {})
        best = result.get("best", {})
        baseline = baselines.get(task["dataset"], {})
        mode = task["mode"]
        row = dict(
            experiment_id=task["id"], dataset=task["dataset"], model="DiffWBR" if mode else "MultiCBR",
            diffusion_mode=mode, scope=task["scope"] if mode else None, ratio=task["ratio"], gamma=task["gamma"],
            denoise_seed=plan["diffusion"]["seed"] if mode else None,
            score_seed=plan["scoring"]["seed"] if mode else None,
            recommendation_seed=plan["datasets"][task["dataset"]]["config"]["seed"],
            best_epoch=best.get("epoch"), **{name: best.get(key) for name, key in METRICS.items()},
        )
        for metric, key in METRICS.items():
            score, reference = row[metric], baseline.get(key)
            row[f"{metric}_improvement"] = (
                (score - reference) / reference * 100 if score is not None and reference else None
            )
        row.update(
            training_time=result.get("seconds"), peak_gpu_memory=result.get("peak_cuda_bytes"),
            status=entry["status"], run_directory=result.get("run_directory"),
            attempts=len(entry["attempts"]), failure=entry.get("failure"),
        )
        rows.append(row)
    order = {name: i for i, name in enumerate(plan["datasets"])}
    return sorted(rows, key=lambda row: (order[row["dataset"]], row["experiment_id"]))


def write_reports(directory, plan, jobs):
    rows = result_rows(plan, jobs)
    write_csv(directory / "summary.csv", rows)
    status = Counter(row["status"] for row in rows)
    lines = [f"{plan['batch_id']} 推荐实验汇总", f"共 {len(rows)} 组 · {dict(status)}", ""]
    for row in rows:
        name = (f"{row['experiment_id']} {row['model']} {row['diffusion_mode'] or ''} "
                f"{row['scope'] or ''} r={row['ratio']} γ={row['gamma']}")
        lines.append(f"{name}  {row['status']}  尝试 {row['attempts']} 次")
        if row["status"] == "complete":
            metrics = "  ".join(f"{metric}={display(row[metric])}" for metric in METRICS)
            lines.append(f"  epoch {row['best_epoch']}  {metrics}  Recall@20 提升%="
                         f"{display(row['recall_20_improvement'])}  训练秒={display(row['training_time'])}")
            lines.append(f"  {row['run_directory']}")
        elif row["failure"]:
            lines.append(f"  {row['failure']}")
    write_text(directory / "summary.txt", "\n".join(lines) + "\n")
    return rows


def paired_deltas(rows, field, low, high, keys, metric):
    lower = {tuple(row[key] for key in keys): row[metric] for row in rows if row[field] == low}
    return [row[metric] - lower[key] for row in rows if row[field] == high
            and (key := tuple(row[name] for name in keys)) in lower]


def delta_line(values):
    if not values:
        return "暂无可用配对"
    return (f"{len(values)} 对，均差 {display(mean(values))}，"
            f"正/平/负 {sum(x > 0 for x in values)}/{sum(x == 0 for x in values)}/{sum(x < 0 for x in values)}")


def analysis_markdown(plan, rows):
    lines = [f"# {plan['batch_id']} 探索性实验分析", "",
             "指标均来自验证集选中的同一个 checkpoint。本批使用单个推荐种子，统计用于筛选后续候选。", ""]
    for dataset in plan["datasets"]:
        planned = [row for row in rows if row["dataset"] == dataset]
        weighted = [row for row in planned if row["model"] == "DiffWBR"]
        trials = [row for row in weighted if row["status"] == "complete"]
        baseline = next((row for row in planned if row["model"] == "MultiCBR"
                         and row["status"] == "complete"), None)
        lines.extend([f"## {dataset}", "", f"有效加权组合 {len(trials)}/{len(weighted)}。", ""])
        if baseline:
            metrics = "，".join(f"{label} {display(baseline[name])}" for name, label in METRICS.items())
            improved = [row for row in trials if row["recall_20"] > baseline["recall_20"]]
            both = sum(row["recall_20"] > baseline["recall_20"] and row["ndcg_20"] > baseline["ndcg_20"]
                       for row in trials)
            lines.extend([f"Mean 基线为 {metrics}。", ""])
            if trials:
                lines.extend([f"Recall@20 高于基线 {len(improved)}/{len(trials)} 组，覆盖 "
                              f"{len({row['diffusion_mode'] for row in improved})} 种扩散方式及 "
                              f"{len({row['scope'] for row in improved})} 种作用位置。"
                              f"Recall@20 和 NDCG@20 同时高于基线 {both}/{len(trials)} 组。", ""])
        else:
            lines.extend(["暂无完成的 Mean 基线，暂缺相对比较。", ""])
        lines.extend(["各指标依次列出最优、均值和中位数。", "",
                      "| 扩散方式 | 完成 | Recall@20 | NDCG@20 | Recall@40 | NDCG@40 | R@20 高于基线 |",
                      "|---|---:|---|---|---|---|---:|"])
        for mode in plan["matrix"]["diffusion_modes"]:
            group = [row for row in trials if row["diffusion_mode"] == mode]
            expected = sum(row["diffusion_mode"] == mode for row in weighted)
            wins = sum(row["recall_20"] > baseline["recall_20"] for row in group) if baseline else 0
            above = f"{wins}/{len(group)} ({wins/len(group):.2%})" if baseline and group else "—"
            stats = []
            for key in METRICS:
                values = [row[key] for row in group]
                stats.append(" / ".join(display(fn(values)) for fn in (max, mean, median)) if values else "—")
            lines.append(f"| {mode} | {len(group)}/{expected} | {' | '.join(stats)} | {above} |")
        lines.extend(["", "### 配对变化", ""])
        contrasts = [
            ("Scope，pool_and_bi − pool", "scope", "pool", "pool_and_bi", ("diffusion_mode", "ratio", "gamma")),
        ]
        low_ratio, high_ratio = min(plan["matrix"]["ratios"]), max(plan["matrix"]["ratios"])
        contrasts.append((f"比例，{high_ratio} − {low_ratio}", "ratio", low_ratio, high_ratio,
                          ("diffusion_mode", "scope", "gamma")))
        gammas = sorted(plan["matrix"]["gammas"])
        contrasts.extend((f"倍数，{high} − {low}", "gamma", low, high, ("diffusion_mode", "scope", "ratio"))
                         for low, high in zip(gammas, gammas[1:]))
        for title, field, low, high, keys in contrasts:
            lines.append(f"- {title}。Recall@20 {delta_line(paired_deltas(trials, field, low, high, keys, 'recall_20'))}。"
                         f"NDCG@20 {delta_line(paired_deltas(trials, field, low, high, keys, 'ndcg_20'))}。")
        groups = {(r["diffusion_mode"], r["scope"], r["ratio"], r["gamma"]): r["recall_20"] for r in trials}
        for g0, g1 in zip(gammas, gammas[1:]):
            interaction = []
            for mode in plan["matrix"]["diffusion_modes"]:
                for scope in plan["matrix"]["scopes"]:
                    cells = [(mode, scope, r, g) for r, g in
                             ((high_ratio, g1), (high_ratio, g0), (low_ratio, g1), (low_ratio, g0))]
                    if all(cell in groups for cell in cells):
                        a, b, c, d = (groups[cell] for cell in cells)
                        interaction.append((a - b) - (c - d))
            lines.append(f"- 比例与倍数交互 {g0} → {g1}。Recall@20 差分之差 {delta_line(interaction)}。")
        top = sorted(trials, key=lambda row: (-row["recall_20"], -row["ndcg_20"], row["experiment_id"]))[:5]
        lines.extend(["", "### 验证集候选前五", "",
                      "| 配置 | R@20 | N@20 | R@40 | N@40 | R@20 提升% | N@20 提升% | R@40 提升% | N@40 提升% |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for row in top:
            name = (f"{row['experiment_id']} {row['diffusion_mode']} {row['scope']} "
                    f"r={row['ratio']} γ={row['gamma']}")
            values = [row[k] for k in METRICS] + [row[f"{k}_improvement"] for k in METRICS]
            lines.append(f"| {name} | {' | '.join(map(display, values))} |")
        if top:
            best = top[0]
            evidence = (
                "可优先复验这组及得分接近的邻近参数，使用配对种子和同一基线重跑。"
                if baseline and best["recall_20"] > baseline["recall_20"]
                else "当前有效结果尚未给出 Recall@20 优于已知基线的证据，保留基线与首位候选供复验。"
            )
            lines.extend(["", f"下一轮可以先核查 {best['experiment_id']}。{evidence}", ""])
        else:
            lines.extend(["", "暂无有效的加权候选。", ""])
    return "\n".join(lines) + "\n"
