"""Rank existing B-I edges and assign unnormalized aggregation weights."""

import math
from fractions import Fraction

import numpy as np


def build_weights(graph, scores, *, item_topk=None, ratio=None, gamma=3.0, seed=0):
    if (item_topk is None) == (ratio is None):
        raise ValueError("Specify exactly one of item_topk and ratio")
    if item_topk is not None and (not isinstance(item_topk, int) or isinstance(item_topk, bool) or item_topk < 1):
        raise ValueError("item_topk must be a positive integer")
    if ratio is not None and not 0 < ratio <= 1:
        raise ValueError("ratio must be in (0, 1]")
    if not math.isfinite(gamma) or not 1 <= gamma <= np.finfo(np.float32).max:
        raise ValueError("gamma must be finite and at least 1")
    scores = np.asarray(scores)
    if scores.shape != (graph.nnz,) or not np.isfinite(scores).all():
        raise ValueError("Expected one finite score per original CSR edge")
    ratio = Fraction(str(ratio)) if ratio is not None else None
    gamma = float(np.float32(gamma))
    # Large finite weights may still overflow a float32 row sum.
    dtype = np.float64 if gamma > np.finfo(np.float32).max / graph.shape[1] else np.float32
    weighted = graph.astype(dtype, copy=True)
    weighted.data.fill(1)
    summary = dict(nonempty=0, all_selected=0, changed=0, tied_edges=0, selected_share=0.0)
    for row, (start, stop) in enumerate(zip(graph.indptr[:-1], graph.indptr[1:])):
        n = int(stop - start)
        if not n:
            continue
        k = min(item_topk, n) if item_topk is not None else min(n, max(1, math.ceil(ratio * n)))
        values = scores[start:stop]
        tie_order = np.random.default_rng([seed, row]).permutation(n)
        order = np.lexsort((tie_order, -values.astype(np.float64)))
        weighted.data[start + order[:k]] = gamma
        _, counts = np.unique(values, return_counts=True)
        summary["nonempty"] += 1
        summary["all_selected"] += k == n
        summary["changed"] += k < n and gamma != 1
        summary["tied_edges"] += int(counts[counts > 1].sum())
        summary["selected_share"] += k * gamma / (n + (gamma - 1) * k)
    total = max(1, summary["nonempty"])
    stats = dict(
        nonempty_rows=summary["nonempty"],
        all_selected_rate=summary["all_selected"] / total,
        changed_pool_rows_rate=summary["changed"] / total,
        tied_edge_rate=summary["tied_edges"] / max(1, graph.nnz),
        mean_selected_weight_share=summary["selected_share"] / total,
    )
    return weighted, stats


def control_scores(graph, method, seed):
    if method == "random":
        return np.random.default_rng(seed).random(graph.nnz, dtype=np.float32)
    if method == "popularity":
        return np.bincount(graph.indices, minlength=graph.shape[1])[graph.indices].astype(np.float32)
    raise ValueError(f"Unknown control {method}")
