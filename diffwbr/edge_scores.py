"""Recover scores on existing edges with held-out targets or a direct control."""

from collections import Counter
from dataclasses import dataclass
from itertools import islice

import numpy as np
import torch


@dataclass(frozen=True)
class ScoreSettings:
    method: str = "grouped"
    groups: int = 4
    repeats: int = 3
    batch_size: int = 64
    seed: int = 17
    direct_fraction: float = 0.2

    def __post_init__(self):
        if self.method not in {"grouped", "direct", "natural_masked"}:
            raise ValueError(f"Unknown scoring method {self.method}")
        if self.groups < 2 or min(self.repeats, self.batch_size) < 1 or not 0 < self.direct_fraction < 1:
            raise ValueError("Scoring needs at least two groups, positive repeats/batch size and 0 < direct_fraction < 1")


@dataclass(frozen=True)
class Probe:
    row: int
    edges: np.ndarray
    step: int


def grouped_probes(graph, process, settings, rng, fixed_step=None):
    time_steps = {}
    for _ in range(settings.repeats):
        for row, (start, stop) in enumerate(zip(graph.indptr[:-1], graph.indptr[1:])):
            count = int(stop - start)
            if count <= 1:
                continue
            edges = rng.permutation(np.arange(start, stop))
            for group in np.array_split(edges, min(settings.groups, count)):
                fraction = (len(group), count)
                if fraction not in time_steps:
                    time_steps[fraction] = fixed_step or process.step_for_fraction(len(group) / count)
                step = time_steps[fraction]
                yield Probe(row, group, step)


def batched(iterable, size):
    it = iter(iterable)
    while batch := list(islice(it, size)):
        yield batch


def probe_inputs(graph, process, probes, method, generator, device):
    rows = [probe.row for probe in probes]
    x = torch.from_numpy(graph[rows].toarray()).to(device)
    steps = torch.tensor([probe.step for probe in probes], dtype=torch.long, device=device)
    edge_ids = np.concatenate([probe.edges for probe in probes])
    coords = (
        torch.as_tensor(np.repeat(np.arange(len(probes)), [len(probe.edges) for probe in probes]), device=device),
        torch.as_tensor(graph.indices[edge_ids].astype(np.int64), device=device),
    )
    if method == "grouped":
        x[coords] = 0
        if process.mode != "deletion":
            corrupted = process.corrupt(x, steps, generator)
            if process.mode == "binary":
                corrupted[x == 1] = 1
                corrupted[coords] = 0
            x = corrupted
    else:
        x = process.corrupt(x, steps, generator)
        if method == "conditional_fill":
            x[coords] = 0
    return x, steps, edge_ids, coords


def validate_score_method(mode, method):
    if mode == "deletion" and method == "direct":
        raise ValueError("Deletion is supervised on hidden bits. Use natural_masked.")
    if mode != "deletion" and method == "natural_masked":
        raise ValueError("natural_masked is the deletion control")


@torch.inference_mode()
def score_edges(graph, process, model, settings, device, pos_weight=1.0, fixed_step=None):
    validate_score_method(process.mode, settings.method)
    rng = np.random.default_rng(settings.seed)
    generator = torch.Generator(device=device).manual_seed(settings.seed)
    scores = np.zeros(graph.nnz, dtype=np.float64)
    counts = np.zeros(graph.nnz, dtype=np.int32)
    time_histogram = Counter()
    masked_fraction_steps = {}
    model.eval()
    row_sizes = np.diff(graph.indptr)
    eligible_rows = np.flatnonzero(row_sizes > 1)
    direct_step = fixed_step or process.step_for_fraction(settings.direct_fraction)

    def accumulate(probes, method):
        for batch in batched(probes, settings.batch_size):
            time_histogram.update(probe.step for probe in batch)
            if method == "grouped":
                for probe in batch:
                    masked_fraction_steps[f"{len(probe.edges)}/{row_sizes[probe.row]}"] = probe.step
            x, t, edges, coords = probe_inputs(graph, process, batch, method, generator, device)
            predictions = model.predict_at(x, t, coords, process, pos_weight)
            if method == "natural_masked":
                deleted = x[coords] == 0
                edges = edges[deleted.cpu().numpy()]
                predictions = predictions[deleted]
            np.add.at(scores, edges, predictions.cpu().numpy())
            np.add.at(counts, edges, 1)

    conditional_count = 0
    if settings.method == "grouped":
        accumulate(grouped_probes(graph, process, settings, rng, fixed_step), "grouped")
    else:
        def full_row_probes():
            for row in eligible_rows:
                yield Probe(int(row), np.arange(graph.indptr[row], graph.indptr[row + 1]), direct_step)

        accumulate((probe for _ in range(settings.repeats) for probe in full_row_probes()), settings.method)
        if settings.method == "natural_masked":
            # One natural conditional draw for each uncovered edge. Only its own bit is forced.
            missing = np.flatnonzero((counts == 0) & np.repeat(row_sizes > 1, row_sizes))
            conditional_count = len(missing)
            missing_rows = np.searchsorted(graph.indptr[1:], missing, side="right")
            accumulate((Probe(int(row), np.array([edge]), direct_step)
                        for row, edge in zip(missing_rows, missing)), "conditional_fill")
    eligible = np.repeat(row_sizes > 1, row_sizes)
    if np.any(counts[eligible] == 0):
        raise RuntimeError("Score coverage is incomplete")
    if settings.method != "natural_masked" and np.any(counts[eligible] != settings.repeats):
        raise RuntimeError("Unexpected number of predictions per edge")
    stats = dict(
        step_histogram={str(t): count for t, count in sorted(time_histogram.items())},
        masked_fraction_steps=masked_fraction_steps,
        conditional_fill_edges=conditional_count, singleton_rows=int(np.count_nonzero(row_sizes == 1)),
        empty_rows=int(np.count_nonzero(row_sizes == 0)),
        prediction_count_min=int(counts[eligible].min()) if eligible.any() else 0,
        prediction_count_max=int(counts.max()) if len(counts) else 0,
    )
    return (scores / np.maximum(1, counts)).astype(np.float32), counts, stats
