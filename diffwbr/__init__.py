"""DiffWBR diffusion, edge weighting and experiment workflows."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import csv
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
import hashlib
import io
from itertools import islice
import json
import math
import os
from pathlib import Path
import random
from statistics import mean, stdev
import tempfile
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter
import yaml

from models.MultiCBR import MultiCBR
from utility import Datasets, read_data_size


# Experiment artifacts

VERSION = 1


def json_text(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def fingerprint(value):
    return hashlib.sha256(json_text(value).encode("utf-8")).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sparse_hash(graph):
    digest = hashlib.sha256()
    for array, dtype in ((graph.shape, "<i8"), (graph.indptr, "<i8"),
                         (graph.indices, "<i8"), (graph.data, "<f4")):
        digest.update(np.asarray(array, dtype=dtype).tobytes())
    return digest.hexdigest()


@contextmanager
def atomic_open(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            yield stream
            stream.close()
            os.replace(temporary, path)
        finally:
            stream.close()
            temporary.unlink(missing_ok=True)


@contextmanager
def artifact_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Closing the descriptor releases the OS lock, including after a crash.
        yield


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    with atomic_open(path) as stream:
        stream.write((json_text(value) + "\n").encode("utf-8"))


def save_tensor(path, value):
    with atomic_open(path) as stream:
        torch.save(value, stream)


def _package_sources():
    """Use the prior artifact identities for the exact source consolidation."""
    path = Path(__file__)
    raw = path.read_bytes()
    declaration = f'_CONSOLIDATED_SHA256 = "{_CONSOLIDATED_SHA256}"'.encode()
    normalized = raw.replace(b"\r\n", b"\n").replace(declaration, b'_CONSOLIDATED_SHA256 = ""', 1)
    if hashlib.sha256(normalized).hexdigest() == _CONSOLIDATED_SHA256:
        return dict(_PRE_MERGE_PACKAGE)
    return {"diffwbr/__init__.py": hashlib.sha256(raw).hexdigest()}


def _cache_source_digest(source, previous_path):
    # Shared imports and artifact functions can affect either cache.
    start, end = _CACHE_SECTIONS[previous_path]
    shared, shared_marker, _ = source.partition(b"\ndef _package_sources():")
    _, start_marker, rest = source.partition(start)
    section, end_marker, _ = rest.partition(end)
    if not (shared_marker and start_marker and end_marker):
        return hashlib.sha256(source).hexdigest()
    return hashlib.sha256(shared + section).hexdigest()


def _implementation_hash(previous_path):
    source = Path(__file__).read_bytes().replace(b"\r\n", b"\n")
    current = _cache_source_digest(source, previous_path)
    if current == _CONSOLIDATED_CACHE_SHA256[previous_path]:
        return _PRE_MERGE_PACKAGE[previous_path]
    return current

# Diffusion and denoising

@dataclass(frozen=True)
class Diffusion:
    mode: str = "deletion"
    steps: int = 20
    prior: float = 0.0
    gaussian_decay: float = 5.0

    def __post_init__(self):
        if self.mode not in {"deletion", "gaussian", "binary"} or self.steps < 1:
            raise ValueError("Expected deletion, gaussian or binary with positive steps")
        if not 0 <= self.prior <= 1 or not math.isfinite(self.gaussian_decay) or self.gaussian_decay <= 0:
            raise ValueError("Invalid Bernoulli prior or Gaussian decay")

    def alpha(self, t):
        if self.mode == "gaussian":
            return torch.exp(-self.gaussian_decay * t / self.steps)
        return 1 - t / self.steps

    def step_for_fraction(self, fraction):
        curve = self.alpha(torch.arange(1, self.steps + 1, dtype=torch.float64))
        return int((curve - (1 - fraction)).abs().argmin()) + 1

    def corrupt(self, x0, t, generator=None):
        a = self.alpha(t.to(x0.dtype))[:, None]
        if self.mode == "gaussian":
            noise = torch.randn(x0.shape, dtype=x0.dtype, device=x0.device, generator=generator)
            variance = -torch.expm1(-self.gaussian_decay * t.to(x0.dtype) / self.steps)[:, None]
            return a.sqrt() * x0 + variance.sqrt() * noise
        p = a * x0
        if self.mode == "binary":
            p = p + (1 - a) * self.prior
        return torch.bernoulli(p, generator=generator)

    def reverse_parameters(self, xt, t, x0_hat):
        """Return a Bernoulli probability or the mean and variance of the Gaussian step."""
        a = self.alpha(t.to(xt.dtype))[:, None]
        prev = self.alpha((t - 1).to(xt.dtype))[:, None]
        if self.mode == "deletion":
            return xt + (1 - xt) * x0_hat * (prev - a) / (1 - a)
        if self.mode == "gaussian":
            log_keep = -self.gaussian_decay / self.steps
            beta = -math.expm1(log_keep)
            noise = -torch.expm1(log_keep * t.to(xt.dtype))[:, None]
            previous_noise = -torch.expm1(log_keep * (t - 1).to(xt.dtype))[:, None]
            mean = (prev.sqrt() * beta * x0_hat + math.exp(log_keep / 2) * previous_noise * xt) / noise
            variance = beta * previous_noise / noise
            first = (t == 1)[:, None]
            return torch.where(first, x0_hat, mean), torch.where(first, 0.0, variance)

        # Q_t[j, observed] for each possible previous bit j.
        keep = a / prev
        positive_from_0 = (1 - keep) * self.prior
        positive_from_1 = keep + positive_from_0
        like_0 = torch.where(xt.bool(), positive_from_0, 1 - positive_from_0)
        like_1 = torch.where(xt.bool(), positive_from_1, 1 - positive_from_1)
        prev_from_0 = (1 - prev) * self.prior
        prev_from_1 = prev + prev_from_0

        def posterior(previous):
            numerator = like_1 * previous
            denominator = numerator + like_0 * (1 - previous)
            # The conditional distribution is undefined when the observation is impossible.
            return torch.where(denominator > 0, numerator / denominator.clamp_min(1e-30), previous)

        return (1 - x0_hat) * posterior(prev_from_0) + x0_hat * posterior(prev_from_1)

    def reverse_step(self, xt, t, x0_hat, generator=None):
        params = self.reverse_parameters(xt, t, x0_hat)
        if self.mode != "gaussian":
            return torch.bernoulli(params.clamp(0, 1), generator=generator)
        mean, variance = params
        result = mean.clone()
        noisy = t > 1
        if noisy.any():
            values = mean[noisy]
            noise = torch.randn(values.shape, dtype=values.dtype, device=values.device, generator=generator)
            result[noisy] = values + variance[noisy].sqrt() * noise
        return result


class Denoiser(nn.Module):
    def __init__(self, num_items, steps=20, hidden=128, time_dim=16):
        super().__init__()
        self.time_embedding = nn.Embedding(steps + 1, time_dim)
        self.input = nn.Linear(num_items, hidden)
        self.time_projection = nn.Linear(time_dim, hidden, bias=False)
        self.hidden = nn.Linear(hidden, hidden)
        self.output = nn.Linear(hidden, num_items)

    def encode(self, xt, t):
        hidden = F.silu(self.input(xt) + self.time_projection(self.time_embedding(t)))
        return F.silu(self.hidden(hidden))

    def forward(self, xt, t):
        return self.output(self.encode(xt, t))

    def predict_x0(self, xt, t, process, pos_weight=1.0):
        return self.recovery_score(self(xt, t), process, pos_weight)

    def predict_at(self, xt, t, coords, process, pos_weight=1.0):
        rows, columns = coords
        hidden = self.encode(xt, t)[rows]
        logits = (hidden * self.output.weight[columns]).sum(dim=1) + self.output.bias[columns]
        return self.recovery_score(logits, process, pos_weight)

    @staticmethod
    def recovery_score(logits, process, pos_weight):
        if process.mode != "gaussian":
            # Undo the fixed positive multiplier before using logits as probabilities.
            logits = logits - math.log(pos_weight)
        return logits.sigmoid()


def denoising_loss(logits, x0, xt, mode, pos_weight=1.0):
    if mode == "gaussian":
        error = (logits.sigmoid() - x0).square()
        return (error * (1 + (pos_weight - 1) * x0)).mean()
    weights = torch.as_tensor(pos_weight, dtype=logits.dtype, device=logits.device)
    losses = F.binary_cross_entropy_with_logits(logits, x0, pos_weight=weights, reduction="none")
    if mode == "deletion":
        supervised = xt == 0
        count = supervised.sum()
        if count.item() == 0:
            return None
        return (losses * supervised).sum() / count
    return losses.mean()


# Edge scoring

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


# Denoiser training and score caches

@dataclass(frozen=True)
class DenoiseSettings:
    mode: str = "deletion"
    steps: int = 20
    hidden: int = 128
    time_dim: int = 16
    lr: float = 0.001
    batch_size: int = 64
    epochs: int = 30
    seed: int = 11
    gaussian_decay: float = 5.0
    binary_prior: str = "sparse"
    pos_weight: float = 0.0
    fixed_mask_rate: float | None = None
    max_batches: int | None = None

    def __post_init__(self):
        if min(self.steps, self.hidden, self.time_dim, self.batch_size, self.epochs) < 1:
            raise ValueError("Denoiser dimensions, batch size and budget must be positive")
        if not math.isfinite(self.lr) or self.lr <= 0 or not math.isfinite(self.pos_weight) or self.pos_weight < 0:
            raise ValueError("Invalid denoising learning rate or positive weight")
        if self.binary_prior not in {"sparse", "symmetric"}:
            raise ValueError("Expected sparse or symmetric binary prior")
        if self.fixed_mask_rate is not None and (self.mode != "deletion" or not 0 < self.fixed_mask_rate < 1):
            raise ValueError("Fixed-mask control requires deletion and a masking rate in (0, 1)")
        if self.max_batches is not None and self.max_batches < 1:
            raise ValueError("max_batches must be positive")


def execution_identity(device):
    identity = dict(device_type=device.type, torch=str(torch.__version__))
    if device.type == "cuda":
        identity.update(cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device))
    else:
        identity["threads"] = torch.get_num_threads()
    return identity


def training_identity(graph, settings, device):
    density = graph.nnz / (graph.shape[0] * graph.shape[1])
    prior = (0.5 if settings.binary_prior == "symmetric" else density) if settings.mode == "binary" else 0.0
    process = Diffusion(settings.mode, settings.steps, prior, settings.gaussian_decay)
    pos_weight = settings.pos_weight or max(1.0, min(100.0, (1 - density) / max(density, 1e-12)))
    schedule = process.alpha(torch.arange(settings.steps + 1, dtype=torch.float64)).tolist()
    identity = dict(version=VERSION, data=sparse_hash(graph), shape=list(graph.shape),
                    execution=execution_identity(device),
                    code=dict(diffusion=_implementation_hash("diffwbr/diffusion.py"),
                              training=_implementation_hash("diffwbr/pipeline.py")),
                    process=asdict(process), alpha=schedule, pos_weight=pos_weight, training=asdict(settings))
    return process, pos_weight, identity


def train_denoiser(graph, settings, cache_root, device, *, rebuild=False, train_missing=True):
    process, pos_weight, identity = training_identity(graph, settings, device)
    path = Path(cache_root) / "denoisers" / fingerprint(identity)[:24] / "checkpoint.pt"
    with artifact_lock(path.with_suffix(".lock")):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(settings.seed)
            model = Denoiser(graph.shape[1], settings.steps, settings.hidden, settings.time_dim)
        model = model.to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=settings.lr)
        metrics = []
        if path.exists() and not rebuild:
            state = torch.load(path, map_location="cpu", weights_only=True)
            if state["identity"] != identity:
                raise ValueError(f"Denoiser cache has the wrong identity: {path}")
            model.load_state_dict(state["model"])
            metrics = state["epochs"]
            if len(metrics) < settings.epochs and train_missing:
                optimizer.load_state_dict(state["optimizer"])
        if len(metrics) < settings.epochs and not train_missing:
            raise FileNotFoundError(f"Completed denoiser required: {path}")
        fixed_step = None if settings.fixed_mask_rate is None else process.step_for_fraction(settings.fixed_mask_rate)
        for epoch in range(len(metrics), settings.epochs):
            tic = perf_counter()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            rows = np.random.default_rng([settings.seed, epoch]).permutation(graph.shape[0])
            generator = torch.Generator(device=device).manual_seed(settings.seed + epoch)
            totals = torch.zeros(7, device=device, dtype=torch.float64)
            updates = 0
            for batch, start in enumerate(range(0, len(rows), settings.batch_size)):
                if settings.max_batches is not None and batch >= settings.max_batches:
                    break
                x0 = torch.from_numpy(graph[rows[start:start + settings.batch_size]].toarray()).to(device)
                if fixed_step is None:
                    t = torch.randint(1, process.steps + 1, (len(x0),), device=device, generator=generator)
                else:
                    t = torch.full((len(x0),), fixed_step, device=device, dtype=torch.long)
                xt = process.corrupt(x0, t, generator)
                optimizer.zero_grad(set_to_none=True)
                loss = denoising_loss(model(xt, t), x0, xt, process.mode, pos_weight)
                if loss is not None:
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"Non-finite denoising loss in epoch {epoch + 1}")
                    loss.backward()
                    optimizer.step()
                    updates += 1
                    totals[0] += loss.detach()
                with torch.no_grad():
                    present = xt >= 0.5
                    totals[1] += (present & (x0 == 1)).sum()
                    totals[2] += x0.sum()
                    totals[3] += (present & (x0 == 0)).sum()
                    totals[4] += (~present.any(dim=1)).sum()
                    totals[5] += len(x0)
                    totals[6] += t.sum()
            total_loss, retained, original, added, empty, bundles, sum_steps = totals.tolist()
            peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
            stats = dict(epoch=epoch + 1, updates=updates, loss=total_loss / max(1, updates),
                         retained_fraction=retained / max(1, original), added_per_bundle=added / bundles,
                         empty_fraction=empty / bundles, mean_step=sum_steps / bundles,
                         seconds=perf_counter() - tic, peak_cuda_bytes=peak)
            metrics.append(stats)
            save_tensor(path, dict(identity=identity, model=model.state_dict(), optimizer=optimizer.state_dict(), epochs=metrics))
            print(f"Denoiser {settings.mode} epoch {epoch + 1}/{settings.epochs} {json_text(stats)}", flush=True)
        model.eval()
        checkpoint_hash = file_hash(path)
    return path, checkpoint_hash, model, process, pos_weight, identity, metrics


def count_hash(counts):
    return hashlib.sha256(counts.astype("<i4", copy=False).tobytes()).hexdigest()


def load_scores(path, graph, identity=None):
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata"].item())
        scores = archive["scores"]
        counts = archive["counts"]
        if metadata["version"] != VERSION or metadata["data"] != sparse_hash(graph):
            raise ValueError(f"Score cache data or version mismatch: {path}")
        if "count_hash" not in metadata:
            raise ValueError(f"Score cache predates coverage checksums; rebuild scores before reuse: {path}")
        if identity is not None and metadata["identity"] != identity:
            raise ValueError(f"Score cache settings mismatch: {path}")
        if (not np.array_equal(archive["shape"], graph.shape)
                or not np.array_equal(archive["indptr"], graph.indptr)
                or not np.array_equal(archive["indices"], graph.indices)
                or scores.dtype != np.float32 or scores.shape != (graph.nnz,)
                or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)) or counts.shape != scores.shape
                or counts.dtype != np.int32 or (counts < 0).any()):
            raise ValueError(f"Invalid sparse score cache: {path}")
    row_sizes = np.diff(graph.indptr)
    eligible = np.repeat(row_sizes > 1, row_sizes)
    settings = metadata["identity"]["scoring"]
    if (np.any(counts[eligible] == 0) or np.any(counts[~eligible] != 0)
            or (settings["method"] != "natural_masked" and np.any(counts[eligible] != settings["repeats"]))):
        raise ValueError(f"Score cache coverage mismatch: {path}")
    score_graph = graph.copy()
    score_graph.data = scores
    if metadata["score_hash"] != sparse_hash(score_graph) or metadata["count_hash"] != count_hash(counts):
        raise ValueError(f"Score cache content hash mismatch: {path}")
    return scores, metadata


def prepare_scores(graph, denoise, scoring, cache_root, device, *, rebuild=False, rebuild_training=False,
                   train_missing=True):
    validate_score_method(denoise.mode, scoring.method)
    checkpoint, checkpoint_hash, model, process, pos_weight, training, _ = train_denoiser(
        graph, denoise, cache_root, device, rebuild=rebuild_training, train_missing=train_missing,
    )
    identity = dict(training=training, checkpoint_sha256=checkpoint_hash, scoring=asdict(scoring),
                    scoring_code=_implementation_hash("diffwbr/edge_scores.py"),
                    execution=execution_identity(device))
    path = Path(cache_root) / "scores" / fingerprint(identity)[:24] / "scores.npz"
    with artifact_lock(path.with_suffix(".lock")):
        if path.exists() and not rebuild:
            load_scores(path, graph, identity)
            return path
        tic = perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        fixed_step = None if denoise.fixed_mask_rate is None else process.step_for_fraction(denoise.fixed_mask_rate)
        scores, counts, stats = score_edges(graph, process, model, scoring, device, pos_weight, fixed_step)
        if not np.isfinite(scores).all():
            raise RuntimeError("Scoring produced non-finite values")
        score_graph = graph.copy()
        score_graph.data = scores
        metadata = dict(version=VERSION, data=training["data"], identity=identity, stats=stats,
                        score_hash=sparse_hash(score_graph), count_hash=count_hash(counts),
                        checkpoint=str(checkpoint.resolve()),
                        seconds=perf_counter() - tic,
                        peak_cuda_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None)
        with atomic_open(path) as stream:
            np.savez_compressed(stream, shape=graph.shape, indptr=graph.indptr, indices=graph.indices,
                                scores=scores, counts=counts, metadata=json_text(metadata))
    return path


# Bundle weights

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


# Recommendation training and final evaluation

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
    names = ("train.py", "utility.py", "models/MultiCBR.py", "diffwbr_cli.py")
    sources = {name: file_hash(root / name) for name in names}
    package_sources = _package_sources()
    if "diffwbr/__init__.py" not in package_sources:
        for name, (current, original) in _ENTRYPOINT_SOURCE_ALIASES.items():
            raw = (root / name).read_bytes().replace(b"\r\n", b"\n")
            if hashlib.sha256(raw).hexdigest() == current:
                sources[name] = original
    return {**sources, **package_sources}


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


# Batch experiments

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


# Source identities at the time of consolidation.
_PRE_MERGE_PACKAGE = {
    "diffwbr/storage.py": "a5f2dab7bc7f6c42f7a1708861a382b51e2b37fd48df5f96fa813f399272dc70",
    "diffwbr/diffusion.py": "fb910041008dfb59e6491d15f26456b17e231505773567f4185d521d6c846370",
    "diffwbr/edge_scores.py": "75872a06a728ed0f4c12580f08386ed720a4c4f1f12c7164d8d614e3ad427e00",
    "diffwbr/pipeline.py": "6e3c70253a65d97676b7929e06453a098418a2ed12e45042b84dadbbf8e8d89b",
    "diffwbr/weights.py": "995ec93c08a0d69fb2a04aff2033c18e66f47fe7cf2bbcdfe4dcf7d26842dd2f",
    "diffwbr/experiment.py": "30954e94f3beffcbed0dfa7788490bf4a1954cd38a8389114772baf794b7793b",
    "diffwbr/study.py": "8fc86701486da829ba7ee337bf7df8c9aca1a98b1e502c14787de32b884f7a0c",
}
_ENTRYPOINT_SOURCE_ALIASES = {
    "train.py": (
        "304144d4c0b4e930cd66f5b2538391c12f4d2f96adc7399c314f53c367dc3cd8",
        "1fa2e627824222adb1a54b0662d9b7b47e16d4fe812995d2fc301b23f97012b0",
    ),
    "diffwbr_cli.py": (
        "2882329ac4d50e5a7fa16f22fe6539fbd956e952d571ecf864eb5b60ad1514e0",
        "822f01572f5a85633408e2cba440407151a73a93ebd121928692fdf375e17ea2",
    ),
}
_CACHE_SECTIONS = {
    "diffwbr/diffusion.py": (b"\n# Diffusion and denoising\n", b"\n# Edge scoring\n"),
    "diffwbr/edge_scores.py": (b"\n# Edge scoring\n", b"\n# Denoiser training and score caches\n"),
    "diffwbr/pipeline.py": (b"\n# Denoiser training and score caches\n", b"\n# Bundle weights\n"),
}
_CONSOLIDATED_CACHE_SHA256 = {
    "diffwbr/diffusion.py": "3e6da9ccdbb3b137758b3d0a0f66c80409d3f4d644138918394c76365db37e56",
    "diffwbr/edge_scores.py": "5d05ecdc9756789a2243b3f4b6284a4c8cfb1d41ab1f45f903e180075c5511b6",
    "diffwbr/pipeline.py": "69b677ca9fe7fd90ad5791c6f953b9bec8694b3d78d202f73ff5905ea7123e61",
}
_CONSOLIDATED_SHA256 = "acd2fe7d40ea83d266c3c3d33861a20b8d7b8cf8030371572d7afe9a0d0bd70d"
