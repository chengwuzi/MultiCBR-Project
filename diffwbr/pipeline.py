"""Independent, resumable denoiser training and sparse score caches."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from diffwbr.diffusion import Denoiser, Diffusion, denoising_loss
from diffwbr.edge_scores import score_edges, validate_score_method
from diffwbr.storage import VERSION, artifact_lock, atomic_open, file_hash, fingerprint, json_text
from diffwbr.storage import save_tensor, sparse_hash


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
    source = Path(__file__).parent
    identity = dict(version=VERSION, data=sparse_hash(graph), shape=list(graph.shape),
                    execution=execution_identity(device),
                    code=dict(diffusion=file_hash(source / "diffusion.py"), training=file_hash(source / "pipeline.py")),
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
                    scoring_code=file_hash(Path(__file__).with_name("edge_scores.py")),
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
