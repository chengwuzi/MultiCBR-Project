"""B-I row corruption and denoising. Time steps are indexed from 1 to T."""

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F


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
