"""Single-view latent distribution objectives with manuscript normalization."""

from __future__ import annotations

import math
from collections.abc import Mapping
from numbers import Integral, Real
from typing import Any

import torch
from torch import Tensor, nn


def _is_integer(value: Any, minimum: int = 1) -> bool:
    return isinstance(value, Integral) and not isinstance(value, bool) and value >= minimum


def _is_finite(value: Any) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def _check_latents(z: Tensor) -> Tensor:
    if z.ndim != 2 or min(z.shape) == 0 or not z.is_floating_point():
        raise ValueError("Regularization requires a nonempty floating [batch, dimension] tensor")
    return z.float() if z.dtype in (torch.float16, torch.bfloat16) else z


def _directions(z: Tensor, count: int, supplied: Tensor | None = None) -> Tensor:
    if supplied is None:
        supplied = torch.randn(z.shape[1], count, device=z.device, dtype=z.dtype)
    else:
        supplied = supplied.to(device=z.device, dtype=z.dtype)
        if supplied.ndim != 2 or supplied.shape[0] != z.shape[1] or supplied.shape[1] == 0:
            raise ValueError("Directions must have shape [dimension, projections]")
    return supplied / supplied.norm(dim=0, keepdim=True).clamp_min(torch.finfo(z.dtype).tiny)


class NoRegularizer(nn.Module):
    def forward(self, z: Tensor) -> Tensor:
        return z.sum() * 0

    def components(self, z: Tensor) -> dict[str, Tensor]:
        return {"none": self(z)}


class SIGReg(nn.Module):
    """Weighted characteristic-function discrepancy, averaged over directions.

    This integrates on [-T,T] using the trapezoid rule. It deliberately has
    no batch-size multiplier, matching the tokenizer objective in the paper.
    Optional explicit directions facilitate deterministic numerical checks.
    """

    def __init__(
        self, num_projections: int = 256, sigma: float = 1.0,
        integration_limit: float = 3.0, integration_points: int = 17,
    ) -> None:
        super().__init__()
        if (
            not _is_integer(num_projections) or not _is_integer(integration_points, 2)
            or not _is_finite(sigma) or sigma <= 0
            or not _is_finite(integration_limit) or integration_limit <= 0
        ):
            raise ValueError("Invalid SIGReg projection, scale, or quadrature configuration")
        self.num_projections = num_projections
        self.sigma = sigma
        self.integration_limit = integration_limit
        self.integration_points = integration_points

    def forward(self, z: Tensor, directions: Tensor | None = None) -> Tensor:
        z = _check_latents(z)
        directions = _directions(z, self.num_projections, directions)
        projections = z @ directions / self.sigma
        frequencies = torch.linspace(
            -self.integration_limit, self.integration_limit, self.integration_points,
            device=z.device, dtype=z.dtype,
        )
        target = (-frequencies.square() / 2).exp()
        angles = projections.unsqueeze(-1) * frequencies
        real = angles.cos().mean(dim=0)
        imaginary = angles.sin().mean(dim=0)
        integrand = ((real - target).square() + imaginary.square()) * target
        return torch.trapezoid(integrand, frequencies, dim=-1).mean()

    def components(self, z: Tensor) -> dict[str, Tensor]:
        return {"sig": self(z)}


class VISReg(nn.Module):
    """Center, population-standard-deviation, and Gaussian-quantile losses."""

    def __init__(
        self, num_projections: int = 256, scale_weight: float = 1.0,
        shape_weight: float = 1.0, center_weight: float = 1.0,
        epsilon: float = 1e-4,
    ) -> None:
        super().__init__()
        if not _is_integer(num_projections) or not _is_finite(epsilon) or epsilon <= 0:
            raise ValueError("VISReg needs a positive integer projection count and finite positive epsilon")
        if any(not _is_finite(weight) or weight < 0 for weight in (scale_weight, shape_weight, center_weight)):
            raise ValueError("VISReg component weights must be finite and nonnegative")
        self.num_projections = num_projections
        self.scale_weight = scale_weight
        self.shape_weight = shape_weight
        self.center_weight = center_weight
        self.epsilon = epsilon

    def components(self, z: Tensor, directions: Tensor | None = None) -> dict[str, Tensor]:
        z = _check_latents(z)
        mean = z.mean(dim=0)
        centered = z - mean
        # Clamp variance before sqrt to avoid the undefined sqrt derivative at 0.
        # Numerically this is precisely max(population_std, epsilon).
        scale = centered.square().mean(dim=0).clamp_min(self.epsilon ** 2).sqrt()
        standardized = centered / scale.detach()
        directions = _directions(z, self.num_projections, directions)
        ordered = (standardized @ directions).sort(dim=0).values
        ranks = torch.arange(1, z.shape[0] + 1, device=z.device, dtype=z.dtype)
        quantiles = math.sqrt(2) * torch.erfinv(2 * ranks / (z.shape[0] + 1) - 1)
        return {
            "center": mean.square().mean(),
            "scale": (scale - 1).square().mean(),
            "shape": (ordered - quantiles.unsqueeze(1)).square().mean(),
        }

    def forward(self, z: Tensor, directions: Tensor | None = None) -> Tensor:
        values = self.components(z, directions)
        return (
            self.scale_weight * values["scale"]
            + self.shape_weight * values["shape"]
            + self.center_weight * values["center"]
        )


def build_regularizer(config: Mapping[str, Any] | None) -> nn.Module:
    """Build ``none``, ``sigreg`` or ``visreg`` from a configuration mapping."""
    options = dict(config or {})
    name = str(options.pop("name", "none")).lower()
    if name == "none":
        if options:
            raise ValueError(f"The none regularizer has no options; unexpected keys: {sorted(options)}")
        return NoRegularizer()
    if name == "sigreg":
        return SIGReg(**options)
    if name == "visreg":
        return VISReg(**options)
    raise ValueError(f"Unknown regularizer: {name}")
