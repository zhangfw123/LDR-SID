"""Nearest-neighbor semantic IDs, raw quality metrics, and collision repair.

Repair preserves every prefix and one item per occupied final code. Only the
remaining items are matched to free final-level codes. Item order is the tie
breaker when selecting the retained item; the matching solver receives rows
and code indices in ascending order for deterministic assignment.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


def _validate_codes(codes: np.ndarray, codebook_size: int) -> np.ndarray:
    codes = np.asarray(codes)
    if codes.ndim != 2 or codes.shape[1] == 0:
        raise ValueError("codes must have shape (num_items, num_levels >= 1)")
    if not isinstance(codebook_size, (int, np.integer)) or codebook_size < 1:
        raise ValueError("codebook_size must be a positive integer")
    if not np.issubdtype(codes.dtype, np.integer):
        raise ValueError("codes must contain integer code indices")
    if codes.size and (codes.min() < 0 or codes.max() >= codebook_size):
        raise ValueError("code indices must be in [0, codebook_size)")
    return codes.astype(np.int64, copy=False)


def raw_code_metrics(codes: np.ndarray, codebook_size: int) -> dict[str, Any]:
    """Compute catalog statistics *before* uniqueness is enforced.

    ``collision_rate`` counts excess items, (N - number of unique SIDs) / N.
    ``fraction_items_in_colliding_groups`` instead counts every item whose
    SID is shared. Entropies use natural logarithms; perplexity is exp(entropy).
    An empty catalog has zero usage probabilities, entropy, and perplexity.
    """
    codes = _validate_codes(codes, codebook_size)
    n_items = len(codes)
    _, counts = np.unique(codes, axis=0, return_counts=True)
    num_unique = len(counts)
    extra_items = n_items - num_unique
    shared_items = int(counts[counts > 1].sum())
    levels = []
    for level in range(codes.shape[1]):
        usage = np.bincount(codes[:, level], minlength=codebook_size)
        probabilities = usage / n_items if n_items else np.zeros(codebook_size)
        nonzero = probabilities[probabilities > 0]
        entropy = float(-(nonzero * np.log(nonzero)).sum())
        levels.append(
            {
                "level": level,
                "counts": usage.tolist(),
                "probabilities": probabilities.tolist(),
                "used_codes": int(np.count_nonzero(usage)),
                "utilization": float(np.count_nonzero(usage) / codebook_size),
                "entropy": entropy,
                "perplexity": float(np.exp(entropy)) if n_items else 0.0,
            }
        )
    return {
        "num_items": n_items,
        "num_unique_sids": num_unique,
        "extra_colliding_items": extra_items,
        "collision_rate": float(extra_items / n_items) if n_items else 0.0,
        "num_colliding_sid_groups": int(np.count_nonzero(counts > 1)),
        "fraction_items_in_colliding_groups": (
            float(shared_items / n_items) if n_items else 0.0
        ),
        "levels": levels,
    }


def repair_collisions(
    codes: np.ndarray,
    final_residuals: np.ndarray,
    final_codebook: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Repair collisions by minimum-cost matching within each fixed prefix.

    For each occupied suffix, retain the nearest item (first row on a tie).
    Match the remaining rows to previously unused suffixes by squared distance
    from their final-level residuals. This changes exactly N-U rows in a prefix
    with N items and U occupied suffixes. The retained rows are constraints, so
    cost is minimized only over the remaining matching, as in the Method.

    A prefix with more items than final-level codes cannot be made unique and
    raises ``ValueError`` before any output is returned. Inputs are not mutated.
    """
    final_codebook = np.asarray(final_codebook, dtype=np.float64)
    final_residuals = np.asarray(final_residuals, dtype=np.float64)
    if final_codebook.ndim != 2 or min(final_codebook.shape) < 1:
        raise ValueError("final_codebook must have shape (codebook_size, latent_dim)")
    k, latent_dim = final_codebook.shape
    codes = _validate_codes(codes, k)
    if final_residuals.shape != (len(codes), latent_dim):
        raise ValueError("final_residuals must match the item count and latent dimension")
    if not np.isfinite(final_codebook).all() or not np.isfinite(final_residuals).all():
        raise ValueError("residuals and codebook must contain only finite values")

    groups: dict[tuple[int, ...], list[int]] = {}
    for index, prefix in enumerate(codes[:, :-1]):
        groups.setdefault(tuple(prefix.tolist()), []).append(index)
    for prefix, rows in groups.items():
        if len(rows) > k:
            raise ValueError(
                f"Prefix {prefix} contains {len(rows)} items but only {k} final-level "
                "codes are available. Prefix-preserving collision repair is impossible."
            )

    repaired = codes.copy()
    moved = 0
    matched_cost = 0.0
    repaired_groups = 0
    for rows in groups.values():
        row_indices = np.asarray(rows, dtype=np.int64)
        suffixes = codes[row_indices, -1]
        occupied = np.unique(suffixes)
        if len(occupied) == len(rows):
            continue
        repaired_groups += 1
        pending: list[int] = []
        for suffix in occupied:
            candidates = row_indices[suffixes == suffix]
            distances = np.square(
                final_residuals[candidates] - final_codebook[suffix]
            ).sum(axis=1)
            retained = candidates[int(np.argmin(distances))]
            pending.extend(int(row) for row in candidates if row != retained)
        pending_rows = np.asarray(sorted(pending), dtype=np.int64)
        free_codes = np.setdiff1d(np.arange(k), occupied, assume_unique=True)
        costs = np.square(
            final_residuals[pending_rows, None, :] - final_codebook[None, free_codes, :]
        ).sum(axis=2)
        matched_rows, matched_columns = linear_sum_assignment(costs)
        repaired[pending_rows[matched_rows], -1] = free_codes[matched_columns]
        matched_cost += float(costs[matched_rows, matched_columns].sum())
        moved += len(pending_rows)

    unique_raw = len(np.unique(codes, axis=0))
    unique_repaired = len(np.unique(repaired, axis=0))
    if unique_repaired != len(codes) or moved != len(codes) - unique_raw:
        raise RuntimeError("Internal error: collision repair violated its uniqueness invariant")
    return repaired, {
        "num_items": len(codes),
        "num_prefix_groups": len(groups),
        "num_repaired_prefix_groups": repaired_groups,
        "num_unique_raw_sids": unique_raw,
        "num_unique_repaired_sids": unique_repaired,
        "num_changed_items": moved,
        "minimum_required_changes": len(codes) - unique_raw,
        "matching_squared_distance": matched_cost,
        "prefixes_preserved": True,
    }

