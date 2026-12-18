"""Orthonormal temporal basis m_k(t) and normalized Wick-Hermite polynomials."""

from __future__ import annotations

import math

import torch

from src.wce.multi_index import MultiIndexSet


def eval_cosine_basis(t: torch.Tensor, num_modes_k: int, t_max: float = 1.0) -> torch.Tensor:
    """Evaluate orthonormal cosine basis {m_k(t)}_{k=1}^K on [0, t_max]."""
    modes = [torch.full_like(t, 1.0 / math.sqrt(t_max))]
    scale = math.sqrt(2.0 / t_max)
    for k in range(2, num_modes_k + 1):
        modes.append(scale * torch.cos((k - 1) * math.pi * t / t_max))
    return torch.stack(modes, dim=-1)


def eval_cosine_antiderivative(
    t: torch.Tensor, num_modes_k: int, t_max: float = 1.0
) -> torch.Tensor:
    """Evaluate M_k(t) = int_0^t m_k(s) ds for the orthonormal cosine basis."""
    modes = [t / math.sqrt(t_max)]
    for k in range(2, num_modes_k + 1):
        freq = (k - 1) * math.pi
        modes.append((math.sqrt(2.0 * t_max) / freq) * torch.sin(freq * t / t_max))
    return torch.stack(modes, dim=-1)


def eval_normalized_hermite_1d(xi: torch.Tensor, max_order: int) -> torch.Tensor:
    """Evaluate normalized probabilists' Hermite polynomials H_n(xi) for n=0..max_order."""
    polys = [torch.ones_like(xi)]
    if max_order >= 1:
        polys.append(xi)
    for n in range(1, max_order):
        h_next = (xi * polys[n] - math.sqrt(n) * polys[n - 1]) / math.sqrt(n + 1)
        polys.append(h_next)
    return torch.stack(polys, dim=-1)


def eval_wick_hermite_basis(xi: torch.Tensor, index_set: MultiIndexSet) -> torch.Tensor:
    """Evaluate multi-dimensional Wick-Hermite polynomials H_alpha(xi)."""
    h_1d = eval_normalized_hermite_1d(xi, index_set.p)
    alpha = index_set.alpha_tensor.to(xi.device)
    k_idx = torch.arange(index_set.k, device=xi.device).unsqueeze(0)
    h_selected = h_1d[:, k_idx, alpha]
    return h_selected.prod(dim=-1)
