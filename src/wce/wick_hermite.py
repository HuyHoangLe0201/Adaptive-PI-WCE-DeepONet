"""Sparse Wick-Hermite triple-product tensor C_{alpha, beta, gamma} = E[H_a H_b H_c]."""

from __future__ import annotations

import math
from itertools import product as iter_product
from typing import Tuple

import torch

from src.wce.multi_index import MultiIndexSet


def hermite_triple_1d(a: int, b: int, c: int) -> float:
    """Exact 1D normalized probabilists' Hermite triple product E[H_a H_b H_c]."""
    total = a + b + c
    if total % 2 != 0:
        return 0.0
    s = total // 2
    if s < a or s < b or s < c:
        return 0.0
    num = math.sqrt(math.factorial(a) * math.factorial(b) * math.factorial(c))
    den = math.factorial(s - a) * math.factorial(s - b) * math.factorial(s - c)
    return num / den


class WickTripleProduct:
    """Precomputed sparse triple-product tensor for Wick/ordinary products in WCE."""

    def __init__(self, index_set: MultiIndexSet) -> None:
        self.index_set = index_set
        idx_a, idx_b, idx_c, vals = self._build_sparse_triples()
        self.idx_a = idx_a
        self.idx_b = idx_b
        self.idx_c = idx_c
        self.values = vals

    def _build_sparse_triples(
        self,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        p = self.index_set.p
        c1d = {}
        for a in range(p + 1):
            for b in range(p + 1):
                for c in range(p + 1):
                    val = hermite_triple_1d(a, b, c)
                    if val != 0.0:
                        c1d[(a, b, c)] = val

        triples_a, triples_b, triples_c, triples_v = [], [], [], []
        indices = self.index_set.indices
        index_to_id = self.index_set.index_to_id
        j_count = len(indices)

        nz_coords = [tuple(m for m, val in enumerate(idx) if val > 0) for idx in indices]
        for i_a in range(j_count):
            alpha = indices[i_a]
            nz_a = set(nz_coords[i_a])
            for i_b in range(j_count):
                beta = indices[i_b]
                active_m = sorted(nz_a | set(nz_coords[i_b]))
                if not active_m:
                    triples_a.append(i_a)
                    triples_b.append(i_b)
                    triples_c.append(0)
                    triples_v.append(1.0)
                    continue
                choices_per_dim = []
                for m in active_m:
                    am, bm = alpha[m], beta[m]
                    opts = []
                    for cm in range(abs(am - bm), min(p, am + bm) + 1, 2):
                        val = c1d.get((am, bm, cm), 0.0)
                        if val != 0.0:
                            opts.append((cm, val))
                    choices_per_dim.append(opts)
                for combo in iter_product(*choices_per_dim):
                    if sum(cm for cm, _ in combo) > p:
                        continue
                    gamma_list = [0] * self.index_set.k
                    prod = 1.0
                    for m, (cm, val) in zip(active_m, combo):
                        gamma_list[m] = cm
                        prod *= val
                    i_c = index_to_id.get(tuple(gamma_list))
                    if i_c is not None:
                        triples_a.append(i_a)
                        triples_b.append(i_b)
                        triples_c.append(i_c)
                        triples_v.append(prod)

        return (
            torch.tensor(triples_a, dtype=torch.long),
            torch.tensor(triples_b, dtype=torch.long),
            torch.tensor(triples_c, dtype=torch.long),
            torch.tensor(triples_v, dtype=torch.float32),
        )

    def to(self, device: torch.device) -> "WickTripleProduct":
        self.idx_a = self.idx_a.to(device)
        self.idx_b = self.idx_b.to(device)
        self.idx_c = self.idx_c.to(device)
        self.values = self.values.to(device)
        return self

    def product(
        self,
        u_modes: torch.Tensor,
        v_modes: torch.Tensor,
        active_modes_end: int | None = None,
        chunk_size: int = 512,
    ) -> torch.Tensor:
        """Compute WCE coefficients of pointwise product u * v along mode axis 1."""
        out = torch.zeros_like(u_modes)
        if active_modes_end is not None and active_modes_end < self.index_set.num_indices:
            mask = (
                (self.idx_a < active_modes_end)
                & (self.idx_b < active_modes_end)
                & (self.idx_c < active_modes_end)
            )
            idx_a = self.idx_a[mask]
            idx_b = self.idx_b[mask]
            idx_c = self.idx_c[mask]
            vals = self.values[mask]
        else:
            idx_a, idx_b, idx_c, vals = self.idx_a, self.idx_b, self.idx_c, self.values

        n_nnz = idx_a.numel()
        if n_nnz == 0:
            return out

        view_shape = (1, -1) + (1,) * (u_modes.ndim - 2)
        for start in range(0, n_nnz, chunk_size):
            end = min(start + chunk_size, n_nnz)
            u_a = u_modes[:, idx_a[start:end]]
            v_b = v_modes[:, idx_b[start:end]]
            terms = u_a * v_b * vals[start:end].view(view_shape).to(dtype=u_modes.dtype)
            out.index_add_(1, idx_c[start:end], terms)
        return out
