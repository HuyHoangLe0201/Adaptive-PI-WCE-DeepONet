"""Wick-Malliavin (WM-Q) sparse product on normalized multi-dimensional Hermite polynomials.

For normalized 1D probabilists' Hermite polynomials H_a, H_b -> H_c, the linearization
integral E[H_a H_b H_c] is nonzero iff a + b + c is even and triangle inequalities hold,
corresponding to exactly g = (a + b - c) // 2 contractions between H_a and H_b.
The order-Q Wick-Malliavin approximation retains only multi-dimensional terms whose total
contraction order satisfies sum_m g_m <= Q:
    - Q = 0: Wick product (no contractions, c = a + b)
    - Q >= P: exact Galerkin projection onto the output index set
Reference: Mikulevicius, Rozovskii, Venturi, Karniadakis (2013); Zheng, Rozovskii, Karniadakis (2015).
"""
from __future__ import annotations

from itertools import product as iter_product
from typing import Tuple

import torch

from src.wce.multi_index import MultiIndexSet
from src.wce.wick_hermite import hermite_triple_1d


class WickMalliavinProduct:
    """Sparse WM-Q product C^{(Q)}_{alpha, beta, gamma} = E[H_a H_b H_c] * 1_{sum g <= Q}."""

    def __init__(
        self,
        index_set_a: MultiIndexSet,
        q_order: int,
        index_set_b: MultiIndexSet | None = None,
        index_set_c: MultiIndexSet | None = None,
    ) -> None:
        if q_order < 0:
            raise ValueError(f"q_order must be non-negative, got {q_order}.")
        self.index_set_a = index_set_a
        self.index_set_b = index_set_a if index_set_b is None else index_set_b
        self.index_set_c = index_set_a if index_set_c is None else index_set_c
        if self.index_set_a.k != self.index_set_b.k or self.index_set_a.k != self.index_set_c.k:
            raise ValueError("All MultiIndexSets must share stochastic dimension K.")
        self.q_order = int(q_order)
        self.idx_a, self.idx_b, self.idx_c, self.values = self._build_wm_triples()

    def _build_wm_triples(
        self,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        m_dim = self.index_set_a.k
        p_max = max(self.index_set_a.p, self.index_set_b.p, self.index_set_c.p)

        # Precompute 1D triple table with contraction count g = (a + b - c) // 2
        c1d = {}
        for a in range(p_max + 1):
            for b in range(p_max + 1):
                for c in range(abs(a - b), min(p_max, a + b) + 1, 2):
                    val = hermite_triple_1d(a, b, c)
                    if val != 0.0:
                        g = (a + b - c) // 2
                        c1d[(a, b, c)] = (val, g)

        ind_a = self.index_set_a.indices
        ind_b = self.index_set_b.indices
        ind_c = self.index_set_c.indices
        nz_a = [tuple(m for m, v in enumerate(idx) if v > 0) for idx in ind_a]
        nz_b = [tuple(m for m, v in enumerate(idx) if v > 0) for idx in ind_b]
        nz_c = [tuple(m for m, v in enumerate(idx) if v > 0) for idx in ind_c]

        tri_a, tri_b, tri_c, tri_v = [], [], [], []

        # Choose smaller loop pair: iterate (a, b) if |B| <= |C|, else iterate (a, c) and lookup b
        if len(ind_b) <= len(ind_c):
            c_map = self.index_set_c.index_to_id
            p_c = self.index_set_c.p
            for i_a, alpha in enumerate(ind_a):
                s_a = set(nz_a[i_a])
                for i_b, beta in enumerate(ind_b):
                    active_m = sorted(s_a | set(nz_b[i_b]))
                    if not active_m:
                        i_c = c_map.get((0,) * m_dim)
                        if i_c is not None:
                            tri_a.append(i_a)
                            tri_b.append(i_b)
                            tri_c.append(i_c)
                            tri_v.append(1.0)
                        continue
                    choices = []
                    possible = True
                    for m in active_m:
                        am, bm = alpha[m], beta[m]
                        opts = []
                        for cm in range(abs(am - bm), min(p_c, am + bm) + 1, 2):
                            item = c1d.get((am, bm, cm))
                            if item is not None and item[1] <= self.q_order:
                                opts.append((cm, item[0], item[1]))
                        if not opts:
                            possible = False
                            break
                        choices.append(opts)
                    if not possible:
                        continue
                    for combo in iter_product(*choices):
                        if sum(x[2] for x in combo) > self.q_order:
                            continue
                        if sum(x[0] for x in combo) > p_c:
                            continue
                        tup = [0] * m_dim
                        prod = 1.0
                        for m, (cm, val, _) in zip(active_m, combo):
                            tup[m] = cm
                            prod *= val
                        i_c = c_map.get(tuple(tup))
                        if i_c is not None:
                            tri_a.append(i_a)
                            tri_b.append(i_b)
                            tri_c.append(i_c)
                            tri_v.append(prod)
        else:
            b_map = self.index_set_b.index_to_id
            p_b = self.index_set_b.p
            for i_a, alpha in enumerate(ind_a):
                s_a = set(nz_a[i_a])
                for i_c, gamma in enumerate(ind_c):
                    active_m = sorted(s_a | set(nz_c[i_c]))
                    if not active_m:
                        i_b = b_map.get((0,) * m_dim)
                        if i_b is not None:
                            tri_a.append(i_a)
                            tri_b.append(i_b)
                            tri_c.append(i_c)
                            tri_v.append(1.0)
                        continue
                    choices = []
                    possible = True
                    for m in active_m:
                        am, gm = alpha[m], gamma[m]
                        opts = []
                        for bm in range(abs(am - gm), min(p_b, am + gm) + 1, 2):
                            item = c1d.get((am, bm, gm))
                            if item is not None and item[1] <= self.q_order:
                                opts.append((bm, item[0], item[1]))
                        if not opts:
                            possible = False
                            break
                        choices.append(opts)
                    if not possible:
                        continue
                    for combo in iter_product(*choices):
                        if sum(x[2] for x in combo) > self.q_order:
                            continue
                        if sum(x[0] for x in combo) > p_b:
                            continue
                        tup = [0] * m_dim
                        prod = 1.0
                        for m, (bm, val, _) in zip(active_m, combo):
                            tup[m] = bm
                            prod *= val
                        i_b = b_map.get(tuple(tup))
                        if i_b is not None:
                            tri_a.append(i_a)
                            tri_b.append(i_b)
                            tri_c.append(i_c)
                            tri_v.append(prod)

        return (
            torch.tensor(tri_a, dtype=torch.long),
            torch.tensor(tri_b, dtype=torch.long),
            torch.tensor(tri_c, dtype=torch.long),
            torch.tensor(tri_v, dtype=torch.float64),
        )

    def to(self, device: torch.device) -> "WickMalliavinProduct":
        self.idx_a = self.idx_a.to(device)
        self.idx_b = self.idx_b.to(device)
        self.idx_c = self.idx_c.to(device)
        self.values = self.values.to(device)
        return self

    def product(
        self,
        u_modes: torch.Tensor,
        v_modes: torch.Tensor,
        chunk_size: int = 2048,
    ) -> torch.Tensor:
        """Compute WM-Q product of u_modes and v_modes along axis 1."""
        bs = u_modes.shape[0]
        j_out = self.index_set_c.num_indices
        out = torch.zeros(
            (bs, j_out, *u_modes.shape[2:]), dtype=u_modes.dtype, device=u_modes.device
        )
        n_nnz = self.idx_a.numel()
        if n_nnz == 0:
            return out
        view_shape = (1, -1) + (1,) * (u_modes.ndim - 2)
        for start in range(0, n_nnz, chunk_size):
            end = min(start + chunk_size, n_nnz)
            terms = (
                u_modes[:, self.idx_a[start:end]]
                * v_modes[:, self.idx_b[start:end]]
                * self.values[start:end].view(view_shape).to(dtype=u_modes.dtype)
            )
            out.index_add_(1, self.idx_c[start:end], terms)
        return out
