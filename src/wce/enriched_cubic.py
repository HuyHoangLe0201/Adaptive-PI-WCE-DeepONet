"""D_P-gated intermediate closure enrichment C_{P, Q}(u) = Pi_{M,P}(u * Pi_{M,Q}(u^2))."""

from __future__ import annotations

from itertools import product as iter_product
from typing import Dict, Tuple

import torch

from src.wce.multi_index import MultiIndexSet
from src.wce.wick_hermite import WickTripleProduct, hermite_triple_1d


class EnrichedCubicContraction:
    """Computes enriched cubic WCE projections C_{2, Q}(u) and closure indicator D_{2, Q}(u).

    For P = 2, u^2 has chaos support strictly in |beta| <= 4. Separating the omitted
    intermediate shells |beta| = 3 and |beta| = 4 gives:
        Q = 2: C_{2,2}(u) = Pi_2(u * Pi_2(u^2))                (base two-pass closure)
        Q = 3: C_{2,3}(u) = C_{2,2}(u) + Pi_2(u * u^2_{|b|=3})  (order-0 & order-1 exact)
        Q = 4: C_{2,4}(u) = Pi_2(u^3)                           (full Galerkin cubic)
    along with the variational closure indicators D_{2, Q}(u) = 0.25 ||(I - Pi_Q)(u^2)||^2.
    """

    def __init__(self, index_set: MultiIndexSet) -> None:
        if index_set.p != 2:
            raise ValueError(f"EnrichedCubicContraction currently requires P=2, got P={index_set.p}.")
        self.index_set = index_set
        self.triple_p2 = WickTripleProduct(index_set)
        (
            self.sq3,
            self.cb3,
            self.n_tail3,
            self.sq4,
            self.cb4,
            self.n_tail4,
        ) = self._build_shell_tables()

    def _build_shell_tables(self):
        m_dim = self.index_set.k
        indices = self.index_set.indices
        j2 = len(indices)
        nz_p2 = [tuple(m for m, v in enumerate(idx) if v > 0) for idx in indices]

        c1d: Dict[Tuple[int, int, int], float] = {}
        for a in range(5):
            for b in range(5):
                for c in range(5):
                    val = hermite_triple_1d(a, b, c)
                    if val != 0.0:
                        c1d[(a, b, c)] = val

        tail3_to_id: Dict[Tuple[int, ...], int] = {}
        tail4_to_id: Dict[Tuple[int, ...], int] = {}

        def _get_id(mapping: Dict[Tuple[int, ...], int], key: Tuple[int, ...]) -> int:
            idx = mapping.get(key)
            if idx is None:
                idx = len(mapping)
                mapping[key] = idx
            return idx

        sq3_a, sq3_b, sq3_o, sq3_v = [], [], [], []
        sq4_a, sq4_b, sq4_o, sq4_v = [], [], [], []
        for i_a in range(j2):
            alpha = indices[i_a]
            nz_a = set(nz_p2[i_a])
            for i_b in range(i_a, j2):
                beta_in = indices[i_b]
                if sum(alpha) + sum(beta_in) < 3:
                    continue
                active_m = sorted(nz_a | set(nz_p2[i_b]))
                choices = []
                for m in active_m:
                    am, bm = alpha[m], beta_in[m]
                    opts = [
                        (cm, c1d[(am, bm, cm)])
                        for cm in range(abs(am - bm), am + bm + 1, 2)
                        if (am, bm, cm) in c1d
                    ]
                    choices.append(opts)
                mult = 1.0 if i_a == i_b else 2.0
                for combo in iter_product(*choices):
                    order_c = sum(cm for cm, _ in combo)
                    if order_c not in (3, 4):
                        continue
                    tup = [0] * m_dim
                    prod = mult
                    for m, (cm, val) in zip(active_m, combo):
                        tup[m] = cm
                        prod *= val
                    key = tuple(tup)
                    if order_c == 3:
                        tid = _get_id(tail3_to_id, key)
                        sq3_a.append(i_a)
                        sq3_b.append(i_b)
                        sq3_o.append(tid)
                        sq3_v.append(prod)
                    else:
                        tid = _get_id(tail4_to_id, key)
                        sq4_a.append(i_a)
                        sq4_b.append(i_b)
                        sq4_o.append(tid)
                        sq4_v.append(prod)

        cb3_a, cb3_b, cb3_g, cb3_v = [], [], [], []
        cb4_a, cb4_b, cb4_g, cb4_v = [], [], [], []
        for i_a in range(j2):
            alpha = indices[i_a]
            if sum(alpha) == 0:
                continue
            nz_a = set(nz_p2[i_a])
            for i_g in range(j2):
                gamma = indices[i_g]
                if sum(alpha) + sum(gamma) < 3:
                    continue
                active_m = sorted(nz_a | set(nz_p2[i_g]))
                choices = []
                for m in active_m:
                    am, gm = alpha[m], gamma[m]
                    opts = [
                        (bm, c1d[(am, bm, gm)])
                        for bm in range(abs(am - gm), am + gm + 1, 2)
                        if (am, bm, gm) in c1d
                    ]
                    choices.append(opts)
                for combo in iter_product(*choices):
                    order_b = sum(bm for bm, _ in combo)
                    if order_b not in (3, 4):
                        continue
                    tup = [0] * m_dim
                    prod = 1.0
                    for m, (bm, val) in zip(active_m, combo):
                        tup[m] = bm
                        prod *= val
                    key = tuple(tup)
                    if order_b == 3:
                        tid = tail3_to_id.get(key)
                        if tid is not None:
                            cb3_a.append(i_a)
                            cb3_b.append(tid)
                            cb3_g.append(i_g)
                            cb3_v.append(prod)
                    else:
                        tid = tail4_to_id.get(key)
                        if tid is not None:
                            cb4_a.append(i_a)
                            cb4_b.append(tid)
                            cb4_g.append(i_g)
                            cb4_v.append(prod)

        sq3 = (
            torch.tensor(sq3_a, dtype=torch.long),
            torch.tensor(sq3_b, dtype=torch.long),
            torch.tensor(sq3_o, dtype=torch.long),
            torch.tensor(sq3_v, dtype=torch.float32),
        )
        cb3 = (
            torch.tensor(cb3_a, dtype=torch.long),
            torch.tensor(cb3_b, dtype=torch.long),
            torch.tensor(cb3_g, dtype=torch.long),
            torch.tensor(cb3_v, dtype=torch.float32),
        )
        sq4 = (
            torch.tensor(sq4_a, dtype=torch.long),
            torch.tensor(sq4_b, dtype=torch.long),
            torch.tensor(sq4_o, dtype=torch.long),
            torch.tensor(sq4_v, dtype=torch.float32),
        )
        cb4 = (
            torch.tensor(cb4_a, dtype=torch.long),
            torch.tensor(cb4_b, dtype=torch.long),
            torch.tensor(cb4_g, dtype=torch.long),
            torch.tensor(cb4_v, dtype=torch.float32),
        )
        return sq3, cb3, len(tail3_to_id), sq4, cb4, len(tail4_to_id)

    def to(self, device: torch.device) -> "EnrichedCubicContraction":
        self.triple_p2.to(device)
        self.sq3 = tuple(t.to(device) for t in self.sq3)
        self.cb3 = tuple(t.to(device) for t in self.cb3)
        self.sq4 = tuple(t.to(device) for t in self.sq4)
        self.cb4 = tuple(t.to(device) for t in self.cb4)
        return self

    @staticmethod
    def _eval_tail_u2(
        u_modes: torch.Tensor,
        sq: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        n_tail: int,
        chunk_size: int = 2048,
    ) -> torch.Tensor:
        sq_a, sq_b, sq_o, sq_v = sq
        bs = u_modes.shape[0]
        tail_shape = u_modes.shape[2:]
        out = torch.zeros(
            (bs, n_tail, *tail_shape), dtype=u_modes.dtype, device=u_modes.device
        )
        if sq_a.numel() == 0:
            return out
        view_shape = (1, -1) + (1,) * (u_modes.ndim - 2)
        for start in range(0, sq_a.numel(), chunk_size):
            end = min(start + chunk_size, sq_a.numel())
            terms = (
                u_modes[:, sq_a[start:end]]
                * u_modes[:, sq_b[start:end]]
                * sq_v[start:end].view(view_shape).to(dtype=u_modes.dtype)
            )
            out.index_add_(1, sq_o[start:end], terms)
        return out

    @staticmethod
    def _contract_tail(
        u_modes: torch.Tensor,
        u2_tail: torch.Tensor,
        cb: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        chunk_size: int = 2048,
    ) -> torch.Tensor:
        cb_a, cb_b, cb_g, cb_v = cb
        out = torch.zeros_like(u_modes)
        if cb_a.numel() == 0:
            return out
        view_shape = (1, -1) + (1,) * (u_modes.ndim - 2)
        for start in range(0, cb_a.numel(), chunk_size):
            end = min(start + chunk_size, cb_a.numel())
            terms = (
                u_modes[:, cb_a[start:end]]
                * u2_tail[:, cb_b[start:end]]
                * cb_v[start:end].view(view_shape).to(dtype=u_modes.dtype)
            )
            out.index_add_(1, cb_g[start:end], terms)
        return out

    def eval_cubic(
        self, u_modes: torch.Tensor, q_order: int = 2, chunk_size: int = 2048
    ) -> torch.Tensor:
        """Evaluate enriched cubic projection C_{2, Q}(u) for Q in {2, 3, 4}."""
        if q_order not in (2, 3, 4):
            raise ValueError(f"q_order must be in {{2, 3, 4}}, got {q_order}.")
        u2_p2 = self.triple_p2.product(u_modes, u_modes, chunk_size=chunk_size)
        out = self.triple_p2.product(u_modes, u2_p2, chunk_size=chunk_size)
        if q_order >= 3:
            u2_3 = self._eval_tail_u2(u_modes, self.sq3, self.n_tail3, chunk_size=chunk_size)
            out = out + self._contract_tail(u_modes, u2_3, self.cb3, chunk_size=chunk_size)
        if q_order == 4:
            u2_4 = self._eval_tail_u2(u_modes, self.sq4, self.n_tail4, chunk_size=chunk_size)
            out = out + self._contract_tail(u_modes, u2_4, self.cb4, chunk_size=chunk_size)
        return out

    def closure_indicator_dp(
        self, u_modes: torch.Tensor, q_order: int = 2, chunk_size: int = 2048
    ) -> torch.Tensor:
        """Compute exact D_{2, Q}(u) = 0.25 ||(I - Pi_{M, Q})(u^2)||_{L^2(P)}^2 per point."""
        if q_order not in (2, 3, 4):
            raise ValueError(f"q_order must be in {{2, 3, 4}}, got {q_order}.")
        if q_order == 4:
            return torch.zeros(
                (u_modes.shape[0], *u_modes.shape[2:]),
                dtype=u_modes.dtype,
                device=u_modes.device,
            )
        u2_4 = self._eval_tail_u2(u_modes, self.sq4, self.n_tail4, chunk_size=chunk_size)
        tail_energy = (u2_4 ** 2).sum(dim=1)
        if q_order == 2:
            u2_3 = self._eval_tail_u2(u_modes, self.sq3, self.n_tail3, chunk_size=chunk_size)
            tail_energy = tail_energy + (u2_3 ** 2).sum(dim=1)
        return 0.25 * tail_energy

    def select_q_order(self, u_modes: torch.Tensor, tol_dp: float = 1.0e-5) -> int:
        """Gate intermediate contraction order Q in {2, 3, 4} via D_{2, Q}(u) <= tol_dp."""
        with torch.no_grad():
            d2 = float(self.closure_indicator_dp(u_modes, q_order=2).mean().item())
            if d2 <= tol_dp:
                return 2
            d3 = float(self.closure_indicator_dp(u_modes, q_order=3).mean().item())
            if d3 <= tol_dp:
                return 3
            return 4
