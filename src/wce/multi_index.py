"""Multi-index set J_{K,P} and Ito Wiener-Chaos coupling structures."""

from __future__ import annotations

from itertools import combinations_with_replacement
from typing import Dict, List, Tuple

import torch


class MultiIndexSet:
    """Truncated multi-index set J_{K, P} = {alpha in N_0^K : |alpha| <= P}."""

    def __init__(self, num_modes_k: int, max_order_p: int) -> None:
        self.k = num_modes_k
        self.p = max_order_p
        self.indices: List[Tuple[int, ...]] = self._generate_indices()
        self.num_indices: int = len(self.indices)
        self.index_to_id: Dict[Tuple[int, ...], int] = {
            alpha: i for i, alpha in enumerate(self.indices)
        }
        self.orders: torch.Tensor = torch.tensor(
            [sum(alpha) for alpha in self.indices], dtype=torch.long
        )
        self.alpha_tensor: torch.Tensor = torch.tensor(
            self.indices, dtype=torch.long
        )
        self.order_end: Dict[int, int] = {}
        for order in range(self.p + 1):
            self.order_end[order] = int((self.orders <= order).sum().item())

        coupling_rows: List[Tuple[int, int, int, float]] = []
        for idx, alpha in enumerate(self.indices):
            for m in range(self.k):
                if alpha[m] >= 1:
                    prev = list(alpha)
                    prev[m] -= 1
                    prev_id = self.index_to_id[tuple(prev)]
                    coupling_rows.append((idx, m, prev_id, float(alpha[m]) ** 0.5))

        if coupling_rows:
            self.coupling_target = torch.tensor([r[0] for r in coupling_rows], dtype=torch.long)
            self.coupling_mode = torch.tensor([r[1] for r in coupling_rows], dtype=torch.long)
            self.coupling_source = torch.tensor([r[2] for r in coupling_rows], dtype=torch.long)
            self.coupling_weight = torch.tensor([r[3] for r in coupling_rows], dtype=torch.float32)
        else:
            self.coupling_target = torch.empty(0, dtype=torch.long)
            self.coupling_mode = torch.empty(0, dtype=torch.long)
            self.coupling_source = torch.empty(0, dtype=torch.long)
            self.coupling_weight = torch.empty(0, dtype=torch.float32)

    def _generate_indices(self) -> List[Tuple[int, ...]]:
        result: List[Tuple[int, ...]] = []
        for order in range(self.p + 1):
            level: List[Tuple[int, ...]] = []
            for comb in combinations_with_replacement(range(self.k), order):
                alpha = [0] * self.k
                for pos in comb:
                    alpha[pos] += 1
                level.append(tuple(alpha))
            level.sort(reverse=True)
            result.extend(level)
        return result

    def features(self, device: torch.device | None = None) -> torch.Tensor:
        """Return normalized feature tensor of shape (J, K + 2) for chaos conditioning."""
        alpha_f = self.alpha_tensor.float() / max(self.p, 1)
        order_f = (self.orders.float() / max(self.p, 1)).unsqueeze(-1)
        l2_f = (self.alpha_tensor.float() ** 2).sum(dim=-1, keepdim=True) / max(self.p ** 2, 1)
        feats = torch.cat([alpha_f, order_f, l2_f], dim=-1)
        return feats.to(device) if device is not None else feats
