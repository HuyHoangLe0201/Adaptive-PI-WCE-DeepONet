"""Physics-informed Allen-Cahn WCE propagator loss supporting P=1 and P=2."""

from __future__ import annotations

from typing import Dict

import torch

from src.training.burgers_energy_loss import _causal_time_weights
from src.wce.enriched_cubic import EnrichedCubicContraction
from src.wce.multi_index import MultiIndexSet
from src.wce.spacetime_basis import eval_spacetime_basis
from src.wce.wick_hermite import WickTripleProduct


def compute_allencahn_wce_loss(
    u: torch.Tensor,
    u_t: torch.Tensor,
    u_xx: torch.Tensor,
    u0_col: torch.Tensor,
    eps: torch.Tensor,
    sigma: torch.Tensor,
    x_grid: torch.Tensor,
    t_grid: torch.Tensor,
    index_set: MultiIndexSet,
    triple_product: WickTripleProduct | None = None,
    num_modes_kx: int = 3,
    num_modes_kt: int = 5,
    active_order: int = 2,
    lambda_ic: float = 10.0,
    domain_length: float = 1.0,
    t_max: float = 1.0,
    parseval_loss: bool = True,
    causal_eps: float = 1.0,
    order0_weight: float = 10.0,
    order1_weight: float = 2.0,
    order2_weight: float = 1.0,
    use_triangular_stopgrad: bool = True,
    enriched_cubic: EnrichedCubicContraction | None = None,
    closure_q_order: int = 2,
    triple_chunk_size: int = 4096,
) -> Dict[str, torch.Tensor]:
    """Compute label-free physics-informed WCE loss for 1D Stochastic Allen-Cahn."""
    device = u.device
    j_act = u.shape[1]
    orders_act = index_set.orders[:j_act].to(device)
    has_order2 = int((orders_act >= 2).sum().item()) > 0

    # 1. Cubic nonlinearity (u^3)_gamma
    if not has_order2:
        u0 = u[:, :1]
        u1 = u[:, 1:]
        if use_triangular_stopgrad and j_act > 1:
            var1_d = (u1.detach() ** 2).sum(dim=1, keepdim=True)
            u3_0 = u0 ** 3 + 3.0 * u0 * var1_d
            u3_1 = 3.0 * (u0.detach() ** 2) * u1
        else:
            var1 = (u1 ** 2).sum(dim=1, keepdim=True)
            u3_0 = u0 ** 3 + 3.0 * u0 * var1
            u3_1 = 3.0 * (u0 ** 2) * u1
        u3 = torch.cat([u3_0, u3_1], dim=1) if j_act > 1 else u3_0
    elif enriched_cubic is not None and closure_q_order >= 3:
        if use_triangular_stopgrad:
            u0 = u[:, :1]
            u0_d = u0.detach()
            u_det0 = torch.cat([u0_d, u[:, 1:]], dim=1)
            u3_det0 = enriched_cubic.eval_cubic(u_det0, q_order=closure_q_order)
            var_hi = (u[:, 1:].detach() ** 2).sum(dim=1, keepdim=True)
            u3_0 = u3_det0[:, :1].detach() + (u0 ** 3 - u0_d ** 3) + 3.0 * (u0 - u0_d) * var_hi
            u3 = torch.cat([u3_0, u3_det0[:, 1:]], dim=1)
        else:
            u3 = enriched_cubic.eval_cubic(u, q_order=closure_q_order)
    else:
        if triple_product is None:
            triple_product = WickTripleProduct(index_set).to(device)
        if use_triangular_stopgrad:
            u0 = u[:, :1]
            u0_d = u0.detach()
            u_det0 = torch.cat([u0_d, u[:, 1:]], dim=1)
            u2_det0 = triple_product.product(
                u_det0, u_det0, active_modes_end=j_act, chunk_size=triple_chunk_size
            )
            u3_det0 = triple_product.product(
                u_det0, u2_det0, active_modes_end=j_act, chunk_size=triple_chunk_size
            )
            var_hi = (u[:, 1:].detach() ** 2).sum(dim=1, keepdim=True)
            u3_0 = u3_det0[:, :1].detach() + (u0 ** 3 - u0_d ** 3) + 3.0 * (u0 - u0_d) * var_hi
            u3 = torch.cat([u3_0, u3_det0[:, 1:]], dim=1)
        else:
            u2 = triple_product.product(u, u, active_modes_end=j_act, chunk_size=triple_chunk_size)
            u3 = triple_product.product(u, u2, active_modes_end=j_act, chunk_size=triple_chunk_size)

    # 2. Space-time Ito multiplicative noise forcing
    forcing = torch.zeros_like(u)
    if index_set.coupling_target.numel() > 0:
        mask = index_set.coupling_target < j_act
        if mask.any():
            psi = eval_spacetime_basis(
                x_grid,
                t_grid,
                num_modes_kx=num_modes_kx,
                num_modes_kt=num_modes_kt,
                domain_length=domain_length,
                t_max=t_max,
            )
            tgt = index_set.coupling_target[mask].to(device)
            src = index_set.coupling_source[mask].to(device)
            mode = index_set.coupling_mode[mask].to(device)
            weight = index_set.coupling_weight[mask].to(device)
            u_src = u[:, src].detach() if use_triangular_stopgrad else u[:, src]
            terms = u_src * (weight.view(1, -1, 1, 1) * psi[mode].unsqueeze(0))
            forcing.index_add_(1, tgt, terms)
            forcing = forcing * sigma.view(-1, 1, 1, 1)

    eps2_exp = (eps ** 2).view(-1, 1, 1, 1)
    residual = u_t - eps2_exp * u_xx - u + u3 - forcing
    sigma_scale = torch.pow(
        sigma.view(-1, 1), orders_act.float().view(1, -1)
    ).view(-1, j_act, 1, 1)
    r2 = (residual / sigma_scale.clamp_min(1.0e-6)).pow(2)

    if parseval_loss and j_act > 1:
        mode_weights = torch.ones(j_act, device=device, dtype=u.dtype)
        mode_weights[orders_act == 0] = order0_weight
        mode_weights[orders_act == 1] = order1_weight
        mode_weights[orders_act >= 2] = order2_weight
        per_t = (r2.mean(dim=(0, 2)) * mode_weights.view(j_act, 1)).sum(dim=0)
        if causal_eps > 0.0 and per_t.numel() > 1:
            loss_pde = (per_t * _causal_time_weights(per_t, causal_eps)).mean()
        else:
            loss_pde = per_t.mean()
    else:
        if causal_eps > 0.0 and r2.shape[-1] > 1:
            per_t_det = r2.mean(dim=(0, 1, 2))
            r2 = r2 * _causal_time_weights(per_t_det, causal_eps).view(1, 1, 1, -1)
        p_weights = {0: order0_weight, 1: order1_weight}
        losses = []
        for p in range(active_order + 1):
            p_mask = orders_act == p
            if p_mask.any():
                losses.append(p_weights.get(p, order2_weight) * r2[:, p_mask].mean())
        loss_pde = sum(losses) / len(losses)

    loss_ic = ((u[:, 0, :, 0] - u0_col) ** 2).mean()
    total = loss_pde + lambda_ic * loss_ic
    return {"total": total, "pde": loss_pde, "ic": loss_ic, "residual": residual.detach()}
