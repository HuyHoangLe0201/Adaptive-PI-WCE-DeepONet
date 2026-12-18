"""Transport-Aligned & Mass-Conserving Separable PI-WCE-DeepONet (Paper B)."""

from __future__ import annotations

import math
from typing import Dict, Sequence

import torch
import torch.nn as nn


class ModifiedMLP(nn.Module):
    """Input-gated Modified MLP for gradient-pathology mitigation."""

    def __init__(
        self,
        in_dim: int,
        hidden_dims: Sequence[int],
        out_dim: int,
        activation: str = "tanh",
    ) -> None:
        super().__init__()
        act_l = activation.lower()
        if act_l == "tanh":
            self.act: nn.Module = nn.Tanh()
        elif act_l == "silu":
            self.act = nn.SiLU()
        elif act_l == "gelu":
            self.act = nn.GELU()
        else:
            raise ValueError(f"Unsupported activation: {activation}")

        if not hidden_dims:
            self.u_proj = None
            self.v_proj = None
            self.hidden = nn.ModuleList()
            self.out_layer = nn.Linear(in_dim, out_dim)
            return

        w0 = hidden_dims[0]
        self.u_proj = nn.Linear(in_dim, w0)
        self.v_proj = nn.Linear(in_dim, w0)
        self.hidden = nn.ModuleList()
        prev = in_dim
        for h in hidden_dims:
            self.hidden.append(nn.Linear(prev, h))
            prev = h
        self.out_layer = nn.Linear(prev, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.u_proj is None or self.v_proj is None:
            return self.out_layer(x)
        u = self.act(self.u_proj(x))
        v = self.act(self.v_proj(x))
        h = x
        for layer in self.hidden:
            g = self.act(layer(h))
            h = (1.0 - g) * u + g * v if g.shape[-1] == u.shape[-1] else g
        return self.out_layer(h)


def trigonometric_periodic_interp(
    u0_sensors: torch.Tensor,
    x_eval: torch.Tensor,
    domain_length: float = 1.0,
) -> torch.Tensor:
    """Evaluate exact periodic trigonometric interpolant I_{N_s}[u_0](x) on arbitrary x."""
    n_s = u0_sensors.shape[-1]
    u_hat = torch.fft.rfft(u0_sensors, dim=-1) / n_s
    k_max = n_s // 2
    ks = torch.arange(k_max + 1, device=x_eval.device, dtype=u0_sensors.dtype)
    weights = torch.full((k_max + 1,), 2.0, device=x_eval.device, dtype=u0_sensors.dtype)
    weights[0] = 1.0
    if n_s % 2 == 0:
        weights[-1] = 1.0

    angles = (2.0 * math.pi / domain_length) * ks.view(1, -1) * x_eval.reshape(-1, 1)
    cos_b = torch.cos(angles)
    sin_b = torch.sin(angles)
    c_re = u_hat.real * weights.unsqueeze(0)
    c_im = u_hat.imag * weights.unsqueeze(0)
    return torch.matmul(c_re, cos_b.t()) - torch.matmul(c_im, sin_b.t())


class TransportAlignedPIWCEDeepONet(nn.Module):
    """Three-tier separable DeepONet with co-moving frame chi(x,t;a) and mass conservation.

    When shift_t (B, N_t) is supplied, spatial trunk features are evaluated on the
    co-moving coordinate chi_{b, i, k} = x_i - s_b(t_k) using C^infty periodic Fourier
    encodings. Setting exact_mass_conservation=True subtracts the uniform spatial mean
    of the mode-0 increment so integral_Omega hat_u_0(x, t) dx == integral_Omega I[u_0](x) dx.
    """

    def __init__(
        self,
        branch_sensors: int,
        param_dim: int,
        chaos_feat_dim: int,
        branch_hidden_dims: Sequence[int] = (128, 128),
        trunk_hidden_dims: Sequence[int] = (128, 128),
        chaos_embed_dims: Sequence[int] = (64, 64),
        latent_dim_r: int = 128,
        mean_latent_dim_r: int = 64,
        order1_latent_dim_r: int = 64,
        activation: str = "tanh",
        num_fourier_x: int = 6,
        num_fourier_t: int = 5,
        domain_length: float = 1.0,
        max_wce_modes: int = 512,
        exact_mass_conservation: bool = True,
    ) -> None:
        super().__init__()
        self.domain_length = domain_length
        self.num_fourier_x = num_fourier_x
        self.num_fourier_t = num_fourier_t
        self.exact_mass_conservation = exact_mass_conservation

        x_in_dim = 2 * num_fourier_x
        t_in_dim = 1 + 2 * num_fourier_t
        in_branch = branch_sensors + param_dim

        # Tier 0 (Mean)
        self.mean_branch_net = ModifiedMLP(in_branch, branch_hidden_dims, mean_latent_dim_r, activation)
        self.mean_trunk_x_net = ModifiedMLP(x_in_dim, trunk_hidden_dims, mean_latent_dim_r, activation)
        self.mean_trunk_t_net = ModifiedMLP(t_in_dim, trunk_hidden_dims, mean_latent_dim_r, activation)

        # Tier 1 (Order-1 Gaussian shell)
        self.order1_branch_net = ModifiedMLP(in_branch, branch_hidden_dims, order1_latent_dim_r, activation)
        self.order1_trunk_x_net = ModifiedMLP(x_in_dim, trunk_hidden_dims, order1_latent_dim_r, activation)
        self.order1_trunk_t_net = ModifiedMLP(t_in_dim, trunk_hidden_dims, order1_latent_dim_r, activation)
        self.order1_chaos_head = ModifiedMLP(chaos_feat_dim, chaos_embed_dims, order1_latent_dim_r, activation)
        o1_tbl = torch.empty(max_wce_modes, order1_latent_dim_r)
        nn.init.orthogonal_(o1_tbl, gain=0.8)
        self.order1_mode_embed = nn.Parameter(o1_tbl)

        # Tier 2+ (Higher chaos orders)
        self.branch_net = ModifiedMLP(in_branch, branch_hidden_dims, latent_dim_r, activation)
        self.trunk_x_net = ModifiedMLP(x_in_dim, trunk_hidden_dims, latent_dim_r, activation)
        self.trunk_t_net = ModifiedMLP(t_in_dim, trunk_hidden_dims, latent_dim_r, activation)
        self.chaos_head = ModifiedMLP(chaos_feat_dim, chaos_embed_dims, latent_dim_r, activation)
        hi_tbl = torch.empty(max_wce_modes, latent_dim_r)
        nn.init.orthogonal_(hi_tbl, gain=0.8)
        self.mode_embed = nn.Parameter(hi_tbl)

    def _embed_x(self, chi: torch.Tensor) -> torch.Tensor:
        """Periodic Fourier embedding for chi of arbitrary shape (...)."""
        base = 2.0 * math.pi / self.domain_length
        feats = []
        for k in range(1, self.num_fourier_x + 1):
            ang = base * k * chi
            feats.append(torch.cos(ang))
            feats.append(torch.sin(ang))
        return torch.stack(feats, dim=-1)

    def _embed_t(self, t_grid: torch.Tensor) -> torch.Tensor:
        feats = [t_grid]
        for k in range(1, self.num_fourier_t + 1):
            ang = math.pi * k * t_grid
            feats.append(torch.cos(ang))
            feats.append(torch.sin(ang))
        return torch.stack(feats, dim=-1)

    def forward(
        self,
        u0_sensors: torch.Tensor,
        theta: torch.Tensor,
        x_grid: torch.Tensor,
        t_grid: torch.Tensor,
        chaos_features: torch.Tensor,
        chaos_orders: torch.Tensor,
        noise_amp: torch.Tensor,
        shift_t: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        """Evaluate lifted modal fields hat_u of shape (B, J, N_x, N_t)."""
        bs = u0_sensors.shape[0]
        j_tot = chaos_features.shape[0]
        n_x = x_grid.numel()
        n_t = t_grid.numel()

        hi_mask = chaos_orders >= 2
        has_hi = int(hi_mask.sum().item()) > 0

        branch_in = torch.cat([u0_sensors, theta], dim=-1)
        b0 = self.mean_branch_net(branch_in)
        b1 = self.order1_branch_net(branch_in)
        b_hi = self.branch_net(branch_in) if has_hi else None

        t_emb = self._embed_t(t_grid)
        tt0 = self.mean_trunk_t_net(t_emb)
        tt1 = self.order1_trunk_t_net(t_emb)
        tt_hi = self.trunk_t_net(t_emb) if has_hi else None

        if shift_t is None:
            x_emb = self._embed_x(x_grid)  # (N_x, D_x)
            tx0 = self.mean_trunk_x_net(x_emb)
            tx1 = self.order1_trunk_x_net(x_emb)
            tilde_u0 = torch.einsum("br,xr,tr->bxt", b0, tx0, tt0)
            u1_raw = torch.einsum(
                "br,jr,xr,tr->bjxt",
                b1,
                self.order1_chaos_head(chaos_features[chaos_orders == 1])
                + self.order1_mode_embed[: int((chaos_orders == 1).sum())],
                tx1,
                tt1,
            )
            if has_hi:
                tx_hi = self.trunk_x_net(x_emb)
                hi_c = self.chaos_head(chaos_features[hi_mask]) + self.mode_embed[: int(hi_mask.sum())]
                u_hi_raw = torch.einsum("br,jr,xr,tr->bjxt", b_hi, hi_c, tx_hi, tt_hi)
            else:
                u_hi_raw = None
        else:
            # Co-moving coordinate chi_{b, i, k} = x_i - s_b(t_k)
            chi = x_grid.view(1, n_x, 1) - shift_t.view(bs, 1, n_t)  # (B, N_x, N_t)
            x_emb = self._embed_x(chi)  # (B, N_x, N_t, D_x)
            tx0 = self.mean_trunk_x_net(x_emb)  # (B, N_x, N_t, r0)
            tx1 = self.order1_trunk_x_net(x_emb)  # (B, N_x, N_t, r1)
            tilde_u0 = torch.einsum("br,bxtr,tr->bxt", b0, tx0, tt0)
            o1_mask = chaos_orders == 1
            o1_c = self.order1_chaos_head(chaos_features[o1_mask]) + self.order1_mode_embed[: int(o1_mask.sum())]
            u1_raw = torch.einsum("br,jr,bxtr,tr->bjxt", b1, o1_c, tx1, tt1)
            if has_hi:
                tx_hi = self.trunk_x_net(x_emb)  # (B, N_x, N_t, r)
                hi_c = self.chaos_head(chaos_features[hi_mask]) + self.mode_embed[: int(hi_mask.sum())]
                u_hi_raw = torch.einsum("br,jr,bxtr,tr->bjxt", b_hi, hi_c, tx_hi, tt_hi)
            else:
                u_hi_raw = None

        if self.exact_mass_conservation:
            tilde_u0 = tilde_u0 - tilde_u0.mean(dim=1, keepdim=True)

        ic_lift = trigonometric_periodic_interp(u0_sensors, x_grid, domain_length=self.domain_length)
        t_view = t_grid.view(1, 1, n_t)
        u0_hat = (ic_lift.unsqueeze(-1) + t_view * tilde_u0).unsqueeze(1)  # (B, 1, N_x, N_t)

        sig_v = noise_amp.view(bs, 1, 1, 1)
        t_v = t_grid.view(1, 1, 1, n_t)
        u1_hat = (t_v * sig_v) * u1_raw

        # Reassemble in canonical MultiIndexSet order
        u_out = torch.zeros((bs, j_tot, n_x, n_t), device=u0_sensors.device, dtype=u0_sensors.dtype)
        u_out[:, :1] = u0_hat
        u_out[:, chaos_orders == 1] = u1_hat
        if has_hi and u_hi_raw is not None:
            u_out[:, hi_mask] = (t_v * (sig_v ** 2)) * u_hi_raw
        return {"u": u_out, "tilde_u0": tilde_u0}
