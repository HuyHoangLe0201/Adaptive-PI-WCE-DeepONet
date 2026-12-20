"""2D periodic stochastic viscous Burgers SPDE: Classical WCE, Ito MC, and Separable PI-WCE-DeepONet.

SPDE on T_1^2:
    du/dt + d_x(0.5 u^2) + d_y(0.5 u^2) = nu * (d_xx u + d_yy u) + sigma * u * dW(t, x, y)

Directly tests Proposition 1 in d = 2 dimensions, where the linearized order-1
compressive energy pump rate is (-div F'(u_0))_+ = (-(d_x u_0 + d_y u_0))_+.
"""

from __future__ import annotations

import math
from typing import Dict, Sequence

import torch
import torch.nn as nn

from src.models.transport_aligned_deeponet import ModifiedMLP
from src.training.burgers_energy_loss import (
    compute_compressive_peclet_gate,
    compute_ic_viscous_peclet_gate,
)
from src.wce.multi_index import MultiIndexSet


def eval_2d_spatial_basis(
    x_grid: torch.Tensor,
    y_grid: torch.Tensor,
    kx: int = 3,
    domain_length: float = 1.0,
) -> torch.Tensor:
    """Evaluate Kx orthonormal 2D periodic spatial noise modes on (Nx, Ny), returning (Kx, Nx, Ny)."""
    if kx not in (1, 2, 3, 4, 5):
        raise ValueError(f"Unsupported 2D Kx={kx}; expected 1..5")
    xx, yy = torch.meshgrid(x_grid, y_grid, indexing="ij")
    inv_l = 1.0 / domain_length
    s2 = math.sqrt(2.0) * inv_l
    two_pi = 2.0 * math.pi / domain_length
    modes = [torch.full_like(xx, inv_l)]
    if kx >= 2:
        modes.append(s2 * torch.cos(two_pi * xx))
    if kx >= 3:
        modes.append(s2 * torch.cos(two_pi * yy))
    if kx >= 4:
        modes.append(s2 * torch.sin(two_pi * xx))
    if kx >= 5:
        modes.append(s2 * torch.sin(two_pi * yy))
    return torch.stack(modes[:kx], dim=0)


def eval_2d_spacetime_basis(
    x_grid: torch.Tensor,
    y_grid: torch.Tensor,
    t_grid: torch.Tensor,
    kx: int = 3,
    kt: int = 3,
    domain_length: float = 1.0,
    t_max: float = 1.0,
) -> torch.Tensor:
    """Return tensor-product space-time noise basis psi[m, nx, ny, nt] with m = ix*kt + it."""
    e_xy = eval_2d_spatial_basis(x_grid, y_grid, kx=kx, domain_length=domain_length)  # (Kx, Nx, Ny)
    t_modes = [torch.full_like(t_grid, 1.0 / math.sqrt(t_max))]
    for ell in range(2, kt + 1):
        t_modes.append(math.sqrt(2.0 / t_max) * torch.cos((ell - 1) * math.pi * t_grid / t_max))
    e_t = torch.stack(t_modes, dim=0)  # (Kt, Nt)
    psi = e_xy[:, None, :, :, None] * e_t[None, :, None, None, :]  # (Kx, Kt, Nx, Ny, Nt)
    return psi.reshape(kx * kt, x_grid.numel(), y_grid.numel(), t_grid.numel())


def sample_2d_burgers_ics(
    n_samples: int,
    x_grid: torch.Tensor,
    y_grid: torch.Tensor,
    generator: torch.Generator | None = None,
    c0_range: tuple[float, float] = (0.70, 1.10),
    amp_xy: float = 0.28,
    amp_diag: float = 0.22,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample smooth periodic 2D ICs with active diagonal compressive fronts.

    Returns:
        u0: (n_samples, Nx, Ny)
        coeffs: (n_samples, 6) containing [c0, a1, a2, a3, a4, a5]
    """
    nx = x_grid.numel()
    ny = y_grid.numel()
    device = x_grid.device
    dtype = x_grid.dtype

    def _u(lo: float, hi: float) -> torch.Tensor:
        r = torch.rand(n_samples, generator=generator, dtype=dtype).to(device)
        return lo + (hi - lo) * r

    c0 = _u(c0_range[0], c0_range[1])
    a1 = _u(-amp_xy, amp_xy)
    a2 = _u(-amp_xy, amp_xy)
    a3 = _u(-amp_xy, amp_xy)
    a4 = _u(-amp_xy, amp_xy)
    a5 = _u(-amp_diag, amp_diag)
    coeffs = torch.stack([c0, a1, a2, a3, a4, a5], dim=-1)

    xx, yy = torch.meshgrid(x_grid, y_grid, indexing="ij")
    tp = 2.0 * math.pi
    u0 = (
        c0[:, None, None]
        + a1[:, None, None] * torch.cos(tp * xx)[None]
        + a2[:, None, None] * torch.sin(tp * xx)[None]
        + a3[:, None, None] * torch.cos(tp * yy)[None]
        + a4[:, None, None] * torch.sin(tp * yy)[None]
        + a5[:, None, None] * torch.cos(tp * (xx + yy))[None]
    )
    assert u0.shape == (n_samples, nx, ny)
    return u0, coeffs


def _make_2d_spectral_ops(
    nx: int,
    ny: int,
    device: torch.device,
    dtype: torch.dtype,
    domain_length: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (ikx, iky, k2, dealias_mask) for rfft2 on an (Nx, Ny) periodic grid."""
    fx = torch.fft.fftfreq(nx, d=domain_length / nx, device=device, dtype=dtype)
    fy = torch.fft.rfftfreq(ny, d=domain_length / ny, device=device, dtype=dtype)
    kx_m, ky_m = torch.meshgrid(fx, fy, indexing="ij")
    wx = 2.0 * math.pi * kx_m
    wy = 2.0 * math.pi * ky_m
    ikx = 1j * wx
    iky = 1j * wy
    k2 = wx ** 2 + wy ** 2
    cx = (nx // 3)
    cy = (ny // 3)
    mx = torch.fft.fftfreq(nx, d=1.0 / nx, device=device).abs() <= cx
    my = torch.fft.rfftfreq(ny, d=1.0 / ny, device=device).abs() <= cy
    dealias = (mx[:, None] & my[None, :]).to(dtype)
    return ikx, iky, k2, dealias


def spectral_derivatives_2d(
    u: torch.Tensor,
    t_grid: torch.Tensor,
    domain_length: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """Compute u_t (2nd-order FD) and u_x, u_y, lap_u (exact 2D FFT) for (B, J, Nx, Ny, Nt)."""
    bs, j_m, nx, ny, nt = u.shape
    ikx, iky, k2, _ = _make_2d_spectral_ops(nx, ny, u.device, u.dtype, domain_length)
    u_perm = u.permute(0, 1, 4, 2, 3)  # (B, J, Nt, Nx, Ny)
    u_hat = torch.fft.rfft2(u_perm, dim=(-2, -1))
    u_x = torch.fft.irfft2(ikx * u_hat, s=(nx, ny), dim=(-2, -1)).permute(0, 1, 3, 4, 2)
    u_y = torch.fft.irfft2(iky * u_hat, s=(nx, ny), dim=(-2, -1)).permute(0, 1, 3, 4, 2)
    lap_u = torch.fft.irfft2(-k2 * u_hat, s=(nx, ny), dim=(-2, -1)).permute(0, 1, 3, 4, 2)

    dt_step = float((t_grid[1] - t_grid[0]).item())
    u_t = torch.zeros_like(u)
    if nt >= 3:
        u_t[..., 1:-1] = (u[..., 2:] - u[..., :-2]) / (2.0 * dt_step)
        u_t[..., 0] = (-3.0 * u[..., 0] + 4.0 * u[..., 1] - u[..., 2]) / (2.0 * dt_step)
        u_t[..., -1] = (3.0 * u[..., -1] - 4.0 * u[..., -2] + u[..., -3]) / (2.0 * dt_step)
    elif nt == 2:
        diff = (u[..., 1] - u[..., 0]) / dt_step
        u_t[..., 0] = diff
        u_t[..., 1] = diff
    return {"u_x": u_x, "u_y": u_y, "lap_u": lap_u, "u_t": u_t}


def solve_classical_wce_burgers_2d(
    u0_batch: torch.Tensor,
    nu: float,
    sigma: float,
    kx: int = 3,
    kt: int = 3,
    dt: float = 5.0e-3,
    t_max: float = 1.0,
    t_record: torch.Tensor | None = None,
    domain_length: float = 1.0,
) -> torch.Tensor:
    """2/3-dealiased Heun + exact spectral diffusion Classical WCE solver for 2D Burgers (P=1).

    Returns shape (B, J, Nx, Ny, Nt_rec) where J = 1 + kx * kt.
    """
    bs, nx, ny = u0_batch.shape
    device, dtype = u0_batch.device, u0_batch.dtype
    idx_set = MultiIndexSet(num_modes_k=kx * kt, max_order_p=1)
    j_modes = idx_set.num_indices
    n_steps = int(round(t_max / dt))

    x_grid = torch.linspace(0.0, domain_length, nx + 1, device=device, dtype=dtype)[:-1]
    y_grid = torch.linspace(0.0, domain_length, ny + 1, device=device, dtype=dtype)[:-1]
    t_all = torch.linspace(0.0, t_max, n_steps + 1, device=device, dtype=dtype)
    psi_all = eval_2d_spacetime_basis(x_grid, y_grid, t_all, kx=kx, kt=kt, domain_length=domain_length, t_max=t_max)

    ikx, iky, k2, dealias = _make_2d_spectral_ops(nx, ny, device, dtype, domain_length)
    exp_full = torch.exp(-nu * k2 * dt)
    div_op = ikx + iky

    def _conv_p1(u_s: torch.Tensor) -> torch.Tensor:
        # Compute -d_x(0.5 u^2) - d_y(0.5 u^2) projected to P=1:
        # mode 0: -div(0.5 * (u_0^2 + sum_{m>=1} u_m^2))
        # mode m: -div(u_0 * u_m)
        u0 = u_s[:, :1]
        u1 = u_s[:, 1:]
        f0 = 0.5 * (u0 ** 2 + (u1 ** 2).sum(dim=1, keepdim=True))
        f1 = u0 * u1
        flux = torch.cat([f0, f1], dim=1)
        f_hat = torch.fft.rfft2(flux, dim=(-2, -1)) * dealias
        return -torch.fft.irfft2(div_op * f_hat, s=(nx, ny), dim=(-2, -1))

    u = torch.zeros((bs, j_modes, nx, ny), device=device, dtype=dtype)
    u[:, 0] = u0_batch

    rec_map: Dict[int, list[int]] = {}
    u_rec: torch.Tensor | None = None
    if t_record is not None:
        u_rec = torch.zeros((bs, j_modes, nx, ny, int(t_record.numel())), device=device, dtype=dtype)
        for oi, tv in enumerate(t_record.detach().cpu().tolist()):
            rec_map.setdefault(int(round(float(tv) / dt)), []).append(oi)
        for oi in rec_map.get(0, []):
            u_rec[..., oi] = u

    for step in range(n_steps):
        psi0 = psi_all[..., step].unsqueeze(0)  # (1, J-1, Nx, Ny)
        psi1 = psi_all[..., step + 1].unsqueeze(0)

        k1 = _conv_p1(u)
        k1[:, 1:] = k1[:, 1:] + sigma * u[:, :1] * psi0

        u_stage = torch.fft.irfft2(torch.fft.rfft2(u + dt * k1, dim=(-2, -1)) * exp_full, s=(nx, ny), dim=(-2, -1))
        k2_rhs = _conv_p1(u_stage)
        k2_rhs[:, 1:] = k2_rhs[:, 1:] + sigma * u_stage[:, :1] * psi1

        u_diff = torch.fft.irfft2(torch.fft.rfft2(u + 0.5 * dt * k1, dim=(-2, -1)) * exp_full, s=(nx, ny), dim=(-2, -1))
        u = u_diff + 0.5 * dt * k2_rhs

        if u_rec is not None:
            for oi in rec_map.get(step + 1, []):
                u_rec[..., oi] = u

    return u_rec if u_rec is not None else u


def solve_mc_burgers_2d(
    u0: torch.Tensor,
    nu: float,
    sigma: float,
    n_mc: int = 256,
    kx: int = 3,
    dt: float = 5.0e-3,
    t_max: float = 1.0,
    seed: int = 42,
    t_record: torch.Tensor | None = None,
    batch_chunk: int = 64,
    domain_length: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """Vectorized 2/3-dealiased pseudo-spectral Heun + exact log-normal Ito MC for 2D Burgers."""
    device, dtype = u0.device, u0.dtype
    nx, ny = u0.shape
    n_steps = int(round(t_max / dt))
    if t_record is None:
        t_record = torch.tensor([t_max], device=device, dtype=dtype)
    nt_rec = int(t_record.numel())

    x_grid = torch.linspace(0.0, domain_length, nx + 1, device=device, dtype=dtype)[:-1]
    y_grid = torch.linspace(0.0, domain_length, ny + 1, device=device, dtype=dtype)[:-1]
    e_xy = eval_2d_spatial_basis(x_grid, y_grid, kx=kx, domain_length=domain_length)  # (Kx, Nx, Ny)
    var_rate = (e_xy ** 2).sum(dim=0)  # (Nx, Ny)
    ito_drift = -0.5 * (sigma ** 2) * var_rate * dt
    sqrt_dt = math.sqrt(dt)

    ikx, iky, k2, dealias = _make_2d_spectral_ops(nx, ny, device, dtype, domain_length)
    exp_full = torch.exp(-nu * k2 * dt)
    div_op = ikx + iky

    rec_map: Dict[int, list[int]] = {}
    for oi, tv in enumerate(t_record.detach().cpu().tolist()):
        rec_map.setdefault(int(round(float(tv) / dt)), []).append(oi)

    def _conv(u_s: torch.Tensor) -> torch.Tensor:
        f_hat = torch.fft.rfft2(0.5 * (u_s ** 2), dim=(-2, -1)) * dealias
        return -torch.fft.irfft2(div_op * f_hat, s=(nx, ny), dim=(-2, -1))

    sum_u = torch.zeros((nx, ny, nt_rec), device=device, dtype=torch.float64)
    sum_u2 = torch.zeros((nx, ny, nt_rec), device=device, dtype=torch.float64)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    done = 0
    while done < n_mc:
        b = min(batch_chunk, n_mc - done)
        u = u0.unsqueeze(0).expand(b, nx, ny).clone()
        if 0 in rec_map:
            for oi in rec_map[0]:
                sum_u[..., oi] += u.double().sum(dim=0)
                sum_u2[..., oi] += (u.double() ** 2).sum(dim=0)
        for step in range(n_steps):
            k1 = _conv(u)
            u_stage = torch.fft.irfft2(torch.fft.rfft2(u + dt * k1, dim=(-2, -1)) * exp_full, s=(nx, ny), dim=(-2, -1))
            k2_rhs = _conv(u_stage)
            u_det = torch.fft.irfft2(
                torch.fft.rfft2(u + 0.5 * dt * k1, dim=(-2, -1)) * exp_full, s=(nx, ny), dim=(-2, -1)
            ) + 0.5 * dt * k2_rhs
            z = torch.randn((b, kx), generator=gen, dtype=dtype).to(device)
            dw = torch.einsum("bk,kxy->bxy", z, e_xy) * sqrt_dt
            log_mult = (ito_drift.unsqueeze(0) + sigma * dw).clamp(-10.0, 10.0)
            u = u_det * torch.exp(log_mult)
            if (step + 1) in rec_map:
                for oi in rec_map[step + 1]:
                    sum_u[..., oi] += u.double().sum(dim=0)
                    sum_u2[..., oi] += (u.double() ** 2).sum(dim=0)
        done += b

    u_mean = (sum_u / n_mc).to(dtype)
    u_var = ((sum_u2 / n_mc) - (u_mean.double() ** 2)).clamp_min(0.0).to(dtype)
    return {"u_mean": u_mean, "u_var": u_var}


class SeparableWCE2DDeepONet(nn.Module):
    """Lightweight separable 2D PI-WCE-DeepONet with exact 2D periodic mass conservation."""

    def __init__(
        self,
        branch_in_dim: int = 8,
        chaos_feat_dim: int = 2,
        latent_dim: int = 48,
        hidden_dims: Sequence[int] = (96, 96),
        domain_length: float = 1.0,
        t_max: float = 1.0,
    ) -> None:
        super().__init__()
        self.domain_length = domain_length
        self.t_max = t_max
        self.latent_dim = latent_dim

        self.branch_0 = ModifiedMLP(branch_in_dim, hidden_dims, latent_dim)
        self.branch_1 = ModifiedMLP(branch_in_dim, hidden_dims, latent_dim)

        n_xf = 8
        n_tf = 7
        self.trunk_x0 = ModifiedMLP(n_xf, (64, 64), latent_dim)
        self.trunk_y0 = ModifiedMLP(n_xf, (64, 64), latent_dim)
        self.trunk_t0 = ModifiedMLP(n_tf, (64, 64), latent_dim)

        self.trunk_x1 = ModifiedMLP(n_xf, (64, 64), latent_dim)
        self.trunk_y1 = ModifiedMLP(n_xf, (64, 64), latent_dim)
        self.trunk_t1 = ModifiedMLP(n_tf, (64, 64), latent_dim)
        self.chaos_mlp = ModifiedMLP(chaos_feat_dim, (48, 48), latent_dim)

    def _enc_space(self, coords: torch.Tensor) -> torch.Tensor:
        ks = (1.0, 2.0, 3.0, 4.0)
        feats = []
        for k in ks:
            ang = 2.0 * math.pi * k * coords / self.domain_length
            feats.append(torch.cos(ang))
            feats.append(torch.sin(ang))
        return torch.stack(feats, dim=-1)

    def _enc_time(self, t: torch.Tensor) -> torch.Tensor:
        feats = [t / self.t_max]
        for k in (1.0, 2.0, 3.0):
            ang = math.pi * k * t / self.t_max
            feats.append(torch.cos(ang))
            feats.append(torch.sin(ang))
        return torch.stack(feats, dim=-1)

    def forward(
        self,
        branch_in: torch.Tensor,
        u0_grid: torch.Tensor,
        chaos_feats: torch.Tensor,
        x_grid: torch.Tensor,
        y_grid: torch.Tensor,
        t_grid: torch.Tensor,
        sigma: torch.Tensor,
    ) -> torch.Tensor:
        """Return (B, J, Nx, Ny, Nt) with exact 2D periodic mean-mass conservation on mode 0."""
        fx = self._enc_space(x_grid)
        fy = self._enc_space(y_grid)
        ft = self._enc_time(t_grid)

        b0 = self.branch_0(branch_in)  # (B, R)
        tx0 = self.trunk_x0(fx)  # (Nx, R)
        ty0 = self.trunk_y0(fy)  # (Ny, R)
        tt0 = self.trunk_t0(ft)  # (Nt, R)
        tilde_0 = torch.einsum("br,xr,yr,tr->bxyt", b0, tx0, ty0, tt0)
        # Exact 2D periodic mean subtraction
        tilde_0 = tilde_0 - tilde_0.mean(dim=(1, 2), keepdim=True)
        u0_hat = u0_grid.unsqueeze(-1) + t_grid.view(1, 1, 1, -1) * tilde_0

        b1 = self.branch_1(branch_in)  # (B, R)
        cm = self.chaos_mlp(chaos_feats)  # (J-1, R)
        tx1 = self.trunk_x1(fx)
        ty1 = self.trunk_y1(fy)
        tt1 = self.trunk_t1(ft)
        bc = b1.unsqueeze(1) * cm.unsqueeze(0)  # (B, J-1, R)
        tilde_1 = torch.einsum("bmr,xr,yr,tr->bmxyt", bc, tx1, ty1, tt1)
        u1_hat = (t_grid.view(1, 1, 1, 1, -1) * sigma.view(-1, 1, 1, 1, 1)) * tilde_1

        return torch.cat([u0_hat.unsqueeze(1), u1_hat], dim=1)


def compute_2d_burgers_loss(
    u_pred: torch.Tensor,
    nu: torch.Tensor,
    sigma: torch.Tensor,
    psi_all: torch.Tensor,
    t_grid: torch.Tensor,
    scheme: str = "signed_comp_energy",
    comp_strength: float = 2.0,
    w_eng: float = 0.05,
    domain_length: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """Compute triangular stop-gradient physics-informed loss for 2D stochastic Burgers (P=1).

    Supported schemes:
        - "uniform": unweighted stochastic modes
        - "unsigned_grad": weights |alpha|=1 by |grad u_0|^2 (mode 0 unweighted)
        - "signed_comp": weights |alpha|=1 by (-div F'(u_0))_+^2 = (-(u_0,x + u_0,y))_+^2
        - "signed_comp_energy": signed_comp + scale-invariant 2D linearized energy balance L_eng
        - "activity_gated_comp": Pe_comp-gated per-(a,t) spatial signed compressive weighting
        - "activity_gated_comp_energy": activity_gated_comp + scale-invariant 2D energy balance L_eng
        - "ic_peclet_gated_comp": IC-anchored viscous Peclet gate with per-sample space-time norm
        - "ic_peclet_gated_comp_energy": ic_peclet_gated_comp + scale-invariant 2D energy balance L_eng
    """
    if scheme not in (
        "uniform",
        "unsigned_grad",
        "signed_comp",
        "signed_comp_energy",
        "activity_gated_comp",
        "activity_gated_comp_energy",
        "ic_peclet_gated_comp",
        "ic_peclet_gated_comp_energy",
    ):
        raise ValueError(f"Unknown 2D Burgers scheme: {scheme}")
    derivs = spectral_derivatives_2d(u_pred, t_grid, domain_length=domain_length)
    u0 = u_pred[:, :1]
    u1 = u_pred[:, 1:]
    u0_x = derivs["u_x"][:, :1]
    u0_y = derivs["u_y"][:, :1]
    u1_x = derivs["u_x"][:, 1:]
    u1_y = derivs["u_y"][:, 1:]
    lap0 = derivs["lap_u"][:, :1]
    lap1 = derivs["lap_u"][:, 1:]
    ut0 = derivs["u_t"][:, :1]
    ut1 = derivs["u_t"][:, 1:]

    nu_b = nu.view(-1, 1, 1, 1, 1)
    sig_b = sigma.view(-1, 1, 1, 1, 1)

    # Mode-0 residual with detached stochastic Reynolds stress
    u1_det = u1.detach()
    u1x_det = u1_x.detach()
    u1y_det = u1_y.detach()
    rey0 = (u1_det * (u1x_det + u1y_det)).sum(dim=1, keepdim=True)
    r0 = ut0 + u0 * (u0_x + u0_y) + rey0 - nu_b * lap0
    loss_0 = (r0 ** 2).mean()

    # Order-1 residuals with detached mode 0
    u0_det = u0.detach()
    u0x_det = u0_x.detach()
    u0y_det = u0_y.detach()
    div_u0_det = u0x_det + u0y_det
    r1 = (
        ut1
        + u0_det * (u1_x + u1_y)
        + div_u0_det * u1
        - nu_b * lap1
        - sig_b * u0_det * psi_all.unsqueeze(0)
    )

    if scheme == "uniform":
        loss_1 = (r1 ** 2).mean()
    elif scheme == "unsigned_grad":
        mag2 = (u0x_det ** 2 + u0y_det ** 2)
        mag_norm = mag2 / (mag2.mean(dim=(2, 3, 4), keepdim=True) + 1.0e-8)
        w = 1.0 + comp_strength * mag_norm
        w = w / (w.mean(dim=(2, 3, 4), keepdim=True) + 1.0e-8)
        loss_1 = (w * (r1 ** 2)).mean()
    elif scheme in ("activity_gated_comp", "activity_gated_comp_energy"):
        _, c_eff = compute_compressive_peclet_gate(
            div_u0_det[:, 0],
            nu=nu,
            domain_length=domain_length,
            c_comp=comp_strength,
            spatial_dims=(1, 2),
        )
        comp = torch.relu(-div_u0_det) ** 2
        comp_norm = comp / (comp.mean(dim=(2, 3), keepdim=True) + 1.0e-8)
        w = 1.0 + c_eff.view(-1, 1, 1, 1, c_eff.shape[-1]) * comp_norm
        w = w / (w.mean(dim=(2, 3), keepdim=True) + 1.0e-8)
        loss_1 = (w * (r1 ** 2)).mean()
    elif scheme in ("ic_peclet_gated_comp", "ic_peclet_gated_comp_energy"):
        _, c_eff = compute_ic_viscous_peclet_gate(
            div_u0_det[:, 0, :, :, 0],
            nu=nu,
            t_grid=t_grid,
            domain_length=domain_length,
            c_comp=comp_strength,
            spatial_dims=(1, 2),
        )
        comp = torch.relu(-div_u0_det) ** 2
        comp_norm = comp / (comp.mean(dim=(2, 3, 4), keepdim=True) + 1.0e-8)
        w = 1.0 + c_eff.view(-1, 1, 1, 1, c_eff.shape[-1]) * comp_norm
        w = w / (w.mean(dim=(2, 3, 4), keepdim=True) + 1.0e-8)
        loss_1 = (w * (r1 ** 2)).mean()
    else:
        comp = torch.relu(-div_u0_det) ** 2
        comp_norm = comp / (comp.mean(dim=(2, 3, 4), keepdim=True) + 1.0e-8)
        w = 1.0 + comp_strength * comp_norm
        w = w / (w.mean(dim=(2, 3, 4), keepdim=True) + 1.0e-8)
        loss_1 = (w * (r1 ** 2)).mean()

    loss_eng = torch.zeros((), device=u_pred.device, dtype=u_pred.dtype)
    if scheme in ("signed_comp_energy", "activity_gated_comp_energy", "ic_peclet_gated_comp_energy"):
        # Exact 2D linearized order-1 L^2 energy balance (Proposition 1 in d = 2):
        # d/dt (0.5 * int u_m^2) = -0.5 int div(u_0) u_m^2 - nu ||grad u_m||^2 + sigma <u_0 psi_m, u_m>
        lhs = (u1 * ut1).mean(dim=(2, 3))
        prod = -0.5 * (div_u0_det * (u1 ** 2)).mean(dim=(2, 3))
        diss = -nu_b.squeeze(2).squeeze(2) * (u1_x ** 2 + u1_y ** 2).mean(dim=(2, 3))
        forc = sig_b.squeeze(2).squeeze(2) * (u0_det * psi_all.unsqueeze(0) * u1).mean(dim=(2, 3))
        # Scale-invariant normalization by sigma^2
        r_eng = (lhs - prod - diss - forc) / (sigma.view(-1, 1, 1) ** 2 + 1.0e-8)
        loss_eng = (r_eng ** 2).mean()

    total = loss_0 + loss_1 + w_eng * loss_eng
    return {
        "total": total,
        "loss_0": loss_0.detach(),
        "loss_1": loss_1.detach(),
        "loss_eng": loss_eng.detach(),
    }
