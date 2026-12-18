"""Small-noise tangent sensitivity Gamma(a), front tracking s(t;a), and front-aware collocation."""

from __future__ import annotations

import math
from typing import Dict

import torch


def sample_periodic_initial_conditions(
    batch_size: int,
    x_grid: torch.Tensor,
    num_harmonics: int = 3,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample smooth periodic initial conditions u_0(x) on [0, 1)."""
    device = x_grid.device
    c0 = torch.empty((batch_size, 1), device=device).uniform_(0.5, 1.5, generator=generator)
    u0 = c0.expand(batch_size, x_grid.numel()).clone()
    for k in range(1, num_harmonics + 1):
        a_k = torch.empty((batch_size, 1), device=device).uniform_(-0.5, 0.5, generator=generator) / k
        b_k = torch.empty((batch_size, 1), device=device).uniform_(-0.5, 0.5, generator=generator) / k
        angle = 2.0 * math.pi * k * x_grid.unsqueeze(0)
        u0 = u0 + a_k * torch.cos(angle) + b_k * torch.sin(angle)
    return u0


def track_periodic_front(
    du_dx: torch.Tensor,
    x_grid: torch.Tensor,
    domain_length: float = 1.0,
    power: float = 4.0,
    eps_reg: float = 1.0e-4,
) -> torch.Tensor:
    """Track smooth continuous front center s(t; a) on T_L via compressive-weighted circular mean.

    Args:
        du_dx: Spatial derivative tensor of shape (B, N_x, N_t).
        x_grid: Periodic spatial grid of shape (N_x,).
        domain_length: Spatial period L.
        power: Exponent applied to (-du_dx)_+ to concentrate weight on steep shocks.
        eps_reg: Small uniform weight floor for numerical stability when (-du_dx)_+ is tiny.

    Returns:
        Unwrapped front trajectory s(t; a) of shape (B, N_t).
    """
    comp = torch.clamp(-du_dx, min=0.0)
    weights = comp.pow(power) + eps_reg
    angles = (2.0 * math.pi / domain_length) * x_grid.view(1, -1, 1)
    sin_mean = (weights * torch.sin(angles)).sum(dim=1)
    cos_mean = (weights * torch.cos(angles)).sum(dim=1)
    theta = torch.atan2(sin_mean, cos_mean)  # (B, N_t) in [-pi, pi]

    # Phase unwrap along time axis
    if theta.shape[1] > 1:
        dtheta = theta[:, 1:] - theta[:, :-1]
        dtheta_wrapped = (dtheta + math.pi) % (2.0 * math.pi) - math.pi
        theta_unwrapped = torch.cat(
            [theta[:, :1], theta[:, :1] + torch.cumsum(dtheta_wrapped, dim=1)], dim=1
        )
    else:
        theta_unwrapped = theta
    return (domain_length / (2.0 * math.pi)) * theta_unwrapped


def solve_deterministic_burgers(
    u0_batch: torch.Tensor,
    nu: float | torch.Tensor,
    dt: float = 1.0e-3,
    t_max: float = 1.0,
    domain_length: float = 1.0,
    t_record: torch.Tensor | None = None,
    front_power: float = 4.0,
) -> Dict[str, torch.Tensor]:
    """Solve deterministic periodic 1D Burgers via 2/3-dealiased Heun + spectral diffusion.

    Computes base flow u_bar(x, t; a), derivative du_dx, small-noise compressive
    amplification integral Gamma(a) = int_0^T ||(-d_x u_bar)_+||_inf dt, and smooth
    periodic front trajectory s(t; a).
    """
    squeeze_out = u0_batch.ndim == 1
    if squeeze_out:
        u0_batch = u0_batch.unsqueeze(0)
    bs, n_x = u0_batch.shape
    device = u0_batch.device
    n_steps = int(round(t_max / dt))

    if isinstance(nu, torch.Tensor):
        nu_t = nu.to(device=device, dtype=u0_batch.dtype).view(bs, 1)
    else:
        nu_t = torch.full((bs, 1), float(nu), device=device, dtype=u0_batch.dtype)

    x_grid = torch.linspace(0.0, domain_length, n_x + 1, device=device, dtype=u0_batch.dtype)[:-1]
    freqs = torch.fft.rfftfreq(n_x, d=domain_length / n_x, device=device)
    omega = (2.0 * math.pi * freqs).unsqueeze(0)
    dealias_mask = (freqs.abs() <= (n_x // 3)).to(torch.complex64).unsqueeze(0)
    exp_full = torch.exp(-nu_t * (omega ** 2) * dt)

    if t_record is None:
        t_record = torch.linspace(0.0, t_max, 21, device=device, dtype=u0_batch.dtype)
    rec_map: Dict[int, list[int]] = {}
    for out_idx, tv in enumerate(t_record.detach().cpu().tolist()):
        st = int(round(float(tv) / dt))
        rec_map.setdefault(st, []).append(out_idx)

    n_rec = int(t_record.numel())
    u_rec = torch.zeros((bs, n_x, n_rec), device=device, dtype=u0_batch.dtype)
    du_rec = torch.zeros((bs, n_x, n_rec), device=device, dtype=u0_batch.dtype)
    comp_max = torch.zeros((bs, n_steps + 1), device=device, dtype=torch.float64)

    u = u0_batch.clone()
    ux = torch.fft.irfft(1j * omega * (torch.fft.rfft(u, dim=-1) * dealias_mask), n=n_x, dim=-1)
    comp_max[:, 0] = torch.clamp(-ux, min=0.0).max(dim=-1).values.double()
    for out_idx in rec_map.get(0, []):
        u_rec[:, :, out_idx] = u
        du_rec[:, :, out_idx] = ux

    for step in range(n_steps):
        u_hat1 = torch.fft.rfft(u, dim=-1) * dealias_mask
        ux1 = torch.fft.irfft(1j * omega * u_hat1, n=n_x, dim=-1)
        k1 = -u * ux1
        u_stage = torch.fft.irfft(torch.fft.rfft(u + dt * k1, dim=-1) * exp_full, n=n_x, dim=-1)
        u_hat2 = torch.fft.rfft(u_stage, dim=-1) * dealias_mask
        ux2 = torch.fft.irfft(1j * omega * u_hat2, n=n_x, dim=-1)
        k2 = -u_stage * ux2
        u = torch.fft.irfft(torch.fft.rfft(u + 0.5 * dt * k1, dim=-1) * exp_full, n=n_x, dim=-1) + 0.5 * dt * k2

        ux = torch.fft.irfft(1j * omega * (torch.fft.rfft(u, dim=-1) * dealias_mask), n=n_x, dim=-1)
        comp_max[:, step + 1] = torch.clamp(-ux, min=0.0).max(dim=-1).values.double()
        for out_idx in rec_map.get(step + 1, []):
            u_rec[:, :, out_idx] = u
            du_rec[:, :, out_idx] = ux

    gamma = torch.trapezoid(comp_max, dx=dt, dim=-1).to(dtype=u0_batch.dtype)
    front_shift = track_periodic_front(
        du_rec, x_grid, domain_length=domain_length, power=front_power
    )

    if squeeze_out:
        return {
            "u_bar": u_rec.squeeze(0),
            "du_dx": du_rec.squeeze(0),
            "gamma": gamma.squeeze(0),
            "front_shift": front_shift.squeeze(0),
        }
    return {
        "u_bar": u_rec,
        "du_dx": du_rec,
        "gamma": gamma,
        "front_shift": front_shift,
    }


def sample_front_aware_collocation(
    du_dx: torch.Tensor,
    num_samples: int,
    alpha: float = 0.65,
    uniform_mix: float = 0.35,
    generator: torch.Generator | None = None,
) -> Dict[str, torch.Tensor]:
    """Compute front-aware collocation probabilities and importance weights over (N_x, N_t).

    Args:
        du_dx: Base-flow gradient tensor of shape (B, N_x, N_t).
        num_samples: Number of sampled space-time locations per batch item.
        alpha: Exponent on compressive gradient (-du_dx)_+.
        uniform_mix: Minimum uniform mixture weight in (0, 1] for stability.
        generator: Optional PyTorch random generator.

    Returns:
        Dictionary with 'probs' (B, N_x*N_t), 'indices' (B, num_samples), and
        normalized importance weights 'weights' (B, num_samples).
    """
    bs, n_x, n_t = du_dx.shape
    n_tot = n_x * n_t
    comp = torch.clamp(-du_dx.reshape(bs, n_tot), min=0.0).pow(alpha)
    comp_sum = comp.sum(dim=-1, keepdim=True)
    # Fall back smoothly to uniform whenever compressive density vanishes identically
    comp_prob = torch.where(
        comp_sum > 1.0e-12,
        comp / comp_sum.clamp(min=1.0e-12),
        torch.full_like(comp, 1.0 / n_tot),
    )
    unif_prob = torch.full_like(comp, 1.0 / n_tot)
    probs = uniform_mix * unif_prob + (1.0 - uniform_mix) * comp_prob
    probs = probs / probs.sum(dim=-1, keepdim=True)

    indices = torch.multinomial(probs, num_samples=num_samples, replacement=True, generator=generator)
    picked_probs = torch.gather(probs, dim=1, index=indices)
    weights = (1.0 / (n_tot * picked_probs))
    weights = weights / weights.mean(dim=-1, keepdim=True)
    return {"probs": probs, "indices": indices, "weights": weights}
