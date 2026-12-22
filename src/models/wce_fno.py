"""Cross-architecture baseline: 2D space-time PI-WCE Fourier Neural Operator (PI-WCE-FNO).

Predicts all J Wiener Chaos Expansion modal fields (B, J, Nx, Nt) simultaneously
from broadcasted input channels [u0(x), log_nu, sigma, sin(2pi x), cos(2pi x), t],
enforcing exact hard initial-condition lifting and exact periodic mode-0 mass
conservation so Proposition 1 weighting ablations remain strictly apples-to-apples
with TransportAlignedPIWCEDeepONet.
"""

from __future__ import annotations

import math
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.transport_aligned_deeponet import trigonometric_periodic_interp


class SpectralConv2d(nn.Module):
    """2D Fourier convolution layer over (x, t) keeping lowest (modes_x, modes_t) frequencies."""

    def __init__(self, in_channels: int, out_channels: int, modes_x: int, modes_t: int) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes_x = modes_x
        self.modes_t = modes_t
        scale = 1.0 / math.sqrt(in_channels * out_channels)
        self.weights1 = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes_x, modes_t, dtype=torch.cfloat)
        )
        self.weights2 = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes_x, modes_t, dtype=torch.cfloat)
        )

    def _compl_mul2d(self, inp: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bixy,ioxy->boxy", inp, weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, Nx, Nt)
        bs, _c, nx, nt = x.shape
        x_ft = torch.fft.rfft2(x, dim=(-2, -1))
        out_ft = torch.zeros(
            bs, self.out_channels, nx, nt // 2 + 1, dtype=torch.cfloat, device=x.device
        )
        mx = min(self.modes_x, nx // 2)
        mt = min(self.modes_t, nt // 2 + 1)
        out_ft[:, :, :mx, :mt] = self._compl_mul2d(
            x_ft[:, :, :mx, :mt], self.weights1[:, :, :mx, :mt]
        )
        out_ft[:, :, -mx:, :mt] = self._compl_mul2d(
            x_ft[:, :, -mx:, :mt], self.weights2[:, :, :mx, :mt]
        )
        return torch.fft.irfft2(out_ft, s=(nx, nt), dim=(-2, -1))


class PIWCEFNO1D(nn.Module):
    """Space-time FNO surrogate for 1D periodic Ito SPDE WCE hierarchies.

    Uses exact periodic FFT along x and padded non-periodic FFT along t (padded
    by t_pad=4 steps to avoid temporal wrap-around artifacts), plus hard IC lifting
    and exact periodic mode-0 mass conservation.
    """

    def __init__(
        self,
        num_modes_j: int,
        modes_x: int = 8,
        modes_t: int = 6,
        width: int = 32,
        n_layers: int = 3,
        t_pad: int = 4,
        domain_length: float = 1.0,
        exact_mass_conservation: bool = True,
        decouple_mode0: bool = False,
        width_mode0: int | None = None,
    ) -> None:
        super().__init__()
        self.num_modes_j = num_modes_j
        self.modes_x = modes_x
        self.modes_t = modes_t
        self.width = width
        self.n_layers = n_layers
        self.t_pad = t_pad
        self.domain_length = domain_length
        self.exact_mass_conservation = exact_mass_conservation
        self.decouple_mode0 = decouple_mode0

        # Input channels: [u0(x), theta_0, theta_1, sin(2pi x/L), cos(2pi x/L), t]
        in_ch = 6
        if decouple_mode0:
            w0 = width_mode0 if width_mode0 is not None else max(16, width // 4)
            self.width_mode0 = w0
            self.lift_0 = nn.Conv2d(in_ch, w0, kernel_size=1)
            self.convs_0 = nn.ModuleList(
                [SpectralConv2d(w0, w0, modes_x=modes_x, modes_t=modes_t) for _ in range(n_layers)]
            )
            self.ws_0 = nn.ModuleList([nn.Conv2d(w0, w0, kernel_size=1) for _ in range(n_layers)])
            self.proj1_0 = nn.Conv2d(w0, w0 * 2, kernel_size=1)
            self.proj2_0 = nn.Conv2d(w0 * 2, 1, kernel_size=1)
            # Stochastic branch receives detached predicted mode-0 field as an extra conditioning channel.
            self.lift = nn.Conv2d(in_ch + 1, width, kernel_size=1)
            out_ch = max(1, num_modes_j - 1)
        else:
            self.width_mode0 = 0
            self.lift = nn.Conv2d(in_ch, width, kernel_size=1)
            out_ch = num_modes_j

        self.convs = nn.ModuleList(
            [SpectralConv2d(width, width, modes_x=modes_x, modes_t=modes_t) for _ in range(n_layers)]
        )
        self.ws = nn.ModuleList([nn.Conv2d(width, width, kernel_size=1) for _ in range(n_layers)])
        self.proj1 = nn.Conv2d(width, width * 2, kernel_size=1)
        self.proj2 = nn.Conv2d(width * 2, out_ch, kernel_size=1)

    def forward(
        self,
        u0_sensors: torch.Tensor,
        theta: torch.Tensor,
        x_grid: torch.Tensor,
        t_grid: torch.Tensor,
        chaos_orders: torch.Tensor,
        noise_amp: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        bs = u0_sensors.shape[0]
        nx = x_grid.numel()
        nt = t_grid.numel()
        if theta.shape[1] != 2:
            raise ValueError(f"Expected theta shape (B, 2), got {tuple(theta.shape)}")

        ic_lift = trigonometric_periodic_interp(
            u0_sensors, x_grid, domain_length=self.domain_length
        )  # (B, Nx)
        u0_ch = ic_lift.unsqueeze(-1).expand(bs, nx, nt)
        th0 = theta[:, 0].view(bs, 1, 1).expand(bs, nx, nt)
        th1 = theta[:, 1].view(bs, 1, 1).expand(bs, nx, nt)
        ang = (2.0 * math.pi / self.domain_length) * x_grid
        sin_x = torch.sin(ang).view(1, nx, 1).expand(bs, nx, nt)
        cos_x = torch.cos(ang).view(1, nx, 1).expand(bs, nx, nt)
        t_ch = t_grid.view(1, 1, nt).expand(bs, nx, nt)

        inp = torch.stack([u0_ch, th0, th1, sin_x, cos_x, t_ch], dim=1)  # (B, 6, Nx, Nt)
        t_v = t_grid.view(1, 1, nt)
        if self.decouple_mode0:
            h0 = self.lift_0(inp)
            if self.t_pad > 0:
                h0 = F.pad(h0, (0, self.t_pad, 0, 0), mode="replicate")
            for conv0, w0 in zip(self.convs_0, self.ws_0):
                h0 = F.gelu(conv0(h0) + w0(h0))
            if self.t_pad > 0:
                h0 = h0[..., :nt]
            tilde_u0 = self.proj2_0(F.gelu(self.proj1_0(h0)))[:, 0]
            if self.exact_mass_conservation:
                tilde_u0 = tilde_u0 - tilde_u0.mean(dim=1, keepdim=True)
            u0_hat = ic_lift.unsqueeze(-1) + t_v * tilde_u0

            inp_s = torch.cat([inp, u0_hat.detach().unsqueeze(1)], dim=1)
            h = self.lift(inp_s)
            if self.t_pad > 0:
                h = F.pad(h, (0, self.t_pad, 0, 0), mode="replicate")
            for conv, w in zip(self.convs, self.ws):
                h = F.gelu(conv(h) + w(h))
            if self.t_pad > 0:
                h = h[..., :nt]
            raw_stoch = self.proj2(F.gelu(self.proj1(h)))  # (B, J-1, Nx, Nt)
            raw = torch.cat([tilde_u0.unsqueeze(1), raw_stoch], dim=1)
        else:
            h = self.lift(inp)
            if self.t_pad > 0:
                h = F.pad(h, (0, self.t_pad, 0, 0), mode="replicate")
            for conv, w in zip(self.convs, self.ws):
                h = F.gelu(conv(h) + w(h))
            if self.t_pad > 0:
                h = h[..., :nt]
            raw = self.proj2(F.gelu(self.proj1(h)))  # (B, J, Nx, Nt)

            # Hard IC lifting and exact periodic mode-0 mass conservation
            tilde_u0 = raw[:, 0]
            if self.exact_mass_conservation:
                tilde_u0 = tilde_u0 - tilde_u0.mean(dim=1, keepdim=True)
            u0_hat = ic_lift.unsqueeze(-1) + t_v * tilde_u0

        sig_v = noise_amp.view(bs, 1, 1, 1)
        t_v4 = t_grid.view(1, 1, 1, nt)
        u_out = torch.zeros(
            (bs, self.num_modes_j, nx, nt), device=u0_sensors.device, dtype=u0_sensors.dtype
        )
        u_out[:, 0] = u0_hat
        o1_mask = chaos_orders == 1
        hi_mask = chaos_orders >= 2
        if o1_mask.any():
            u_out[:, o1_mask] = (t_v4 * sig_v) * raw[:, o1_mask]
        if hi_mask.any():
            u_out[:, hi_mask] = (t_v4 * (sig_v ** 2)) * raw[:, hi_mask]
        return {"u": u_out, "tilde_u0": tilde_u0}
