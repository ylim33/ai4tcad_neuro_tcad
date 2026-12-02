"""2D Physics-Informed Fourier Neural Operator (PI-FNO) for Semiconductor TCAD.

Learns the solution operator mapping 2D device geometry, doping, permittivity,
and terminal biases (Vgs, Vds) to:
  - 2D electrostatic potential psi(x, y) [V]
  - 2D normalized log electron concentration log10(n(x, y) / n_i) / 10
  - Scalar terminal log drain current log10(Id [uA/um])

Architecture based on Li et al., "Fourier Neural Operator for Parametric
Partial Differential Equations" (ICLR 2021), extended with dual-field heads
and a global pooling current-prediction head for DTCO optimization.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralConv2d(nn.Module):
    """2D Fourier spectral convolution layer."""

    def __init__(self, in_channels: int, out_channels: int, modes1: int, modes2: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2

        scale = 1.0 / (in_channels * out_channels)
        self.weights1 = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )
        self.weights2 = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )

    @staticmethod
    def _compl_mul2d(inp: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        # (batch, in_ch, x, y), (in_ch, out_ch, x, y) -> (batch, out_ch, x, y)
        return torch.einsum("bixy,ioxy->boxy", inp, weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        nx, ny = x.size(-2), x.size(-1)
        x_ft = torch.fft.rfft2(x)

        out_ft = torch.zeros(
            batch_size,
            self.out_channels,
            nx,
            ny // 2 + 1,
            dtype=torch.cfloat,
            device=x.device,
        )
        m1 = min(self.modes1, nx // 2)
        m2 = min(self.modes2, ny // 2 + 1)

        out_ft[:, :, :m1, :m2] = self._compl_mul2d(
            x_ft[:, :, :m1, :m2], self.weights1[:, :, :m1, :m2]
        )
        out_ft[:, :, -m1:, :m2] = self._compl_mul2d(
            x_ft[:, :, -m1:, :m2], self.weights2[:, :, :m1, :m2]
        )
        return torch.fft.irfft2(out_ft, s=(nx, ny))


class FNOBlock2d(nn.Module):
    """Residual 2D Fourier layer with pointwise 1x1 skip path and GELU."""

    def __init__(self, width: int, modes1: int, modes2: int):
        super().__init__()
        self.spectral = SpectralConv2d(width, width, modes1, modes2)
        self.pointwise = nn.Conv2d(width, width, kernel_size=1)
        self.norm = nn.GroupNorm(num_groups=4, num_channels=width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.spectral(x) + self.pointwise(x)
        h = self.norm(h)
        return F.gelu(h) + x


class PhysicsInformedFNO2d(nn.Module):
    """Multi-output 2D PI-FNO surrogate for nanoscale MOSFET TCAD."""

    def __init__(
        self,
        in_channels: int = 7,
        width: int = 32,
        modes1: int = 12,
        modes2: int = 8,
        n_layers: int = 4,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.width = width

        self.lift = nn.Sequential(
            nn.Conv2d(in_channels, width, kernel_size=1),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList(
            [FNOBlock2d(width, modes1, modes2) for _ in range(n_layers)]
        )

        # Field projection head -> [psi(x,y), log_n_norm(x,y)]
        self.field_head = nn.Sequential(
            nn.Conv2d(width, width, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(width, 2, kernel_size=1),
        )

        # Terminal current head -> log10(Id [uA/um]) from pooled features + bias summary
        self.current_head = nn.Sequential(
            nn.Linear(width * 2 + 2, 64),
            nn.GELU(),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            x: Input tensor of shape (B, 7, Nx, Ny).
               Channels: [X_norm, Y_norm, si_mask, doping_norm, eps_norm, Vgs, Vds].

        Returns:
            psi_pred: (B, 1, Nx, Ny) electrostatic potential [V]
            log_n_pred: (B, 1, Nx, Ny) normalized log10(n / n_i) / 10
            log_id_pred: (B, 1) predicted log10(Id [uA/um])
        """
        h = self.lift(x)
        for block in self.blocks:
            h = block(h)

        fields = self.field_head(h)
        psi_pred = fields[:, 0:1, :, :]
        log_n_pred = fields[:, 1:2, :, :]

        # Global mean + max pooling concatenated with Vgs, Vds
        h_mean = h.mean(dim=(-2, -1))
        h_max = h.amax(dim=(-2, -1))
        bias_feat = x[:, 5:7, 0, 0]  # (B, 2) -> [Vgs, Vds]
        curr_in = torch.cat([h_mean, h_max, bias_feat], dim=-1)
        log_id_pred = self.current_head(curr_in)

        return psi_pred, log_n_pred, log_id_pred
