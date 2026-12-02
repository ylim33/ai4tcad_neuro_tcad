"""Differentiable 2D Poisson PDE residual loss for Physics-Informed FNO training."""

import torch
import torch.nn as nn

from neurotcad.constants import EPS_0, Q_E, V_T, DEFAULT_MATERIALS


class PoissonPDELoss(nn.Module):
    """Computes the normalized 2D finite-difference Poisson PDE residual in PyTorch.

    Enforces:
        -div(eps(x, y) * grad(psi)) = q * (p - n + N_net)   in Silicon
        -div(eps(x, y) * grad(psi)) = 0                     in Oxide
    """

    def __init__(self, n_i: float = DEFAULT_MATERIALS.n_i):
        super().__init__()
        self.n_i = n_i

    def forward(
        self,
        psi_pred: torch.Tensor,
        log_n_pred: torch.Tensor,
        eps_rel: torch.Tensor,
        si_mask: torch.Tensor,
        n_net: torch.Tensor,
        dx: torch.Tensor,
        dy: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate dimensionless 2D Poisson PDE residual MSE on interior grid points.

        Args:
            psi_pred: (B, 1, Nx, Ny) predicted potential [V]
            log_n_pred: (B, 1, Nx, Ny) predicted log10(n / n_i) / 10
            eps_rel: (B, 1, Nx, Ny) relative permittivity map
            si_mask: (B, 1, Nx, Ny) binary silicon mask (1 in Si, 0 in oxide)
            n_net: (B, 1, Nx, Ny) net doping N_D - N_A [m^-3]
            dx: (B, 1, 1, 1) grid spacing along x [m]
            dy: (B, 1, 1, 1) grid spacing along y [m]
        """
        eps = eps_rel * EPS_0

        # Harmonic-mean face permittivities
        eps_x = 2.0 * eps[:, :, :-1, :] * eps[:, :, 1:, :] / (
            eps[:, :, :-1, :] + eps[:, :, 1:, :] + 1e-30
        )
        eps_y = 2.0 * eps[:, :, :, :-1] * eps[:, :, :, 1:] / (
            eps[:, :, :, :-1] + eps[:, :, :, 1:] + 1e-30
        )

        # Interior finite-volume divergence -div(eps * grad(psi))
        flux_x = eps_x[:, :, :, 1:-1] * (
            psi_pred[:, :, 1:, 1:-1] - psi_pred[:, :, :-1, 1:-1]
        ) / dx
        div_x = (flux_x[:, :, 1:, :] - flux_x[:, :, :-1, :]) / dx

        flux_y = eps_y[:, :, 1:-1, :] * (
            psi_pred[:, :, 1:-1, 1:] - psi_pred[:, :, 1:-1, :-1]
        ) / dy
        div_y = (flux_y[:, :, :, 1:] - flux_y[:, :, :, :-1]) / dy

        lhs = -(div_x + div_y)  # -div(eps * grad(psi)), shape (B, 1, Nx-2, Ny-2)

        # Space-charge density rho = q * (p - n + N_net) in Silicon interior
        si_int = si_mask[:, :, 1:-1, 1:-1]
        psi_int = psi_pred[:, :, 1:-1, 1:-1]
        log_n_int = torch.clamp(log_n_pred[:, :, 1:-1, 1:-1] * 10.0, -5.0, 12.0)
        n_int = self.n_i * torch.pow(10.0, log_n_int)
        p_int = self.n_i * torch.exp(torch.clamp(-psi_int / V_T, -50.0, 50.0))
        nnet_int = n_net[:, :, 1:-1, 1:-1]

        rhs = si_int * Q_E * (p_int - n_int + nnet_int)

        # Normalize residual using characteristic Laplacian scale so PDE loss is O(1)
        scale = (EPS_0 * 11.7) / (dx * dy) + 1e-12
        residual = (lhs - rhs) / scale
        # Soft log-scaling (asinh) prevents extreme exponential spikes in early epochs
        return torch.mean(torch.asinh(residual) ** 2)
