"""Differentiable 2D Scharfetter-Gummel Hard-Physics Conservation Layer in PyTorch.

Embeds exact discrete carrier transport physics directly inside neural network
computation graphs:
  1. Autograd-safe Bernoulli function B(z) = z / (exp(z) - 1) with 4th-order
     Taylor branch preventing 0/0 NaN gradients at flat-band (z -> 0).
  2. Differentiable Caughey-Thomas high-field velocity-saturated mobility tensor.
  3. Parameter-free 2D Scharfetter-Gummel edge current density (Jx, Jy) and
     Kirchhoff current-continuity divergence loss ||div_h(J_n)||_2^2.
"""

import torch
import torch.nn as nn

from neurotcad.constants import DEFAULT_MATERIALS, Q_E, V_T


def torch_bernoulli(z: torch.Tensor) -> torch.Tensor:
    """Autograd-safe, C^2-smooth Bernoulli function B(z) = z / (exp(z) - 1)."""
    z_clamped = torch.clamp(z, -45.0, 45.0)
    small = torch.abs(z_clamped) < 1e-3
    # Safe denominator away from zero so unselected branch never produces NaN in backward()
    z_safe = torch.where(small, torch.ones_like(z_clamped), z_clamped)
    b_exact = z_safe / torch.expm1(z_safe)
    b_taylor = 1.0 - 0.5 * z_clamped + (z_clamped ** 2) / 12.0 - (z_clamped ** 4) / 720.0
    res = torch.where(small, b_taylor, b_exact)
    # Asymptotic tails outside [-45, 45]
    res = torch.where(z > 45.0, z * torch.exp(-torch.clamp(z, max=80.0)), res)
    res = torch.where(z < -45.0, -z, res)
    return res


class DifferentiableSGLayer2d(nn.Module):
    """Parameter-free 2D Scharfetter-Gummel current operator & continuity conservation loss."""

    def __init__(
        self,
        mu_n0: float = DEFAULT_MATERIALS.mu_n0,
        v_sat: float = DEFAULT_MATERIALS.v_sat,
        n_i: float = DEFAULT_MATERIALS.n_i,
    ):
        super().__init__()
        self.mu_n0 = mu_n0
        self.v_sat = v_sat
        self.n_i = n_i

    def _mobility(self, e_abs: torch.Tensor) -> torch.Tensor:
        return self.mu_n0 / torch.sqrt(1.0 + (self.mu_n0 * e_abs / self.v_sat) ** 2)

    def forward(
        self,
        psi: torch.Tensor,
        log_n_norm: torch.Tensor,
        si_mask: torch.Tensor,
        dx: torch.Tensor,
        dy: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute 2D SG current density (Jx, Jy), slice currents Id(x), and continuity loss.

        Args:
            psi: (B, 1, Nx, Ny) electrostatic potential [V]
            log_n_norm: (B, 1, Nx, Ny) normalized log10(n / n_i) / 10
            si_mask: (B, 1, Nx, Ny) binary silicon body mask
            dx: (B, 1, 1, 1) lateral grid spacing [m]
            dy: (B, 1, 1, 1) vertical grid spacing [m]
        """
        log_n_dec = torch.clamp(log_n_norm * 10.0, -5.0, 11.5)
        n = si_mask * self.n_i * torch.pow(10.0, log_n_dec)

        # Lateral SG edges along x: shape (B, 1, Nx-1, Ny)
        si_x = si_mask[:, :, :-1, :] * si_mask[:, :, 1:, :]
        dpsi_x = psi[:, :, 1:, :] - psi[:, :, :-1, :]
        du_x = dpsi_x / V_T
        mu_x = self._mobility(torch.abs(dpsi_x) / (dx + 1e-30))
        d_x = mu_x * V_T
        jx_edges = si_x * (Q_E * d_x / (dx + 1e-30)) * (
            n[:, :, 1:, :] * torch_bernoulli(du_x) - n[:, :, :-1, :] * torch_bernoulli(-du_x)
        )

        # Vertical SG edges along y: shape (B, 1, Nx, Ny-1)
        si_y = si_mask[:, :, :, :-1] * si_mask[:, :, :, 1:]
        dpsi_y = psi[:, :, :, 1:] - psi[:, :, :, :-1]
        du_y = dpsi_y / V_T
        mu_y = self._mobility(torch.abs(dpsi_y) / (dy + 1e-30))
        d_y = mu_y * V_T
        jy_edges = si_y * (Q_E * d_y / (dy + 1e-30)) * (
            n[:, :, :, 1:] * torch_bernoulli(du_y) - n[:, :, :, :-1] * torch_bernoulli(-du_y)
        )

        # Cross-sectional drain current profile Id(x_i) = -sum_y Jx(x_i, y) * dy [A/m == uA/um]
        id_profile = -torch.sum(jx_edges * dy, dim=-1).squeeze(1)  # (B, Nx-1)

        # Spatial current-conservation loss across interior channel cross-sections [2 .. Nx-3]:
        # In steady state with negligible SRH in nanoscale channels, dId(x)/dx == 0!
        id_interior = id_profile[:, 2:-2]
        id_mean = id_interior.mean(dim=-1, keepdim=True)
        scale = torch.clamp(torch.abs(id_mean), min=1.0)
        rel_conservation_loss = torch.mean(((id_interior - id_mean) / scale) ** 2)

        # Local 2D divergence residual div(J_n) on interior silicon cells
        div_jx = (jx_edges[:, :, 1:, 1:-1] - jx_edges[:, :, :-1, 1:-1]) / (dx + 1e-30)
        div_jy = (jy_edges[:, :, 1:-1, 1:] - jy_edges[:, :, 1:-1, :-1]) / (dy + 1e-30)
        si_int = si_mask[:, :, 1:-1, 1:-1]
        div_norm = torch.asinh((div_jx + div_jy) * si_int * 1e-13)
        div_loss = torch.mean(div_norm ** 2)

        return {
            "jx_edges": jx_edges,
            "jy_edges": jy_edges,
            "id_profile_ua_um": id_profile,
            "id_mid_ua_um": id_profile[:, id_profile.size(1) // 2],
            "conservation_loss": rel_conservation_loss + 0.25 * div_loss,
        }


class ImplicitSGLayer2d(nn.Module):
    """Differentiable Implicit Scharfetter-Gummel Continuity Solver Layer (ISG-FNO).

    Given an FNO-predicted 2D electrostatic potential psi(x, y), assembles the exact
    batched Scharfetter-Gummel M-matrix system A_SG(psi) * n = b_BC on the Silicon
    sub-domain and solves it via `torch.linalg.solve` (implicit differentiation!).

    Guarantees by mathematical construction:
      1. Strict positivity n(x, y) > 0 everywhere (M-matrix inverse >= 0)
      2. Exact Kirchhoff current conservation dId(x)/dx == 0 to machine precision
      3. Exact zero dark current at Vds = 0
    """

    def __init__(
        self,
        mu_n0: float = DEFAULT_MATERIALS.mu_n0,
        v_sat: float = DEFAULT_MATERIALS.v_sat,
    ):
        super().__init__()
        self.mu_n0 = mu_n0
        self.v_sat = v_sat

    def _mobility(self, e_abs: torch.Tensor) -> torch.Tensor:
        return self.mu_n0 / torch.sqrt(1.0 + (self.mu_n0 * e_abs / self.v_sat) ** 2)

    def forward(
        self,
        psi_si: torch.Tensor,
        n_src_bc: torch.Tensor,
        n_drn_bc: torch.Tensor,
        dx: float,
        dy: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Solve exact 2D SG continuity on Silicon body sub-grid (B, Nx, Ny_si).

        Args:
            psi_si: (B, Nx, Ny_si) predicted electrostatic potential in Silicon [V]
            n_src_bc: (B, Ny_si) ohmic source electron concentration [m^-3]
            n_drn_bc: (B, Ny_si) ohmic drain electron concentration [m^-3]
            dx: lateral spacing [m]
            dy: vertical spacing [m]

        Returns:
            n_si: (B, Nx, Ny_si) hard-conserved electron concentration [m^-3]
            id_profile: (B, Nx-1) spatially conserved channel current [uA/um]
        """
        bsz, nx, nys = psi_si.shape
        n_vars = nx * nys
        device = psi_si.device
        dtype = psi_si.dtype

        # Scale density by 1e24 m^-3 for numerical conditioning in float32/float64
        n_scale = 1.0e24
        psi64 = psi_si.to(torch.float64)

        A = torch.zeros((bsz, n_vars, n_vars), dtype=torch.float64, device=device)
        rhs = torch.zeros((bsz, n_vars), dtype=torch.float64, device=device)

        idx_grid = torch.arange(n_vars, device=device).reshape(nx, nys)

        # Ohmic Dirichlet boundaries at i = 0 (Source) and i = nx - 1 (Drain)
        src_ids = idx_grid[0, :]
        drn_ids = idx_grid[-1, :]
        A[:, src_ids, src_ids] = 1.0
        A[:, drn_ids, drn_ids] = 1.0
        rhs[:, src_ids] = n_src_bc.to(torch.float64) / n_scale
        rhs[:, drn_ids] = n_drn_bc.to(torch.float64) / n_scale

        # Interior nodes i in [1 .. nx - 2]: vectorized assembly over 4 neighbors
        int_i = slice(1, nx - 1)
        k_center = idx_grid[int_i, :].reshape(-1)  # ((nx-2)*nys,)

        # West (i - 1) & East (i + 1) edges
        for di in (-1, +1):
            nb_ids = idx_grid[1 + di : nx - 1 + di, :].reshape(-1)
            dpsi = (psi64[:, 1 + di : nx - 1 + di, :] - psi64[:, int_i, :]).reshape(bsz, -1)
            du = dpsi / V_T
            mu = self._mobility(torch.abs(dpsi) / dx)
            coeff = (mu * V_T * dy) / dx
            A[:, k_center, k_center] += coeff * torch_bernoulli(-du)
            A[:, k_center, nb_ids] -= coeff * torch_bernoulli(du)

        # South (j - 1) & North (j + 1) edges within Silicon
        if nys > 1:
            k_s = idx_grid[int_i, 1:].reshape(-1)
            nb_s = idx_grid[int_i, :-1].reshape(-1)
            dpsi_s = (psi64[:, int_i, :-1] - psi64[:, int_i, 1:]).reshape(bsz, -1)
            du_s = dpsi_s / V_T
            mu_s = self._mobility(torch.abs(dpsi_s) / dy)
            c_s = (mu_s * V_T * dx) / dy
            A[:, k_s, k_s] += c_s * torch_bernoulli(-du_s)
            A[:, k_s, nb_s] -= c_s * torch_bernoulli(du_s)

            k_n = idx_grid[int_i, :-1].reshape(-1)
            nb_n = idx_grid[int_i, 1:].reshape(-1)
            dpsi_n = (psi64[:, int_i, 1:] - psi64[:, int_i, :-1]).reshape(bsz, -1)
            du_n = dpsi_n / V_T
            mu_n = self._mobility(torch.abs(dpsi_n) / dy)
            c_n = (mu_n * V_T * dx) / dy
            A[:, k_n, k_n] += c_n * torch_bernoulli(-du_n)
            A[:, k_n, nb_n] -= c_n * torch_bernoulli(du_n)

        n_sol = torch.linalg.solve(A, rhs) * n_scale  # (B, n_vars)
        n_si64 = n_sol.reshape(bsz, nx, nys)

        # Compute exact lateral SG edge currents across all (nx - 1) cross-sections
        dpsi_x = psi64[:, 1:, :] - psi64[:, :-1, :]
        du_x = dpsi_x / V_T
        mu_x = self._mobility(torch.abs(dpsi_x) / dx)
        jx = (Q_E * mu_x * V_T / dx) * (
            n_si64[:, 1:, :] * torch_bernoulli(du_x) - n_si64[:, :-1, :] * torch_bernoulli(-du_x)
        )
        id_prof = -torch.sum(jx * dy, dim=-1)  # (B, nx-1) [A/m == uA/um], kept in float64 precision
        return n_si64.to(dtype), id_prof
