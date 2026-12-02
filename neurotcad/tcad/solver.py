"""2D Self-Consistent Poisson + Scharfetter-Gummel Drift-Diffusion TCAD Solver.

Implements:
- Finite-Volume Method (FVM) 2D nonlinear Poisson equation with harmonic-mean
  dielectric permittivity across Si / High-k HfO2 interfaces.
- Damped Newton-Raphson inner loop with exact sparse analytical Jacobian.
- Scharfetter-Gummel discretization of the 2D electron continuity equation
  with Caughey-Thomas high-field velocity saturation and SRH recombination.
- Self-consistent Gummel outer loop with warm-start bias continuation.
"""

from dataclasses import dataclass
import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from neurotcad.constants import Q_E, V_T
from neurotcad.tcad.device import DeviceMesh, NanosheetMOSFET


def bernoulli(x: np.ndarray | float) -> np.ndarray:
    """Numerically stable Bernoulli function B(x) = x / (exp(x) - 1).

    Uses 4th-order Taylor expansion for |x| < 1e-4 and asymptotic bounds
    for large |x| to avoid overflow/underflow in Scharfetter-Gummel fluxes.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x_arr)

    small = np.abs(x_arr) < 1e-4
    large_pos = x_arr > 50.0
    large_neg = x_arr < -50.0
    mid = ~(small | large_pos | large_neg)

    xs = x_arr[small]
    out[small] = 1.0 - 0.5 * xs + (xs ** 2) / 12.0 - (xs ** 4) / 720.0
    out[large_pos] = x_arr[large_pos] * np.exp(-x_arr[large_pos])
    out[large_neg] = -x_arr[large_neg]
    xm = x_arr[mid]
    out[mid] = xm / np.expm1(xm)
    return out


@dataclass
class TCADSolution:
    """Full 2D physical field solution and terminal currents at a single bias point."""

    vgs: float
    vds: float
    psi: np.ndarray           # Electrostatic potential [V], shape (nx, ny)
    n: np.ndarray             # Electron concentration [m^-3], shape (nx, ny)
    p: np.ndarray             # Hole concentration [m^-3], shape (nx, ny)
    phi_n: np.ndarray         # Electron quasi-Fermi potential [V], shape (nx, ny)
    ex: np.ndarray            # Lateral electric field Ex = -dpsi/dx [V/m]
    ey: np.ndarray            # Vertical electric field Ey = -dpsi/dy [V/m]
    e_mag: np.ndarray         # Electric field magnitude |E| [V/m]
    jx: np.ndarray            # Lateral electron current density [A/m^2]
    jy: np.ndarray            # Vertical electron current density [A/m^2]
    id_a_per_m: float         # Drain current per unit gate width [A/m]
    converged: bool
    gummel_iters: int
    solve_time_s: float
    current_conservation_err: float

    @property
    def id_ua_per_um(self) -> float:
        """Drain current normalized to uA/um (numerically identical to A/m)."""
        return self.id_a_per_m


class DriftDiffusionSolver2D:
    """Self-consistent 2D Poisson + Scharfetter-Gummel Drift-Diffusion solver."""

    def __init__(self, device: NanosheetMOSFET):
        self.device = device
        self.mesh: DeviceMesh = device.build_mesh()
        self.mat = device.materials
        self._precompute_poisson_laplacian()

    def _precompute_poisson_laplacian(self) -> None:
        """Assemble the constant FVM 2D dielectric operator -div(eps * grad(psi))."""
        m = self.mesh
        nx, ny = m.shape
        dx, dy = m.dx, m.dy
        eps = m.eps
        n_nodes = nx * ny

        # Harmonic mean permittivity at cell faces for exact flux continuity
        eps_x = 2.0 * eps[:-1, :] * eps[1:, :] / (eps[:-1, :] + eps[1:, :])
        eps_y = 2.0 * eps[:, :-1] * eps[:, 1:] / (eps[:, :-1] + eps[:, 1:])

        rows, cols, vals = [], [], []
        self.dirichlet_mask = m.gate_mask | m.source_mask | m.drain_mask

        # Dual control volume cell area (half on boundaries, quarter on corners)
        cell_wx = np.full(nx, dx)
        cell_wx[0] = 0.5 * dx
        cell_wx[-1] = 0.5 * dx
        cell_wy = np.full(ny, dy)
        cell_wy[0] = 0.5 * dy
        cell_wy[-1] = 0.5 * dy
        self.cell_area = np.outer(cell_wx, cell_wy)

        for i in range(nx):
            for j in range(ny):
                idx = i * ny + j
                if self.dirichlet_mask[i, j]:
                    rows.append(idx)
                    cols.append(idx)
                    vals.append(1.0)
                    continue

                diag = 0.0
                # West neighbor (i-1, j)
                if i > 0:
                    w = eps_x[i - 1, j] * cell_wy[j] / dx
                    rows.append(idx)
                    cols.append((i - 1) * ny + j)
                    vals.append(-w)
                    diag += w
                # East neighbor (i+1, j)
                if i < nx - 1:
                    w = eps_x[i, j] * cell_wy[j] / dx
                    rows.append(idx)
                    cols.append((i + 1) * ny + j)
                    vals.append(-w)
                    diag += w
                # South neighbor (i, j-1)
                if j > 0:
                    w = eps_y[i, j - 1] * cell_wx[i] / dy
                    rows.append(idx)
                    cols.append(i * ny + (j - 1))
                    vals.append(-w)
                    diag += w
                # North neighbor (i, j+1)
                if j < ny - 1:
                    w = eps_y[i, j] * cell_wx[i] / dy
                    rows.append(idx)
                    cols.append(i * ny + (j + 1))
                    vals.append(-w)
                    diag += w

                rows.append(idx)
                cols.append(idx)
                vals.append(diag)

        self.L_poisson = sp.csr_matrix((vals, (rows, cols)), shape=(n_nodes, n_nodes))

        # Silicon sub-mesh indexing for Scharfetter-Gummel continuity equation
        self.si_indices = np.argwhere(m.si_mask)
        self.si_grid_to_sub = np.full((nx, ny), -1, dtype=np.int32)
        for k, (i, j) in enumerate(self.si_indices):
            self.si_grid_to_sub[i, j] = k
        self.n_si = len(self.si_indices)

    def _ohmic_equilibrium(self, n_net: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute charge-neutrality electron density and built-in potential."""
        ni = self.mat.n_i
        n0 = 0.5 * (n_net + np.sqrt(n_net ** 2 + 4.0 * ni ** 2))
        psi_bi = V_T * np.log(np.maximum(n0, 1e-30) / ni)
        return n0, psi_bi

    def _build_dirichlet_values(self, vgs: float, vds: float) -> tuple[np.ndarray, np.ndarray]:
        """Return boundary values for potential psi_bc and ohmic electron density n_bc."""
        m = self.mesh
        n0, psi_bi = self._ohmic_equilibrium(m.n_net)
        psi_bc = np.zeros(m.shape, dtype=np.float64)
        psi_bc[m.gate_mask] = vgs - self.mat.phi_ms
        psi_bc[m.source_mask] = psi_bi[m.source_mask]
        psi_bc[m.drain_mask] = psi_bi[m.drain_mask] + vds
        return psi_bc, n0

    def _solve_nonlinear_poisson(
        self,
        psi_init: np.ndarray,
        phi_n: np.ndarray,
        psi_bc: np.ndarray,
        max_iter: int = 25,
        tol: float = 1e-7,
    ) -> np.ndarray:
        """Solve nonlinear 2D Poisson equation for fixed quasi-Fermi potential phi_n."""
        m = self.mesh
        ni = self.mat.n_i
        si_flat = m.si_mask.ravel()
        dir_flat = self.dirichlet_mask.ravel()
        free_si = si_flat & (~dir_flat)
        area_flat = self.cell_area.ravel()
        nnet_flat = m.n_net.ravel()
        phi_n_flat = phi_n.ravel()
        bc_flat = psi_bc.ravel()

        psi = psi_init.ravel().copy()
        psi[dir_flat] = bc_flat[dir_flat]

        for _ in range(max_iter):
            # Clamp exponential arguments for overflow safety
            arg_n = np.clip((psi - phi_n_flat) / V_T, -60.0, 60.0)
            arg_p = np.clip(-psi / V_T, -60.0, 60.0)

            n_vec = np.where(si_flat, ni * np.exp(arg_n), 0.0)
            p_vec = np.where(si_flat, ni * np.exp(arg_p), 0.0)

            # Residual: L*psi - q * Area * (p - n + N_net) = 0
            rhs_charge = Q_E * area_flat * (p_vec - n_vec + nnet_flat)
            res = self.L_poisson @ psi - np.where(free_si, rhs_charge, 0.0)
            res[dir_flat] = psi[dir_flat] - bc_flat[dir_flat]

            # Exact diagonal Jacobian contribution from carrier densities
            d_diag = np.where(
                free_si,
                Q_E * area_flat * (p_vec + n_vec) / V_T,
                0.0,
            )
            J = self.L_poisson + sp.diags(d_diag, format="csr")
            delta = spla.spsolve(J, -res)

            # Damped Newton step (max 6*V_T per iteration)
            max_step = np.max(np.abs(delta))
            if max_step > 6.0 * V_T:
                delta *= (6.0 * V_T) / max_step

            psi += delta
            if max_step < tol:
                break

        return psi.reshape(m.shape)

    def _caughey_thomas_mobility(self, e_field_edge: float) -> float:
        """High-field velocity-saturated electron mobility [m^2/(V*s)]."""
        mu0 = self.mat.mu_n0
        vsat = self.mat.v_sat
        beta = self.mat.beta_mob
        return mu0 / ((1.0 + (mu0 * abs(e_field_edge) / vsat) ** beta) ** (1.0 / beta))

    def _solve_electron_continuity(
        self,
        psi: np.ndarray,
        n_bc: np.ndarray,
        p: np.ndarray,
        vds: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
        """Solve 2D Scharfetter-Gummel continuity via cancellation-free defect correction.

        Decomposes electron concentration as n = n_ref + delta_n, where
        n_ref(x, y) = n_i * exp((psi(x, y) - phi_lin(x)) / V_T) with linear ramp
        phi_lin(x) = Vds * (x / L_total) matching both Source (0) and Drain (Vds)
        Dirichlet contacts. Using the exact algebraic identity:
            n_ref,b * B(du) - n_ref,a * B(-du) == n_ref,a * B(-du) * expm1(-d_phi_lin / V_T)
        eliminates O(10^4 A/m) IEEE-754 drift-vs-diffusion catastrophic cancellation as
        Vds -> 0 while preserving full M-matrix conditioning at high Vds.
        """
        m = self.mesh
        nx, ny = m.shape
        dx, dy = m.dx, m.dy
        ni = self.mat.n_i
        n_si = self.n_si

        phi_lin = vds * (m.X / self.device.l_total)
        n_ref = np.where(
            m.si_mask,
            ni * np.exp(np.clip((psi - phi_lin) / V_T, -60.0, 60.0)),
            0.0,
        )
        # Ensure exact boundary consistency with n_bc on ohmic contacts
        n_ref[m.source_mask] = n_bc[m.source_mask]
        n_ref[m.drain_mask] = n_bc[m.drain_mask]

        rows, cols, vals = [], [], []
        rhs = np.zeros(n_si, dtype=np.float64)

        for k, (i, j) in enumerate(self.si_indices):
            if m.source_mask[i, j] or m.drain_mask[i, j]:
                rows.append(k)
                cols.append(k)
                vals.append(1.0)
                rhs[k] = 0.0
                continue

            diag = 0.0
            res_flux = 0.0
            neighbors = [
                (i - 1, j, dx, dy),
                (i + 1, j, dx, dy),
                (i, j - 1, dy, dx),
                (i, j + 1, dy, dx),
            ]
            for ni_idx, nj_idx, dist, width in neighbors:
                if 0 <= ni_idx < nx and 0 <= nj_idx < ny and m.si_mask[ni_idx, nj_idx]:
                    kn = self.si_grid_to_sub[ni_idx, nj_idx]
                    dpsi = psi[ni_idx, nj_idx] - psi[i, j]
                    du = dpsi / V_T
                    mu_edge = self._caughey_thomas_mobility(dpsi / dist)
                    d_edge = mu_edge * V_T
                    coeff = (d_edge * width) / dist

                    b_neg = float(bernoulli(-du))
                    b_pos = float(bernoulli(du))
                    diag += coeff * b_neg
                    rows.append(k)
                    cols.append(kn)
                    vals.append(-coeff * b_pos)

                    # Cancellation-free outward particle flux of n_ref from k -> kn:
                    # coeff * (n_ref[k]*B(-du) - n_ref[kn]*B(du))
                    #   == -coeff * n_ref[k] * B(-du) * expm1(-(phi_lin[kn] - phi_lin[k]) / V_T)
                    dphi_lin = phi_lin[ni_idx, nj_idx] - phi_lin[i, j]
                    res_flux += -coeff * n_ref[i, j] * b_neg * float(np.expm1(-dphi_lin / V_T))

            # Cancellation-free SRH recombination: n*p - ni^2 = p*delta_n + ni^2*expm1(-phi_lin/V_T)
            denom_srh = self.mat.tau_p * (n_bc[i, j] + ni) + self.mat.tau_n * (p[i, j] + ni)
            area = self.cell_area[i, j]
            res_srh = 0.0
            if denom_srh > 0.0:
                diag += area * (p[i, j] / denom_srh)
                res_srh = area * ((ni ** 2) * float(np.expm1(-phi_lin[i, j] / V_T)) / denom_srh)

            rhs[k] = -(res_flux + res_srh)
            rows.append(k)
            cols.append(k)
            vals.append(diag)

        A_n = sp.csr_matrix((vals, (rows, cols)), shape=(n_si, n_si))
        dn_sub = spla.spsolve(A_n, rhs)

        dn_full = np.zeros((nx, ny), dtype=np.float64)
        n_full = np.zeros((nx, ny), dtype=np.float64)
        for k, (i, j) in enumerate(self.si_indices):
            dn_full[i, j] = dn_sub[k]
            n_full[i, j] = max(n_ref[i, j] + dn_sub[k], 1e-10)

        # Cancellation-free 2D Scharfetter-Gummel current density field Jx, Jy [A/m^2]
        jx = np.zeros((nx, ny), dtype=np.float64)
        jy = np.zeros((nx, ny), dtype=np.float64)

        for i in range(nx - 1):
            for j in range(ny):
                if m.si_mask[i, j] and m.si_mask[i + 1, j]:
                    dpsi = psi[i + 1, j] - psi[i, j]
                    du = dpsi / V_T
                    mu_edge = self._caughey_thomas_mobility(dpsi / dx)
                    d_edge = mu_edge * V_T
                    b_pos = float(bernoulli(du))
                    b_neg = float(bernoulli(-du))
                    dphi_lin = phi_lin[i + 1, j] - phi_lin[i, j]
                    flux_ref = n_ref[i, j] * b_neg * float(np.expm1(-dphi_lin / V_T))
                    flux_dn = dn_full[i + 1, j] * b_pos - dn_full[i, j] * b_neg
                    jx[i, j] = (Q_E * d_edge / dx) * (flux_ref + flux_dn)

        jx[-1, :] = jx[-2, :]

        for i in range(nx):
            for j in range(ny - 1):
                if m.si_mask[i, j] and m.si_mask[i, j + 1]:
                    dpsi = psi[i, j + 1] - psi[i, j]
                    du = dpsi / V_T
                    mu_edge = self._caughey_thomas_mobility(dpsi / dy)
                    d_edge = mu_edge * V_T
                    b_pos = float(bernoulli(du))
                    b_neg = float(bernoulli(-du))
                    jy[i, j] = (Q_E * d_edge / dy) * (
                        dn_full[i, j + 1] * b_pos - dn_full[i, j] * b_neg
                    )

        i_mid = (nx - 1) // 2
        i_src_cut = 1
        i_drn_cut = nx - 3
        id_mid = float(-np.sum(jx[i_mid, m.si_mask[i_mid, :]]) * dy)
        id_src = float(-np.sum(jx[i_src_cut, m.si_mask[i_src_cut, :]]) * dy)
        id_drn = float(-np.sum(jx[i_drn_cut, m.si_mask[i_drn_cut, :]]) * dy)

        denom = max(abs(id_mid), 1e-30)
        cons_err = 0.0 if abs(id_mid) < 1e-25 else abs(id_src - id_drn) / denom
        return n_full, jx, jy, max(id_mid, 1e-20), cons_err

    def solve(
        self,
        vgs: float,
        vds: float,
        init_sol: TCADSolution | None = None,
        max_gummel: int = 35,
        tol: float = 1e-5,
        damping: float = 0.65,
    ) -> TCADSolution:
        """Solve coupled 2D Poisson + Drift-Diffusion at bias (Vgs, Vds)."""
        t0 = time.perf_counter()
        m = self.mesh
        ni = self.mat.n_i
        psi_bc, n0 = self._build_dirichlet_values(vgs, vds)

        if init_sol is not None:
            psi = init_sol.psi.copy()
            phi_n = init_sol.phi_n.copy()
        else:
            # Smooth initial guess: linear ramp of quasi-Fermi potential from 0 to Vds
            x_norm = m.X / self.device.l_total
            phi_n = vds * x_norm
            _, psi_bi = self._ohmic_equilibrium(m.n_net)
            psi = np.where(m.si_mask, psi_bi + phi_n, vgs - self.mat.phi_ms)

        converged = False
        gummel_iters = 0
        n_field = n0.copy()
        p_field = np.zeros_like(n0)
        jx = np.zeros_like(psi)
        jy = np.zeros_like(psi)
        id_val = 1e-20
        cons_err = 0.0

        for it in range(1, max_gummel + 1):
            gummel_iters = it
            psi_new = self._solve_nonlinear_poisson(psi, phi_n, psi_bc)
            diff_psi = float(np.max(np.abs(psi_new - psi)))

            if it == 1:
                psi = psi_new
            else:
                psi = (1.0 - damping) * psi + damping * psi_new

            p_field = np.where(
                m.si_mask,
                ni * np.exp(np.clip(-psi / V_T, -60.0, 60.0)),
                0.0,
            )

            n_field, jx, jy, id_val, cons_err = self._solve_electron_continuity(
                psi, n0, p_field, vds=vds
            )

            # Update electron quasi-Fermi potential inside Silicon
            phi_n_new = np.where(
                m.si_mask,
                psi - V_T * np.log(np.maximum(n_field, 1e-10) / ni),
                phi_n,
            )
            phi_n = (1.0 - damping) * phi_n + damping * phi_n_new

            if it >= 3 and diff_psi < tol:
                converged = True
                break

        # Compute electric field E = -grad(psi)
        dpsi_dx = np.gradient(psi, m.dx, axis=0)
        dpsi_dy = np.gradient(psi, m.dy, axis=1)
        ex = -dpsi_dx
        ey = -dpsi_dy
        e_mag = np.sqrt(ex ** 2 + ey ** 2)

        elapsed = time.perf_counter() - t0
        return TCADSolution(
            vgs=vgs,
            vds=vds,
            psi=psi,
            n=n_field,
            p=p_field,
            phi_n=phi_n,
            ex=ex,
            ey=ey,
            e_mag=e_mag,
            jx=jx,
            jy=jy,
            id_a_per_m=id_val,
            converged=converged,
            gummel_iters=gummel_iters,
            solve_time_s=elapsed,
            current_conservation_err=cons_err,
        )

    def sweep_id_vgs(
        self,
        vgs_values: np.ndarray | list[float],
        vds: float,
    ) -> list[TCADSolution]:
        """Run a warm-started transfer characteristic sweep Id(Vgs) at fixed Vds."""
        solutions: list[TCADSolution] = []
        prev: TCADSolution | None = None
        for vgs in vgs_values:
            sol = self.solve(float(vgs), float(vds), init_sol=prev)
            solutions.append(sol)
            prev = sol
        return solutions

    def sweep_id_vds(
        self,
        vgs: float,
        vds_values: np.ndarray | list[float],
    ) -> list[TCADSolution]:
        """Run a warm-started output characteristic sweep Id(Vds) at fixed Vgs."""
        solutions: list[TCADSolution] = []
        prev: TCADSolution | None = None
        for vds in vds_values:
            sol = self.solve(float(vgs), float(vds), init_sol=prev)
            solutions.append(sol)
            prev = sol
        return solutions
