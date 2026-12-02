"""Numerical Verification Suite for 2D Scharfetter-Gummel TCAD & Zero-Shot FNO Super-Resolution.

Verifies fundamental physical & numerical invariants required in academic TCAD:
1. Thermal-equilibrium exact zero current: |Id(Vgs, Vds=0)| == 0 to machine precision
   (guaranteed by Scharfetter-Gummel discretization, unlike naive central differences).
2. 300 K Boltzmann thermodynamic subthreshold limit: SS >= (k_B*T/q)*ln(10) = 59.585 mV/dec.
3. Spatial mesh convergence across coarse (32x16), standard (48x24), and fine (64x32) grids.
4. Zero-shot FNO spatial super-resolution: evaluating a 48x24-trained PI-FNO directly on
   an unseen 72x36 fine mesh without retraining.
"""

from dataclasses import dataclass
import numpy as np
import torch

from neurotcad.constants import K_B, Q_E, T_REF
from neurotcad.tcad.device import NanosheetMOSFET
from neurotcad.tcad.metrics import extract_device_metrics
from neurotcad.tcad.solver import DriftDiffusionSolver2D
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from neurotcad.ai.fno import PhysicsInformedFNO2d

BOLTZMANN_SS_LIMIT_MV_DEC: float = (K_B * T_REF / Q_E) * np.log(10.0) * 1000.0  # 59.585 mV/dec


@dataclass
class MeshConvergencePoint:
    nx: int
    ny: int
    vth_v: float
    ss_mv_dec: float
    ion_ua_um: float
    equil_leakage_a_m: float


def run_mesh_convergence_study(
    lg_nm: float = 24.0,
    tsi_nm: float = 7.0,
    tox_nm: float = 2.2,
    grids: tuple[tuple[int, int], ...] = ((32, 16), (48, 24), (64, 32)),
) -> list[MeshConvergencePoint]:
    """Quantify spatial discretization convergence across progressive 2D meshes."""
    vgs = np.linspace(0.0, 0.80, 13)
    results: list[MeshConvergencePoint] = []

    for nx, ny in grids:
        dev = NanosheetMOSFET(lg_nm=lg_nm, tsi_nm=tsi_nm, tox_nm=tox_nm, nx=nx, ny=ny)
        solver = DriftDiffusionSolver2D(dev)

        # Check Vds = 0 thermal-equilibrium exactness
        eq_sol = solver.solve(vgs=0.50, vds=0.0)
        # Recompute raw signed mid-channel current at Vds=0
        im = nx // 2
        eq_curr = abs(float(-np.sum(eq_sol.jx[im, solver.mesh.si_mask[im, :]]) * solver.mesh.dy))

        sols = solver.sweep_id_vgs(vgs, vds=0.70)
        ids = np.array([s.id_ua_per_um for s in sols])
        m = extract_device_metrics(vgs, ids)
        results.append(
            MeshConvergencePoint(
                nx=nx,
                ny=ny,
                vth_v=m.vth_v,
                ss_mv_dec=m.ss_mv_per_dec,
                ion_ua_um=m.i_on_ua_per_um,
                equil_leakage_a_m=eq_curr,
            )
        )
    return results


@torch.no_grad()
def evaluate_zeroshot_superresolution(
    model: "PhysicsInformedFNO2d",
    lg_nm: float = 24.0,
    tsi_nm: float = 7.0,
    tox_nm: float = 2.2,
    fine_nx: int = 72,
    fine_ny: int = 36,
    vgs: float = 0.80,
    vds: float = 0.70,
) -> dict[str, float]:
    """Evaluate a coarse-trained (48x24) PI-FNO zero-shot on a fine (72x36) TCAD mesh."""
    from neurotcad.ai.trainer import build_input_tensor

    model.eval()
    fine_dev = NanosheetMOSFET(lg_nm=lg_nm, tsi_nm=tsi_nm, tox_nm=tox_nm, nx=fine_nx, ny=fine_ny)
    fine_solver = DriftDiffusionSolver2D(fine_dev)
    gt_sol = fine_solver.solve(vgs=vgs, vds=vds)

    x_fine = torch.from_numpy(build_input_tensor(fine_solver.mesh, vgs, vds)[None, ...])
    psi_pred_t, logn_pred_t, _ = model(x_fine)

    psi_pred = psi_pred_t[0, 0].numpy()
    logn_pred = logn_pred_t[0, 0].numpy()

    psi_rel_l2 = float(
        np.linalg.norm(psi_pred - gt_sol.psi) / (np.linalg.norm(gt_sol.psi) + 1e-12)
    )
    ni = fine_dev.materials.n_i
    si = fine_solver.mesh.si_mask
    logn_gt = np.where(si, np.log10(np.maximum(gt_sol.n, 1e-10) / ni) / 10.0, 0.0)
    n_rel_l2 = float(
        np.linalg.norm((logn_pred - logn_gt) * si) / (np.linalg.norm(logn_gt * si) + 1e-12)
    )

    return {
        "fine_grid": f"{fine_nx}x{fine_ny}",
        "zeroshot_psi_rel_l2_pct": round(psi_rel_l2 * 100.0, 2),
        "zeroshot_logn_rel_l2_pct": round(n_rel_l2 * 100.0, 2),
    }
