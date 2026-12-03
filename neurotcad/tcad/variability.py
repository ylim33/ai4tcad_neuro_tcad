"""Atomistic Process Variability Modeling: RDF, WFV, and LER for Sub-5nm GAA Nanosheets.

Models the three dominant intrinsic statistical variability sources at advanced nodes:
1. Random Dopant Fluctuation (RDF): Poisson discrete atomistic counting noise in each
   3D control volume dV = dx * dy * W_eff.
2. Metal-Gate Workfunction Variation (WFV): Random TiN grain orientations (<100>: 4.40 eV,
   p=0.40; <111>: 4.60 eV, p=0.60) segmented at grain size L_grain ~ 5 nm.
3. Line-Edge Roughness (LER): Stochastic gate-length variation dLg ~ N(0, sigma_LER^2).
"""

from dataclasses import dataclass
import numpy as np
import torch

from typing import TYPE_CHECKING

from neurotcad.tcad.device import DeviceMesh, NanosheetMOSFET
from neurotcad.tcad.solver import DriftDiffusionSolver2D

if TYPE_CHECKING:
    from neurotcad.ai.fno import PhysicsInformedFNO2d


@dataclass
class VariabilitySummary:
    """Statistical summary of Monte Carlo transistor variability ensemble."""

    n_devices: int
    vth_mean_mv: float
    vth_std_mv: float
    log_ioff_mean: float
    log_ioff_std_dec: float
    ion_mean_ua_um: float
    ion_cv_pct: float
    fno_ensemble_time_s: float
    est_tcad_ensemble_time_s: float


def apply_atomistic_rdf(
    mesh: DeviceMesh,
    rng: np.random.Generator,
    w_eff_nm: float = 25.0,
) -> np.ndarray:
    """Sample discrete Poisson atomistic dopant counts in each Silicon control volume."""
    dv_m3 = mesh.dx * mesh.dy * (w_eff_nm * 1e-9)
    nd_cont = np.maximum(mesh.n_net, 0.0)
    na_cont = np.maximum(-mesh.n_net, 0.0)

    # Expected number of donor & acceptor impurity atoms per mesh cell
    lam_d = nd_cont * dv_m3
    lam_a = na_cont * dv_m3

    # Exact Poisson sampling for lam < 1e4, Gaussian approximation for degenerate S/D
    k_d = np.where(
        lam_d < 1e4,
        rng.poisson(np.minimum(lam_d, 1e4)),
        np.maximum(np.round(lam_d + np.sqrt(lam_d) * rng.standard_normal(lam_d.shape)), 0.0),
    )
    k_a = np.where(
        lam_a < 1e4,
        rng.poisson(np.minimum(lam_a, 1e4)),
        np.maximum(np.round(lam_a + np.sqrt(lam_a) * rng.standard_normal(lam_a.shape)), 0.0),
    )
    return np.where(mesh.si_mask, (k_d - k_a) / dv_m3, 0.0)


def sample_wfv_shift_v(
    lg_nm: float,
    w_eff_nm: float,
    rng: np.random.Generator,
    grain_size_nm: float = 5.0,
    delta_wf_ev: float = 0.20,
    prob_low_wf: float = 0.40,
) -> float:
    """Sample effective gate workfunction shift from discrete TiN metal grains (top + bottom)."""
    # Number of independent grains across top + bottom gate area = 2 * Lg * W_eff / A_grain
    n_grains = max(int(round(2.0 * lg_nm * w_eff_nm / (grain_size_nm ** 2))), 2)
    k_low = rng.binomial(n_grains, prob_low_wf)
    mean_low = n_grains * prob_low_wf
    # Shift relative to nominal workfunction [V]
    return float(((mean_low - k_low) / n_grains) * delta_wf_ev)


def run_tcad_single_rdf_wfv(
    base_dev: NanosheetMOSFET,
    rng: np.random.Generator,
    w_eff_nm: float = 25.0,
    sigma_ler_nm: float = 0.8,
) -> tuple[float, float, np.ndarray]:
    """Run one ground-truth 2D TCAD solve with atomistic RDF + WFV + LER."""
    dlg = float(np.clip(rng.normal(0.0, sigma_ler_nm), -2.5, 2.5))
    dev_i = NanosheetMOSFET(
        lg_nm=max(base_dev.lg_nm + dlg, 14.0),
        tsi_nm=base_dev.tsi_nm,
        tox_nm=base_dev.tox_nm,
        nx=base_dev.nx,
        ny=base_dev.ny,
    )
    solver = DriftDiffusionSolver2D(dev_i)
    solver.mesh.n_net = apply_atomistic_rdf(solver.mesh, rng, w_eff_nm=w_eff_nm)
    dwf = sample_wfv_shift_v(dev_i.lg_nm, w_eff_nm, rng)

    sol_off = solver.solve(vgs=0.0 - dwf, vds=0.70)
    sol_on = solver.solve(vgs=0.80 - dwf, vds=0.70, init_sol=sol_off)
    return sol_off.id_ua_per_um, sol_on.id_ua_per_um, solver.mesh.n_net


@torch.no_grad()
def run_pifno_variability_monte_carlo(
    model: "PhysicsInformedFNO2d",
    lg_nm: float = 20.0,
    tsi_nm: float = 6.0,
    tox_nm: float = 1.9,
    n_devices: int = 300,
    w_eff_nm: float = 25.0,
    sigma_ler_nm: float = 0.8,
    tcad_ms_per_bias: float = 860.0,
    seed: int = 42,
) -> tuple[VariabilitySummary, dict[str, np.ndarray]]:
    """Evaluate a 300-device atomistic RDF+WFV+LER Monte Carlo ensemble via PI-FNO."""
    import time
    from neurotcad.ai.trainer import build_input_tensor

    model.eval()
    rng = np.random.default_rng(seed)
    vgs_grid = np.linspace(0.0, 0.80, 9)

    t0 = time.perf_counter()
    vth_list, log_ioff_list, ion_list = [], [], []
    all_curves = np.zeros((n_devices, len(vgs_grid)), dtype=np.float64)

    for idx in range(n_devices):
        dlg = float(np.clip(rng.normal(0.0, sigma_ler_nm), -2.5, 2.5))
        dev_i = NanosheetMOSFET(
            lg_nm=max(lg_nm + dlg, 14.0), tsi_nm=tsi_nm, tox_nm=tox_nm, nx=48, ny=24
        )
        mesh_i = dev_i.build_mesh()
        mesh_i.n_net = apply_atomistic_rdf(mesh_i, rng, w_eff_nm=w_eff_nm)
        dwf = sample_wfv_shift_v(dev_i.lg_nm, w_eff_nm, rng)

        batch_np = np.stack(
            [build_input_tensor(mesh_i, float(vg - dwf), 0.70) for vg in vgs_grid], axis=0
        )
        _, _, log_id_t = model(torch.from_numpy(batch_np))
        lid = log_id_t[:, 0].numpy()
        id_curve = np.power(10.0, lid)
        all_curves[idx] = id_curve

        # Constant-current Vth at 1 uA/um (log10 Id == 0.0)
        vth_i = float(np.interp(0.0, lid, vgs_grid)) * 1e3
        vth_list.append(vth_i)
        log_ioff_list.append(float(lid[0]))
        ion_list.append(float(id_curve[-1]))

    elapsed = time.perf_counter() - t0
    vth_arr = np.array(vth_list)
    lioff_arr = np.array(log_ioff_list)
    ion_arr = np.array(ion_list)

    est_tcad_s = n_devices * len(vgs_grid) * (tcad_ms_per_bias * 1e-3)
    summary = VariabilitySummary(
        n_devices=n_devices,
        vth_mean_mv=round(float(np.mean(vth_arr)), 2),
        vth_std_mv=round(float(np.std(vth_arr)), 2),
        log_ioff_mean=round(float(np.mean(lioff_arr)), 3),
        log_ioff_std_dec=round(float(np.std(lioff_arr)), 3),
        ion_mean_ua_um=round(float(np.mean(ion_arr)), 2),
        ion_cv_pct=round(float(np.std(ion_arr) / (np.mean(ion_arr) + 1e-9) * 100.0), 2),
        fno_ensemble_time_s=round(elapsed, 3),
        est_tcad_ensemble_time_s=round(est_tcad_s, 1),
    )
    return summary, {
        "vgs": vgs_grid,
        "curves": all_curves,
        "vth_mv": vth_arr,
        "ion_ua_um": ion_arr,
        "sample_rdf_nnet": mesh_i.n_net,
        "sample_si_mask": mesh_i.si_mask,
    }
