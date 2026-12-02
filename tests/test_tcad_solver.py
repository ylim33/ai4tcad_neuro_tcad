"""Unit tests for the 2D Scharfetter-Gummel Semiconductor TCAD solver."""

from pathlib import Path
import numpy as np
from neurotcad.tcad import (
    BOLTZMANN_SS_LIMIT_MV_DEC,
    DriftDiffusionSolver2D,
    NanosheetMOSFET,
    bernoulli,
    export_sentaurus_sde_deck,
    export_silvaco_atlas_deck,
    extract_device_metrics,
)


def test_bernoulli_accuracy_and_stability():
    """Verify Bernoulli function B(x) = x/(exp(x)-1) near 0 and at extremes."""
    assert np.isclose(bernoulli(0.0), 1.0, atol=1e-12)
    assert np.isclose(bernoulli(1e-7), 1.0 - 0.5e-7, atol=1e-12)
    assert np.isclose(bernoulli(1.0), 1.0 / (np.e - 1.0), rtol=1e-10)
    assert np.isclose(bernoulli(-100.0), 100.0, rtol=1e-10)
    assert bernoulli(100.0) >= 0.0 and bernoulli(100.0) < 1e-30


def test_2d_tcad_mosfet_physics():
    """Verify 2D GAA Nanosheet MOSFET convergence, monotonicity, and FoMs."""
    dev = NanosheetMOSFET(lg_nm=20.0, tsi_nm=6.0, tox_nm=2.0, nx=32, ny=18)
    solver = DriftDiffusionSolver2D(dev)
    vgs = np.array([0.0, 0.25, 0.5, 0.75])
    sols = solver.sweep_id_vgs(vgs, vds=0.70)

    ids = np.array([s.id_ua_per_um for s in sols])
    # Drain current must strictly increase with Vgs
    assert np.all(np.diff(ids) > 0.0)
    # On/Off ratio should exceed 10^5 for a nanoscale GAA nanosheet
    assert ids[-1] / ids[0] > 1e5
    # Current conservation across source and drain cuts
    assert all(s.current_conservation_err < 0.05 for s in sols)

    metrics = extract_device_metrics(vgs, ids)
    # Must strictly obey 300 K thermodynamic Boltzmann subthreshold limit (59.585 mV/dec)
    assert metrics.ss_mv_per_dec >= BOLTZMANN_SS_LIMIT_MV_DEC * 0.995
    assert metrics.ss_mv_per_dec <= 120.0
    assert 0.10 <= metrics.vth_v <= 0.65

    # Thermal equilibrium exactness: at Vds = 0, signed SG channel current vanishes
    eq_sol = solver.solve(vgs=0.50, vds=0.0)
    im = dev.nx // 2
    eq_curr = abs(float(-np.sum(eq_sol.jx[im, solver.mesh.si_mask[im, :]]) * solver.mesh.dy))
    assert eq_curr < 1e-12


def test_commercial_tcad_deck_bridge(tmp_path: Path):
    """Verify Sentaurus SDE and Silvaco Atlas deck parameterization."""
    root = Path(__file__).resolve().parent.parent
    dev = NanosheetMOSFET(lg_nm=18.5, tsi_nm=5.2, tox_nm=1.6)
    sde_out = export_sentaurus_sde_deck(
        dev, root / "tcad_decks/sentaurus/gaa_nanosheet_dvs.cmd", tmp_path / "opt_dvs.cmd"
    )
    atl_out = export_silvaco_atlas_deck(
        dev, root / "tcad_decks/silvaco/gaa_nanosheet_atlas.in", tmp_path / "opt_atlas.in"
    )
    assert "(define Lg    0.01850)" in sde_out.read_text(encoding="utf-8")
    assert "set lg=0.01850" in atl_out.read_text(encoding="utf-8")
