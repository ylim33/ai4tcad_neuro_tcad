"""Unit tests for Neural-BSIM compact model, Verilog-A export, and CMOS circuits."""

from pathlib import Path
import numpy as np
from neurotcad.circuit import (
    CMOSCircuitSimulator,
    export_veriloga,
    train_compact_model,
)


def _synthetic_mosfet_iv():
    vgs_g = np.linspace(0.0, 0.8, 9)
    vds_g = np.linspace(0.05, 0.75, 6)
    vg_m, vd_m = np.meshgrid(vgs_g, vds_g, indexing="ij")
    vth = 0.30
    # Smooth synthetic MOSFET I-V for fast unit testing
    sub = 1e-4 * np.exp((vg_m - vth) / 0.030)
    on = 2500.0 * np.maximum(vg_m - vth, 0.0) ** 1.4
    id_m = (sub * on / (sub + on + 1e-12) + 1e-6 * np.exp(vg_m / 0.04)) * np.tanh(vd_m / 0.08)
    return vg_m.ravel(), vd_m.ravel(), id_m.ravel()


def test_compact_model_veriloga_and_circuit(tmp_path: Path):
    """Verify NeuralCompactModel training, Vds=0 zero crossing, Verilog-A, and CMOS RO."""
    import torch

    torch.manual_seed(42)
    vg, vd, id_vals = _synthetic_mosfet_iv()
    model, rmse = train_compact_model(vg, vd, id_vals, hidden_dim=8, epochs=400)
    assert rmse < 0.35
    # Exact zero current at Vds = 0
    assert abs(float(model.predict_np(0.7, 0.0))) < 1e-12

    va_path = export_veriloga(model, tmp_path / "test_nmos.va", module_name="test_gaa")
    va_text = va_path.read_text(encoding="utf-8")
    assert "module test_gaa(d, g, s);" in va_text
    assert "I(d, s) <+ id_val;" in va_text
    assert "parameter integer TYPE = 1" in va_text

    sim = CMOSCircuitSimulator(model, vdd=0.75, c_load_ff=1.5)
    inv = sim.simulate_inverter(n_vtc=41)
    assert 0.20 < inv.vm_v < 0.55
    assert inv.peak_gain > 2.0
    assert inv.tpd_ps > 0.0

    ro = sim.simulate_ring_oscillator(t_end_ps=220.0, n_points=400)
    assert ro.v_nodes.shape == (3, 400)
    assert ro.freq_ghz > 0.0
