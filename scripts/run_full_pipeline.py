"""End-to-End NeuroTCAD DTCO Pipeline:
1. 2D Scharfetter-Gummel TCAD Characterization (Baseline GAA Nanosheet MOSFET)
2. Multi-Geometry TCAD Dataset Generation & PI-FNO Surrogate Training
3. Speedup & Accuracy Benchmark (TCAD vs. PI-FNO)
4. Differentiable Inverse TCAD Design -> TCAD Verification of AI-Optimized Device
5. Neural-BSIM Compact Modeling & Industry-Standard Verilog-A (.va) Export
6. Circuit-Level DTCO Evaluation (CMOS Inverter VTC & 3-Stage Ring Oscillator)
7. Publication-Quality 300-DPI Figure Generation (assets/*.png)
"""

import json
from pathlib import Path
import time
import numpy as np
import torch
from torch.utils.data import random_split
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from neurotcad.tcad import (
    BOLTZMANN_SS_LIMIT_MV_DEC,
    DriftDiffusionSolver2D,
    NanosheetMOSFET,
    evaluate_zeroshot_superresolution,
    export_sentaurus_sde_deck,
    export_silvaco_atlas_deck,
    extract_device_metrics,
    run_mesh_convergence_study,
)
from neurotcad.ai import (
    DifferentiableInverseDesigner,
    PIFNOTrainer,
    PhysicsInformedFNO2d,
    TCADDataset,
    build_input_tensor,
)
from neurotcad.circuit import (
    CMOSCircuitSimulator,
    export_veriloga,
    train_compact_model,
)

# IEEE Transactions publication typography
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif", "Times New Roman"],
        "mathtext.fontset": "stix",
        "font.size": 10,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.linewidth": 0.9,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "axes.grid": True,
        "grid.alpha": 0.24,
        "grid.linestyle": "--",
        "legend.framealpha": 0.94,
        "legend.edgecolor": "#cccccc",
        "figure.dpi": 150,
    }
)


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)

    root = Path(__file__).resolve().parent.parent
    assets_dir = root / "assets"
    outputs_dir = root / "outputs"
    assets_dir.mkdir(exist_ok=True)
    outputs_dir.mkdir(exist_ok=True)

    print("=" * 72)
    print("  NeuroTCAD: Physics-Informed Neural Operator 2D TCAD & DTCO Pipeline")
    print("=" * 72)

    # ------------------------------------------------------------------
    # 1. Baseline 2D TCAD Characterization
    # ------------------------------------------------------------------
    print("\n[1/6] Running 2D Scharfetter-Gummel TCAD for Baseline GAA Nanosheet...")
    base_dev = NanosheetMOSFET(lg_nm=24.0, tsi_nm=7.0, tox_nm=2.2, nx=48, ny=24)
    base_solver = DriftDiffusionSolver2D(base_dev)

    vgs_sweep = np.linspace(0.0, 0.80, 17)
    base_sols_hi = base_solver.sweep_id_vgs(vgs_sweep, vds=0.70)
    base_sols_lo = base_solver.sweep_id_vgs(vgs_sweep, vds=0.05)
    base_id_hi = np.array([s.id_ua_per_um for s in base_sols_hi])
    base_id_lo = np.array([s.id_ua_per_um for s in base_sols_lo])
    base_metrics = extract_device_metrics(
        vgs_sweep, base_id_hi, vgs_sweep, base_id_lo, vds_low=0.05, vds_high=0.70
    )

    # Output characteristics Id-Vds for 4 gate biases
    vds_sweep = np.linspace(0.0, 0.80, 13)
    vgs_out_list = [0.35, 0.50, 0.65, 0.80]
    id_vds_curves = {}
    for vg in vgs_out_list:
        sols_out = base_solver.sweep_id_vds(vg, vds_sweep)
        id_vds_curves[vg] = np.array([s.id_ua_per_um for s in sols_out])

    avg_tcad_ms = float(np.mean([s.solve_time_s for s in base_sols_hi]) * 1e3)
    print(
        f"  Baseline (Lg={base_dev.lg_nm}nm, tsi={base_dev.tsi_nm}nm, tox={base_dev.tox_nm}nm):\n"
        f"    Vth={base_metrics.vth_v:.3f} V | SS={base_metrics.ss_mv_per_dec:.2f} mV/dec | "
        f"DIBL={base_metrics.dibl_mv_per_v:.1f} mV/V | Ion={base_metrics.i_on_ua_per_um:.1f} uA/um | "
        f"Ion/Ioff={base_metrics.ion_ioff_ratio:.2e}"
    )

    # ------------------------------------------------------------------
    # 2. Multi-Geometry TCAD Dataset + PI-FNO Training
    # ------------------------------------------------------------------
    print("\n[2/6] Generating multi-geometry 2D TCAD dataset & training PI-FNO...")
    dataset, ds_time_s = TCADDataset.generate(
        lg_list_nm=[16.0, 20.0, 26.0],
        tsi_list_nm=[5.0, 7.0],
        tox_list_nm=[1.6, 2.2],
        vgs_list=[0.0, 0.2, 0.4, 0.6, 0.8],
        vds_list=[0.05, 0.70],
        nx=48,
        ny=24,
    )
    print(f"  Generated {len(dataset)} full 2D TCAD field solutions in {ds_time_s:.1f} s.")

    n_val = max(int(0.2 * len(dataset)), 1)
    n_train = len(dataset) - n_val
    train_ds, val_ds = random_split(
        dataset, [n_train, n_val], generator=torch.Generator().manual_seed(42)
    )

    pifno = PhysicsInformedFNO2d(in_channels=7, width=32, modes1=12, modes2=8, n_layers=4)
    trainer = PIFNOTrainer(pifno, lr=3e-3, pde_weight=0.02, id_weight=0.35)
    history = trainer.fit(train_ds, val_ds, epochs=90, batch_size=16)

    final_psi_l2 = history.val_psi_rel_l2[-1]
    final_id_mae = history.val_id_mae_dec[-1]
    print(
        f"  PI-FNO Trained -> Val Potential Rel-L2: {final_psi_l2 * 100:.2f}% | "
        f"Val log10(Id) MAE: {final_id_mae:.3f} dec"
    )

    # ------------------------------------------------------------------
    # 3. Inference Speedup & Field Comparison Benchmark
    # ------------------------------------------------------------------
    print("\n[3/6] Benchmarking 2D TCAD vs. PI-FNO inference speedup...")
    test_sol = base_sols_hi[-1]  # On-state Vgs=0.8V, Vds=0.7V
    x_test_np = build_input_tensor(base_solver.mesh, test_sol.vgs, test_sol.vds)[None, ...]
    x_test_t = torch.from_numpy(x_test_np)

    pifno.eval()
    with torch.no_grad():
        # Warm-up
        _ = pifno(x_test_t)
        t0 = time.perf_counter()
        n_runs = 50
        for _ in range(n_runs):
            psi_pred_t, log_n_pred_t, _ = pifno(x_test_t)
        avg_fno_ms = (time.perf_counter() - t0) / n_runs * 1e3

    speedup = avg_tcad_ms / max(avg_fno_ms, 1e-4)
    psi_pred = psi_pred_t[0, 0].numpy()
    log_n_pred_cm3 = (log_n_pred_t[0, 0].numpy() * 10.0) + 10.0  # log10(n [cm^-3])
    log_n_gt_cm3 = np.where(
        base_solver.mesh.si_mask,
        np.log10(np.maximum(test_sol.n, 1e10) * 1e-6),
        np.nan,
    )
    log_n_pred_masked = np.where(base_solver.mesh.si_mask, log_n_pred_cm3, np.nan)
    print(
        f"  TCAD avg: {avg_tcad_ms:.1f} ms/bias | PI-FNO avg: {avg_fno_ms:.2f} ms/bias | "
        f"Speedup: {speedup:.1f}x"
    )

    # Numerical Verification: Spatial Mesh Convergence + Zero-Shot 72x36 Super-Resolution
    print("  Running spatial mesh convergence (32x16 -> 48x24 -> 64x32) & 72x36 zero-shot super-res...")
    mesh_conv = run_mesh_convergence_study(
        lg_nm=base_dev.lg_nm, tsi_nm=base_dev.tsi_nm, tox_nm=base_dev.tox_nm
    )
    superres_stats = evaluate_zeroshot_superresolution(
        pifno, lg_nm=base_dev.lg_nm, tsi_nm=base_dev.tsi_nm, tox_nm=base_dev.tox_nm
    )
    vth_drift_mv = abs(mesh_conv[-1].vth_v - mesh_conv[-2].vth_v) * 1e3
    print(
        f"  Mesh Convergence (48x24 vs 64x32): |dVth| = {vth_drift_mv:.2f} mV | "
        f"Equil |Id(Vds=0)| = {mesh_conv[1].equil_leakage_a_m:.2e} A/m\n"
        f"  Zero-Shot 72x36 Super-Resolution : psi Rel-L2 = {superres_stats['zeroshot_psi_rel_l2_pct']:.2f}%"
    )

    # ------------------------------------------------------------------
    # 4. Differentiable Inverse TCAD Design + TCAD Verification
    # ------------------------------------------------------------------
    print("\n[4/6] Running Differentiable Inverse TCAD Design via PyTorch Autograd...")
    designer = DifferentiableInverseDesigner(pifno, nx=48, ny=24)
    inv_res = designer.optimize(
        init_lg_nm=24.0,
        init_tsi_nm=7.0,
        init_tox_nm=2.2,
        vds_v=0.70,
        target_log_ion=3.35,
        steps=65,
        lr=0.10,
    )
    print(
        f"  AI-Discovered Optimal GAA Nanosheet: "
        f"Lg={inv_res.best_lg_nm:.2f} nm, tsi={inv_res.best_tsi_nm:.2f} nm, tox={inv_res.best_tox_nm:.2f} nm"
    )

    # Verify AI-optimized device with the true 2D Scharfetter-Gummel TCAD solver!
    opt_dev = NanosheetMOSFET(
        lg_nm=round(inv_res.best_lg_nm, 2),
        tsi_nm=round(inv_res.best_tsi_nm, 2),
        tox_nm=round(inv_res.best_tox_nm, 2),
        nx=48,
        ny=24,
    )
    opt_solver = DriftDiffusionSolver2D(opt_dev)
    opt_sols_hi = opt_solver.sweep_id_vgs(vgs_sweep, vds=0.70)
    opt_sols_lo = opt_solver.sweep_id_vgs(vgs_sweep, vds=0.05)
    opt_id_hi = np.array([s.id_ua_per_um for s in opt_sols_hi])
    opt_id_lo = np.array([s.id_ua_per_um for s in opt_sols_lo])
    opt_metrics = extract_device_metrics(
        vgs_sweep, opt_id_hi, vgs_sweep, opt_id_lo, vds_low=0.05, vds_high=0.70
    )
    print(
        f"  TCAD-Verified Optimized Device:\n"
        f"    Vth={opt_metrics.vth_v:.3f} V | SS={opt_metrics.ss_mv_per_dec:.2f} mV/dec | "
        f"DIBL={opt_metrics.dibl_mv_per_v:.1f} mV/V | Ion={opt_metrics.i_on_ua_per_um:.1f} uA/um | "
        f"Ion/Ioff={opt_metrics.ion_ioff_ratio:.2e}"
    )

    # ------------------------------------------------------------------
    # 5. Neural-BSIM Compact Modeling & Verilog-A Export
    # ------------------------------------------------------------------
    print("\n[5/6] Training Neural-BSIM compact models & exporting Verilog-A (.va)...")
    def collect_iv_grid(solver_obj: DriftDiffusionSolver2D) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        vgs_g = np.linspace(0.0, 0.80, 9)
        vds_g = [0.05, 0.20, 0.45, 0.75]
        vg_l, vd_l, id_l = [], [], []
        for vd in vds_g:
            sols = solver_obj.sweep_id_vgs(vgs_g, vds=vd)
            for s in sols:
                vg_l.append(s.vgs)
                vd_l.append(s.vds)
                id_l.append(s.id_ua_per_um)
        return np.array(vg_l), np.array(vd_l), np.array(id_l)

    vg_b, vd_b, id_b = collect_iv_grid(base_solver)
    base_cm, base_cm_rmse = train_compact_model(vg_b, vd_b, id_b, hidden_dim=12, epochs=1000)

    vg_o, vd_o, id_o = collect_iv_grid(opt_solver)
    opt_cm, opt_cm_rmse = train_compact_model(vg_o, vd_o, id_o, hidden_dim=12, epochs=1000)

    va_file = export_veriloga(
        opt_cm,
        outputs_dir / "neurotcad_gaa_nmos.va",
        module_name="neurotcad_gaa_nmos",
    )
    export_sentaurus_sde_deck(
        opt_dev,
        root / "tcad_decks/sentaurus/gaa_nanosheet_dvs.cmd",
        outputs_dir / "ai_optimized_sde_dvs.cmd",
    )
    export_silvaco_atlas_deck(
        opt_dev,
        root / "tcad_decks/silvaco/gaa_nanosheet_atlas.in",
        outputs_dir / "ai_optimized_atlas.in",
    )
    print(
        f"  Compact Model log10(Id) RMSE -> Base: {base_cm_rmse:.3f} dec | Opt: {opt_cm_rmse:.3f} dec\n"
        f"  Exported Verilog-A model -> {va_file}"
    )

    # ------------------------------------------------------------------
    # 6. Circuit-Level DTCO Evaluation (CMOS Inverter + 3-Stage Ring Oscillator)
    # ------------------------------------------------------------------
    print("\n[6/6] Running CMOS Inverter & 3-Stage Ring Oscillator circuit evaluation...")
    base_sim = CMOSCircuitSimulator(base_cm, vdd=0.75, width_n_um=0.15, width_p_um=0.20, c_load_ff=2.6)
    opt_sim = CMOSCircuitSimulator(opt_cm, vdd=0.75, width_n_um=0.15, width_p_um=0.20, c_load_ff=2.6)

    base_inv = base_sim.simulate_inverter()
    opt_inv = opt_sim.simulate_inverter()
    base_ro = base_sim.simulate_ring_oscillator(t_end_ps=220.0, n_points=800)
    opt_ro = opt_sim.simulate_ring_oscillator(t_end_ps=220.0, n_points=800)

    freq_gain_pct = (opt_ro.freq_ghz - base_ro.freq_ghz) / max(base_ro.freq_ghz, 1e-6) * 100.0
    print(
        f"  Baseline  CMOS -> tpd={base_inv.tpd_ps:.2f} ps | RO f_osc={base_ro.freq_ghz:.2f} GHz | Gain={base_inv.peak_gain:.1f} V/V\n"
        f"  Optimized CMOS -> tpd={opt_inv.tpd_ps:.2f} ps | RO f_osc={opt_ro.freq_ghz:.2f} GHz ({freq_gain_pct:+.1f}%) | Gain={opt_inv.peak_gain:.1f} V/V"
    )

    # Save structured JSON benchmark report
    report = {
        "baseline_device": {
            "lg_nm": base_dev.lg_nm,
            "tsi_nm": base_dev.tsi_nm,
            "tox_nm": base_dev.tox_nm,
            "vth_v": round(base_metrics.vth_v, 4),
            "ss_mv_dec": round(base_metrics.ss_mv_per_dec, 2),
            "dibl_mv_v": round(base_metrics.dibl_mv_per_v or 0.0, 2),
            "ion_ua_um": round(base_metrics.i_on_ua_per_um, 2),
            "ioff_ua_um": float(f"{base_metrics.i_off_ua_per_um:.3e}"),
            "ion_ioff_ratio": float(f"{base_metrics.ion_ioff_ratio:.3e}"),
        },
        "optimized_device": {
            "lg_nm": opt_dev.lg_nm,
            "tsi_nm": opt_dev.tsi_nm,
            "tox_nm": opt_dev.tox_nm,
            "vth_v": round(opt_metrics.vth_v, 4),
            "ss_mv_dec": round(opt_metrics.ss_mv_per_dec, 2),
            "dibl_mv_v": round(opt_metrics.dibl_mv_per_v or 0.0, 2),
            "ion_ua_um": round(opt_metrics.i_on_ua_per_um, 2),
            "ioff_ua_um": float(f"{opt_metrics.i_off_ua_per_um:.3e}"),
            "ion_ioff_ratio": float(f"{opt_metrics.ion_ioff_ratio:.3e}"),
        },
        "pifno_benchmark": {
            "dataset_size": len(dataset),
            "val_psi_rel_l2_pct": round(final_psi_l2 * 100.0, 2),
            "val_log_id_mae_dec": round(final_id_mae, 3),
            "zeroshot_72x36_psi_rel_l2_pct": superres_stats["zeroshot_psi_rel_l2_pct"],
            "zeroshot_72x36_logn_rel_l2_pct": superres_stats["zeroshot_logn_rel_l2_pct"],
            "tcad_avg_ms": round(avg_tcad_ms, 2),
            "pifno_avg_ms": round(avg_fno_ms, 3),
            "speedup_x": round(speedup, 1),
        },
        "numerical_verification": {
            "boltzmann_300k_ss_limit_mv_dec": round(BOLTZMANN_SS_LIMIT_MV_DEC, 3),
            "equil_zero_bias_current_a_m": float(f"{mesh_conv[1].equil_leakage_a_m:.2e}"),
            "mesh_convergence": [
                {
                    "grid": f"{pt.nx}x{pt.ny}",
                    "vth_v": round(pt.vth_v, 4),
                    "ss_mv_dec": round(pt.ss_mv_dec, 2),
                    "ion_ua_um": round(pt.ion_ua_um, 2),
                }
                for pt in mesh_conv
            ],
        },
        "circuit_dtco": {
            "baseline_tpd_ps": round(base_inv.tpd_ps, 2),
            "optimized_tpd_ps": round(opt_inv.tpd_ps, 2),
            "baseline_ro_freq_ghz": round(base_ro.freq_ghz, 2),
            "optimized_ro_freq_ghz": round(opt_ro.freq_ghz, 2),
            "ro_freq_improvement_pct": round(freq_gain_pct, 2),
            "baseline_nm_min_v": round(min(base_inv.nm_h_v, base_inv.nm_l_v), 3),
            "optimized_nm_min_v": round(min(opt_inv.nm_h_v, opt_inv.nm_l_v), 3),
        },
    }
    (outputs_dir / "dtco_benchmark_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    # ------------------------------------------------------------------
    # 7. Generate 4 Publication-Quality Figures
    # ------------------------------------------------------------------
    print("\nGenerating publication-quality 300-DPI figures in assets/ ...")
    x_nm = base_solver.mesh.x * 1e9
    y_nm = base_solver.mesh.y * 1e9
    extent = [x_nm[0], x_nm[-1], y_nm[0], y_nm[-1]]

    # Figure 1: 2D Field Comparison (TCAD vs PI-FNO vs Error)
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.2), constrained_layout=True)
    im0 = axes[0, 0].imshow(test_sol.psi.T, origin="lower", extent=extent, aspect="auto", cmap="inferno")
    axes[0, 0].set_title("2D Potential $\\psi(x,y)$ — TCAD Ground Truth")
    axes[0, 0].set_ylabel("Vertical y [nm]")
    fig.colorbar(im0, ax=axes[0, 0], label="Potential [V]")

    im1 = axes[0, 1].imshow(psi_pred.T, origin="lower", extent=extent, aspect="auto", cmap="inferno", vmin=test_sol.psi.min(), vmax=test_sol.psi.max())
    axes[0, 1].set_title(f"2D Potential $\\hat{{\\psi}}(x,y)$ — PI-FNO ({speedup:.0f}x Faster)")
    fig.colorbar(im1, ax=axes[0, 1], label="Potential [V]")

    err_psi = np.abs(test_sol.psi - psi_pred) * 1e3
    im2 = axes[0, 2].imshow(err_psi.T, origin="lower", extent=extent, aspect="auto", cmap="magma")
    axes[0, 2].set_title("Absolute Error $|\\psi - \\hat{\\psi}|$")
    fig.colorbar(im2, ax=axes[0, 2], label="Error [mV]")

    im3 = axes[1, 0].imshow(log_n_gt_cm3.T, origin="lower", extent=extent, aspect="auto", cmap="viridis")
    axes[1, 0].set_title("Electron Density $\\log_{10} n$ — TCAD")
    axes[1, 0].set_xlabel("Channel x [nm]")
    axes[1, 0].set_ylabel("Vertical y [nm]")
    fig.colorbar(im3, ax=axes[1, 0], label="$\\log_{10}(n\\ [\\mathrm{cm}^{-3}])$")

    im4 = axes[1, 1].imshow(log_n_pred_masked.T, origin="lower", extent=extent, aspect="auto", cmap="viridis", vmin=np.nanmin(log_n_gt_cm3), vmax=np.nanmax(log_n_gt_cm3))
    axes[1, 1].set_title("Electron Density $\\log_{10} \\hat{n}$ — PI-FNO")
    axes[1, 1].set_xlabel("Channel x [nm]")
    fig.colorbar(im4, ax=axes[1, 1], label="$\\log_{10}(n\\ [\\mathrm{cm}^{-3}])$")

    im5 = axes[1, 2].imshow((test_sol.e_mag * 1e-8).T, origin="lower", extent=extent, aspect="auto", cmap="plasma")
    axes[1, 2].set_title("Electric Field Magnitude $|\\mathbf{E}(x,y)|$")
    axes[1, 2].set_xlabel("Channel x [nm]")
    fig.colorbar(im5, ax=axes[1, 2], label="|E| [MV/cm]")

    for ax in axes.ravel():
        ax.axhline(base_dev.tox_nm, color="white", ls="--", lw=0.8, alpha=0.8)
        ax.axhline(base_dev.tox_nm + base_dev.tsi_nm, color="white", ls="--", lw=0.8, alpha=0.8)
        ax.grid(False)

    fig.suptitle(
        f"NeuroTCAD 2D GAA Nanosheet MOSFET On-State Fields ($V_{{GS}}=0.8\\,\\mathrm{{V}}, V_{{DS}}=0.7\\,\\mathrm{{V}}$)",
        fontsize=13,
        fontweight="bold",
    )
    fig.savefig(assets_dir / "tcad_fields_comparison.png", dpi=300)
    plt.close(fig)

    # Figure 2: I-V Characteristics (Baseline vs AI-Optimized)
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6), constrained_layout=True)
    ax_log = axes[0]
    ax_log.semilogy(vgs_sweep, base_id_hi, "o-", color="#1f77b4", lw=2.0, ms=4, label=f"Baseline ($L_g$={base_dev.lg_nm:.0f}nm, $V_{{DS}}$=0.7V)")
    ax_log.semilogy(vgs_sweep, base_id_lo, "o--", color="#1f77b4", lw=1.4, ms=3.5, alpha=0.65, label="Baseline ($V_{DS}$=0.05V)")
    ax_log.semilogy(vgs_sweep, opt_id_hi, "s-", color="#d62728", lw=2.2, ms=4.5, label=f"AI-Optimized ($L_g$={opt_dev.lg_nm:.1f}nm, $V_{{DS}}$=0.7V)")
    ax_log.semilogy(vgs_sweep, opt_id_lo, "s--", color="#d62728", lw=1.4, ms=3.5, alpha=0.65, label="AI-Optimized ($V_{DS}$=0.05V)")
    ax_log.set_title("Transfer Characteristics ($I_D - V_{GS}$)")
    ax_log.set_xlabel("Gate Voltage $V_{GS}$ [V]")
    ax_log.set_ylabel("Drain Current $I_D$ [$\\mu\\mathrm{A}/\\mu\\mathrm{m}$]")
    ax_log.legend(loc="lower right", fontsize=8.5)

    ax_lin = ax_log.twinx()
    ax_lin.plot(vgs_sweep, base_id_hi, ":", color="#1f77b4", lw=1.6, alpha=0.8)
    ax_lin.plot(vgs_sweep, opt_id_hi, ":", color="#d62728", lw=1.8, alpha=0.8)
    ax_lin.set_ylabel("Linear $I_D$ [$\\mu\\mathrm{A}/\\mu\\mathrm{m}$]", color="#444444")
    ax_lin.grid(False)

    ax_out = axes[1]
    colors = ["#7f7f7f", "#2ca02c", "#ff7f0e", "#9467bd"]
    for vg, c in zip(vgs_out_list, colors):
        ax_out.plot(vds_sweep, id_vds_curves[vg], "o-", color=c, lw=2.0, ms=4, label=f"$V_{{GS}}$ = {vg:.2f} V")
    ax_out.set_title("Output Characteristics ($I_D - V_{DS}$)")
    ax_out.set_xlabel("Drain Voltage $V_{DS}$ [V]")
    ax_out.set_ylabel("Drain Current $I_D$ [$\\mu\\mathrm{A}/\\mu\\mathrm{m}$]")
    ax_out.legend(loc="upper left", fontsize=9)

    fig.savefig(assets_dir / "iv_characteristics.png", dpi=300)
    plt.close(fig)

    # Figure 3: PI-FNO Training + Differentiable Inverse TCAD Trajectory
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.5), constrained_layout=True)
    ep = np.arange(1, len(history.train_total) + 1)
    axes[0].semilogy(ep, history.train_data, lw=2.0, color="#1f77b4", label="Supervised TCAD Loss")
    axes[0].semilogy(ep, history.train_pde, lw=2.0, color="#ff7f0e", label="2D Poisson PDE Residual")
    axes[0].semilogy(ep, history.val_psi_rel_l2, lw=2.0, color="#2ca02c", ls="--", label="Val Rel-$L_2$ Error ($\\psi$)")
    axes[0].set_title("PI-FNO Training & Physics Residual Convergence")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss / Relative $L_2$ Error")
    axes[0].legend()

    steps_arr = np.arange(1, len(inv_res.lg_history) + 1)
    axes[1].plot(steps_arr, inv_res.lg_history, lw=2.2, color="#d62728", label="Gate Length $L_g$ [nm]")
    axes[1].plot(steps_arr, inv_res.tsi_history, lw=2.2, color="#1f77b4", label="Si Thickness $t_{si}$ [nm]")
    axes[1].plot(steps_arr, inv_res.tox_history, lw=2.2, color="#2ca02c", label="HfO$_2$ Oxide $t_{ox}$ [nm]")
    axes[1].set_title("Differentiable Inverse TCAD Optimization Trajectory")
    axes[1].set_xlabel("Autograd Optimization Step")
    axes[1].set_ylabel("Device Dimension [nm]")
    axes[1].legend(loc="right")

    fig.savefig(assets_dir / "ai_inverse_design.png", dpi=300)
    plt.close(fig)

    # Figure 4: Circuit-Level DTCO Evaluation (CMOS Inverter VTC + 3-Stage Ring Oscillator)
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.5), constrained_layout=True)
    axes[0].plot(base_inv.vin_v, base_inv.vout_v, lw=2.2, color="#1f77b4", label=f"Baseline ($t_{{pd}}$={base_inv.tpd_ps:.2f} ps)")
    axes[0].plot(opt_inv.vin_v, opt_inv.vout_v, lw=2.2, color="#d62728", ls="--", label=f"AI-Optimized ($t_{{pd}}$={opt_inv.tpd_ps:.2f} ps)")
    axes[0].plot([0, 0.75], [0, 0.75], ":", color="gray", lw=1.2, label="$V_{out} = V_{in}$")
    axes[0].set_title("CMOS Inverter VTC (Neural-BSIM Compact Model)")
    axes[0].set_xlabel("Input Voltage $V_{in}$ [V]")
    axes[0].set_ylabel("Output Voltage $V_{out}$ [V]")
    axes[0].legend()

    axes[1].plot(base_ro.time_ps, base_ro.v_nodes[0], lw=1.9, color="#1f77b4", alpha=0.85, label=f"Baseline RO ($f_{{osc}}$={base_ro.freq_ghz:.2f} GHz)")
    axes[1].plot(opt_ro.time_ps, opt_ro.v_nodes[0], lw=2.1, color="#d62728", label=f"AI-Optimized RO ($f_{{osc}}$={opt_ro.freq_ghz:.2f} GHz, {freq_gain_pct:+.1f}%)")
    axes[1].set_title("3-Stage CMOS Ring Oscillator Transient Waveform")
    axes[1].set_xlabel("Time [ps]")
    axes[1].set_ylabel("Stage-1 Output Voltage $V_1(t)$ [V]")
    axes[1].set_xlim(0, 180)
    axes[1].legend(loc="upper right", fontsize=8.5)

    fig.savefig(assets_dir / "circuit_dtco_eval.png", dpi=300)
    plt.close(fig)

    # Figure 5: Spatial Mesh Convergence & Zero-Shot 72x36 Super-Resolution Verification
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4), constrained_layout=True)
    grid_labels = [f"{p.nx}$\\times${p.ny}" for p in mesh_conv]
    vth_vals = [p.vth_v * 1e3 for p in mesh_conv]
    ss_vals = [p.ss_mv_dec for p in mesh_conv]

    ax_m1 = axes[0]
    ax_m1.plot(grid_labels, vth_vals, "o-", color="#1f77b4", lw=2.1, ms=6, label="$V_{th}$ [mV]")
    ax_m1.set_xlabel("2D Finite-Volume Mesh Resolution ($N_x \\times N_y$)")
    ax_m1.set_ylabel("Threshold Voltage $V_{th}$ [mV]", color="#1f77b4")
    ax_m1.set_ylim(min(vth_vals) - 15, max(vth_vals) + 15)
    ax_m1.set_title("(a) Spatial Discretization Convergence")

    ax_m2 = ax_m1.twinx()
    ax_m2.plot(grid_labels, ss_vals, "s--", color="#d62728", lw=2.0, ms=6, label="$SS$ [mV/dec]")
    ax_m2.axhline(BOLTZMANN_SS_LIMIT_MV_DEC, color="#2ca02c", ls=":", lw=1.5, label="300 K Boltzmann Limit (59.6)")
    ax_m2.set_ylabel("Subthreshold Swing $SS$ [mV/dec]", color="#d62728")
    ax_m2.set_ylim(58.5, max(ss_vals) + 3.0)
    ax_m2.grid(False)
    lines1, labels1 = ax_m1.get_legend_handles_labels()
    lines2, labels2 = ax_m2.get_legend_handles_labels()
    ax_m1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8.5)

    # Panel (b): Zero-shot 72x36 fine-mesh mid-channel potential profile vs TCAD
    fine_dev = NanosheetMOSFET(lg_nm=base_dev.lg_nm, tsi_nm=base_dev.tsi_nm, tox_nm=base_dev.tox_nm, nx=72, ny=36)
    fine_solver = DriftDiffusionSolver2D(fine_dev)
    fine_gt = fine_solver.solve(vgs=0.80, vds=0.70)
    with torch.no_grad():
        xf = torch.from_numpy(build_input_tensor(fine_solver.mesh, 0.80, 0.70)[None, ...])
        psi_f_pred, _, _ = pifno(xf)
    psi_f_np = psi_f_pred[0, 0].numpy()

    x_fine_nm = fine_solver.mesh.x * 1e9
    j_center = fine_dev.ny // 2
    j_iface = int(np.where(fine_solver.mesh.si_mask[0])[0][0])
    axes[1].plot(x_fine_nm, fine_gt.psi[:, j_center], "k-", lw=2.2, label="72$\\times$36 Fine TCAD (Channel Center)")
    axes[1].plot(x_fine_nm, psi_f_np[:, j_center], "--", color="#d62728", lw=2.1, label="Zero-Shot PI-FNO (Trained on 48$\\times$24)")
    axes[1].plot(x_fine_nm, fine_gt.psi[:, j_iface], "b-", lw=1.7, alpha=0.75, label="72$\\times$36 Fine TCAD (Si/HfO$_2$ Interface)")
    axes[1].plot(x_fine_nm, psi_f_np[:, j_iface], ":", color="#ff7f0e", lw=2.1, label="Zero-Shot PI-FNO (Si/HfO$_2$ Interface)")
    axes[1].set_title(
        f"(b) Zero-Shot Super-Resolution ($48\\times24 \\rightarrow 72\\times36$, Rel-$L_2$={superres_stats['zeroshot_psi_rel_l2_pct']:.2f}%)"
    )
    axes[1].set_xlabel("Lateral Position $x$ [nm]")
    axes[1].set_ylabel("Electrostatic Potential $\\psi(x)$ [V]")
    axes[1].legend(fontsize=8.2, loc="lower right")

    fig.savefig(assets_dir / "mesh_and_superres_verification.png", dpi=300)
    plt.close(fig)

    print("\nPipeline complete! All outputs and figures saved successfully.")


if __name__ == "__main__":
    main()
