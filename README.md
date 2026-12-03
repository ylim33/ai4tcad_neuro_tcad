# AI4TCAD-NeuroTCAD

**Physics-Informed Neural Operator (PI-FNO) Accelerated 2D Semiconductor TCAD & Full-Stack DTCO Framework for GAA Nanosheet MOSFETs**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![CI](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF.svg)](.github/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/Tests-pytest%208%2F8%20passing-brightgreen.svg)](tests/)

**AI4TCAD-NeuroTCAD** bridges **device-level 2D semiconductor physics**, **Physics-Informed Neural Operators (PI-FNO)**, **differentiable inverse TCAD design**, and **circuit-level SPICE / Verilog-A simulation** into a unified, reproducible **DTCO (Device-Technology Co-Optimization)** framework.

> **Full Mathematical & Discretization Proofs**: See [`docs/mathematical_formulation.md`](docs/mathematical_formulation.md) for complete derivations of the 2D heterogeneous Poisson–Scharfetter–Gummel M-matrix discretization, thermal-equilibrium zero-dark-current exactness, spectral Fourier integral layers, and $C^\infty$-smooth Verilog-A physics gating.

---

## System Architecture

```mermaid
flowchart LR
    A["Parametric GAA Nanosheet<br/>(Lg, t_si, t_ox, N_sd, HfO2)"] --> B["2D Scharfetter-Gummel<br/>Poisson + Drift-Diffusion TCAD"]
    B --> C["2D Physics-Informed FNO<br/>(SpectralConv2d + Poisson PDE Loss)"]
    C -->|"200x+ Speedup"| D["Differentiable Inverse TCAD<br/>(PyTorch Autograd Geometry Opt)"]
    D -->|"TCAD Verification"| E["Neural-BSIM Compact Model<br/>& Verilog-A (.va) Export"]
    E --> F["Circuit-Level DTCO Eval<br/>(CMOS Inverter VTC & 3-Stage RO)"]
```

---

## Key Capabilities

### 1. Industrial-Grade 2D Semiconductor TCAD Core (`neurotcad/tcad/`)
- **Device Geometry**: Parametric 2D Double-Gate / Gate-All-Around (GAA) Nanosheet n-MOSFET with High-$\kappa$ $\text{HfO}_2$ ($\varepsilon_r = 22$) gate stack, ultra-thin Si channel ($t_{\text{si}} = 5\text{--}7\text{ nm}$), and Gaussian-graded $n^+$ source/drain junctions.
- **Self-Consistent 2D Poisson + Scharfetter-Gummel Drift-Diffusion Solver**:
  - Finite-Volume Method (FVM) discretization with harmonic-mean dielectric permittivity across $\text{Si}/\text{HfO}_2$ interfaces:
    $$-\nabla \cdot \big(\varepsilon(x,y)\nabla\psi\big) = q\big(p - n + N_D^+ - N_A^-\big)$$
  - Damped Newton-Raphson inner loop with exact sparse analytical Jacobian (`scipy.sparse.linalg.spsolve`).
  - **Scharfetter-Gummel** electron continuity discretization using numerically stabilized Bernoulli functions $B(z) = z / (e^z - 1)$ with **Caughey-Thomas high-field velocity saturation** and **SRH recombination**.
- **Automated FoM Extraction**: $V_{th}$ (constant-current), Subthreshold Swing ($SS$ in mV/dec), DIBL (mV/V), $I_{\text{on}}/I_{\text{off}}$, and peak transconductance $g_{m,\max}$.

### 2. Physics-Informed Fourier Neural Operator (`neurotcad/ai/`)
- **PI-FNO Architecture (`PhysicsInformedFNO2d`)**: 4-layer 2D Spectral Convolution (`SpectralConv2d`) operator mapping 7 spatial channels $(X, Y, \text{Si-mask}, N_{\text{net}}, \varepsilon_r, V_{GS}, V_{DS})$ directly to full 2D electrostatic potential $\hat{\psi}(x,y)$, 2D carrier density $\log_{10}\hat{n}(x,y)$, and terminal drain current $\log_{10}\hat{I}_D$.
- **Differentiable 2D Poisson PDE Loss (`PoissonPDELoss`)**: Embeds the finite-volume 2D Poisson PDE residual directly into PyTorch backpropagation.
- **Differentiable Inverse TCAD Design (`DifferentiableInverseDesigner`)**: Backpropagates through the frozen PI-FNO surrogate into continuous device geometry parameters $(L_g, t_{\text{si}}, t_{\text{ox}})$ to co-optimize $I_{\text{on}}/I_{\text{off}}$ and subthreshold electrostatics, followed by ground-truth 2D TCAD verification.

### 3. Circuit-Level DTCO Bridge (`neurotcad/circuit/`)
- **Neural-BSIM Compact Model & Verilog-A Export**: Fits a $C^\infty$-smooth, physics-gated neural compact model guaranteeing $I_D(V_{GS}, V_{DS}=0) \equiv 0$ identically and exports standalone **Verilog-A (`.va`)** compatible with Cadence Spectre, Synopsys HSPICE, and OpenVAF/Ngspice.
- **CMOS Circuit Evaluation**: Simulates DC Voltage Transfer Characteristics (VTC), Noise Margins, propagation delay ($t_{pd}$), and **3-Stage CMOS Ring Oscillator** transient waveforms ($f_{\text{osc}}$) via stiff ODE integration (`Radau`).

### 4. Commercial TCAD Decks & Automated AI-TCAD Bridge (`tcad_decks/`)
Ready-to-run industry-standard TCAD command decks synchronized with the AI inverse design engine via [`neurotcad/tcad/deck_bridge.py`](neurotcad/tcad/deck_bridge.py):
- **Synopsys Sentaurus TCAD (`tcad_decks/sentaurus/`)**:
  - [`gaa_nanosheet_fps.cmd`](tcad_decks/sentaurus/gaa_nanosheet_fps.cmd) — **SProcess**: Si/SiGe superlattice epitaxy, dummy gate, inner spacer, S/D epi + millisecond RTA, SiGe selective nanosheet release, and conformal $\text{HfO}_2$/TiN HKMG replacement.
  - [`gaa_nanosheet_dvs.cmd`](tcad_decks/sentaurus/gaa_nanosheet_dvs.cmd) — **SDE (Scheme)**: Parametric 2D GAA Nanosheet geometry, Gaussian S/D doping, and sub-nm interface multibox meshing.
  - [`gaa_nanosheet_des.cmd`](tcad_decks/sentaurus/gaa_nanosheet_des.cmd) — **SDevice**: Coupled Poisson + Drift-Diffusion + **Density-Gradient Quantum Confinement (`eQuantumPotential`)** + Philips Unified Mobility + High-Field Saturation + Hurkx Band-to-Band Tunneling + TDR snapshot export for PI-FNO.
  - [`gaa_nanosheet_vis.tcl`](tcad_decks/sentaurus/gaa_nanosheet_vis.tcl) — **SVisual (Tcl)**: Automated extraction of $V_{th}$, $SS$, DIBL, $I_{\text{on}}/I_{\text{off}}$ and CSV export for ML training.
- **Silvaco Atlas (`tcad_decks/silvaco/`)**:
  - [`gaa_nanosheet_atlas.in`](tcad_decks/silvaco/gaa_nanosheet_atlas.in) — **DeckBuild**: Non-uniform 2D mesh, Bohm Quantum Potential (`bqp.n`), Lombardi `cvt` + `fldmob`, Fermi-Dirac statistics, and automated FoM extraction.
- **SPICE / Verilog-A Circuit Netlist (`tcad_decks/spice/`)**:
  - [`cmos_ro3_veriloga.sp`](tcad_decks/spice/cmos_ro3_veriloga.sp) — 3-Stage CMOS Ring Oscillator netlist instantiating [`outputs/neurotcad_gaa_nmos.va`](outputs/neurotcad_gaa_nmos.va).

---

## Verified Benchmark Results

All metrics below are generated directly from `scripts/run_full_pipeline.py` (see [`outputs/dtco_benchmark_report.json`](outputs/dtco_benchmark_report.json)):

| Metric | Baseline GAA Nanosheet | AI-Optimized (TCAD-Verified) | Notes |
| :--- | :---: | :---: | :--- |
| **Geometry** $(L_g / t_{\text{si}} / t_{\text{ox}})$ | `24.0 / 7.0 / 2.2 nm` | `26.11 / 6.71 / 2.39 nm` | Discovered via Autograd Inverse TCAD |
| **Threshold Voltage $V_{th}$** | `0.350 V` | `0.356 V` | IRDS advanced-node logic target |
| **Subthreshold Swing $SS$** | `61.28 mV/dec` | **`60.96 mV/dec`** | Near 300 K Boltzmann limit (59.6 mV/dec) |
| **DIBL** | `20.6 mV/V` | **`17.9 mV/V`** | **-13.1%** short-channel improvement |
| **On/Off Ratio $I_{\text{on}}/I_{\text{off}}$** | `1.17 × 10⁹` | **`1.57 × 10⁹`** | **+34.4%** electrostatics/leakage gain |
| **CMOS Inverter Delay $t_{pd}$ / Gain** | `3.16 ps` / `36.1 V/V` | `3.29 ps` / **`36.6 V/V`** | 3-Stack Nanosheet FO3 + BEOL load (`RMSE = 0.053–0.069 dec`) |
| **3-Stage Ring Oscillator $f_{\text{osc}}$** | `29.27 GHz` | `27.51 GHz` | Low-leakage / high-gain DTCO PPA trade-off |
| **PI-FNO Inference Speedup (CPU)** | `859.7 ms/bias` (TCAD) | **`4.72 ms/bias`** (PI-FNO) | **182.2× speedup** (`4.75%` Val Rel-$L_2$ on $\psi$) |
| **Zero-Shot Super-Resolution ($72\times 36$)** | Trained on `48×24` | **`3.72%` Rel-$L_2$ ($\psi$)** | Resolution-invariant Fourier operator evaluation |
| **Mesh Convergence ($48\times 24 \to 64\times 32$)** | $|\Delta V_{th}| = \mathbf{2.62\text{ mV}}$ | $|I_D(V_{DS}=0)| = 7.9\times 10^{-13}\text{ A/m}$ | Grid-independent & machine-zero equilibrium leakage |
| **Kirchhoff Spatial Conservation (`ISG-FNO`)** | `218.5%` CV (Dual-Head PINO) | **`1.88 × 10⁻⁵%` CV (`ISG-FNO`)** | Implicit differentiable M-matrix layer (`torch.linalg.solve`) |
| **300-Device Atomistic RDF+WFV+LER MC** | `~38.7 min` (2D TCAD) | **`2.97 s` (`782×` Speedup)** | $\sigma_{V_{th}} = 16.4\text{ mV}$, Pelgrom $A_{VT} = \mathbf{0.34\text{ mV}\cdot\mu\text{m}}$ |

---

## Visual Results

### 2D Electrostatic Potential, Electron Density & Electric Field (TCAD vs. PI-FNO)
![2D TCAD vs PI-FNO Fields](assets/tcad_fields_comparison.png)

### Transfer ($I_D\text{-}V_{GS}$) & Output ($I_D\text{-}V_{DS}$) Characteristics
![MOSFET I-V Characteristics](assets/iv_characteristics.png)

### PI-FNO Physics-Informed Convergence & Differentiable Inverse TCAD Trajectory
![PI-FNO Training and Inverse Design](assets/ai_inverse_design.png)

### Circuit-Level DTCO Evaluation: CMOS Inverter VTC & 3-Stage Ring Oscillator
![CMOS Circuit DTCO Evaluation](assets/circuit_dtco_eval.png)

### Numerical Verification: Spatial Mesh Convergence & Zero-Shot $72\times 36$ Super-Resolution
![Mesh Convergence and Zero-Shot Super-Resolution](assets/mesh_and_superres_verification.png)

### Implicit SG Hard-Physics Conservation (`ISG-FNO`) & Atomistic RDF/WFV/LER Pelgrom Scaling
![Implicit SG Conservation and Atomistic Variability](assets/hardcore_sg_and_variability.png)

---

## Quickstart

```bash
# 1. Clone & install
git clone https://github.com/ylim33/ai4tcad_neuro_tcad.git
cd ai4tcad_neuro_tcad
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Run unit tests
pytest -v

# 3. Run the full end-to-end DTCO pipeline (TCAD -> PI-FNO -> Inverse Design -> Verilog-A -> CMOS RO)
python scripts/run_full_pipeline.py
```

The generated Verilog-A compact model is saved to [`outputs/neurotcad_gaa_nmos.va`](outputs/neurotcad_gaa_nmos.va) and can be instantiated directly in SPICE/Spectre netlists.

---

## Repository Structure

```text
NeuroTCAD/
├── tcad_decks/
│   ├── sentaurus/
│   │   ├── gaa_nanosheet_fps.cmd    # Synopsys SProcess (Si/SiGe epi, nanosheet release, HKMG)
│   │   ├── gaa_nanosheet_dvs.cmd    # Synopsys SDE (Scheme parametric geometry & adaptive mesh)
│   │   ├── gaa_nanosheet_des.cmd    # Synopsys SDevice (eQuantumPotential, PhuMob, Hurkx B2B)
│   │   └── gaa_nanosheet_vis.tcl    # Synopsys SVisual Tcl FoM extraction -> ML CSV
│   ├── silvaco/
│   │   └── gaa_nanosheet_atlas.in   # Silvaco Atlas DeckBuild (BQP quantum, CVT, FLDMOB)
│   └── spice/
│       └── cmos_ro3_veriloga.sp     # HSPICE/Ngspice 3-Stage Ring Oscillator (.hdl Verilog-A)
├── neurotcad/
│   ├── constants.py                 # Fundamental constants & Si / High-k HfO2 parameters
│   ├── tcad/
│   │   ├── device.py                # Parametric 2D GAA Nanosheet mesh & Gaussian doping
│   │   ├── solver.py                # Self-consistent 2D Poisson + Scharfetter-Gummel DD solver
│   │   ├── metrics.py               # Vth, SS, DIBL, Ion/Ioff, gm extraction
│   │   └── deck_bridge.py           # Automated AI -> Sentaurus/Silvaco deck generator
│   ├── ai/
│   │   ├── fno.py                   # 2D Physics-Informed Fourier Neural Operator (PI-FNO)
│   │   ├── physics_loss.py          # Differentiable 2D FVM Poisson PDE residual loss
│   │   ├── trainer.py               # Multi-geometry TCAD dataset generator & PI-FNO trainer
│   │   └── inverse_design.py        # PyTorch Autograd differentiable inverse TCAD optimizer
│   └── circuit/
│       ├── veriloga.py              # Physics-gated Neural-BSIM model & Verilog-A (.va) exporter
│       └── spice_sim.py             # CMOS Inverter VTC & 3-Stage Ring Oscillator ODE simulator
├── scripts/
│   └── run_full_pipeline.py         # End-to-end DTCO benchmark & publication figure generator
├── tests/                           # Pytest verification suite
├── outputs/                         # Exported Verilog-A (.va), AI-tuned decks & JSON report
└── assets/                          # 300-DPI publication figures
```

---

## License

Released under the [MIT License](LICENSE).
