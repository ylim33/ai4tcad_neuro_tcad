# Mathematical & Physical Formulation

This document details the governing partial differential equations (PDEs), finite-volume Scharfetter–Gummel discretization, Physics-Informed Fourier Neural Operator (PI-FNO) architecture, and $C^\infty$-smooth neural compact model formulation implemented in **AI4TCAD-NeuroTCAD**.

---

## 1. Governing 2D Semiconductor Device Equations

Consider a 2D cross-section $\Omega = [0, L_{\text{tot}}] \times [0, t_{\text{tot}}]$ of a Double-Gate / Gate-All-Around (GAA) Silicon Nanosheet MOSFET, partitioned into the Silicon channel/extension subdomain $\Omega_{\text{Si}}$ and top/bottom High-$\kappa$ $\text{HfO}_2$ gate dielectric subdomains $\Omega_{\text{ox}}$.

### 1.1 Nonlinear Heterogeneous Poisson Equation
Across the entire domain $\Omega = \Omega_{\text{Si}} \cup \Omega_{\text{ox}}$, the electrostatic potential $\psi(x, y)$ satisfies Gauss's law:

$$-\nabla \cdot \big(\varepsilon(x, y) \nabla \psi(x, y)\big) = \begin{cases} q \big(p(x,y) - n(x,y) + N_D^+(x,y) - N_A^-(x,y)\big), & (x,y) \in \Omega_{\text{Si}}, \\ 0, & (x,y) \in \Omega_{\text{ox}}, \end{cases}$$

subject to dielectric flux continuity $\llbracket \varepsilon \nabla \psi \cdot \mathbf{n} \rrbracket = 0$ across $\Gamma_{\text{Si/ox}}$, Dirichlet conditions on gate contacts ($\psi = V_{GS} - \phi_{ms}$) and ohmic source/drain contacts ($\psi_S = \psi_{\text{bi}}$, $\psi_D = \psi_{\text{bi}} + V_{DS}$), and homogeneous Neumann conditions ($\nabla \psi \cdot \mathbf{n} = 0$) along spacer boundaries.

### 1.2 Continuity & Drift–Diffusion Transport
Within $\Omega_{\text{Si}}$, steady-state electron transport is governed by current continuity and the drift–diffusion constitutive relation:

$$\nabla \cdot \mathbf{J}_n = q R_{\text{SRH}}(n, p), \qquad \mathbf{J}_n = -q \mu_n(|\mathbf{E}|) n \nabla \psi + q D_n \nabla n,$$

with Einstein diffusivity $D_n = \mu_n V_T$ ($V_T = k_B T / q$), Shockley–Read–Hall recombination

$$R_{\text{SRH}}(n, p) = \frac{n p - n_i^2}{\tau_p (n + n_i) + \tau_n (p + n_i)},$$

and Caughey–Thomas high-field velocity saturation mobility:

$$\mu_n(|\mathbf{E}|) = \mu_{n,0} \left[ 1 + \left(\frac{\mu_{n,0} |\mathbf{E}|}{v_{\text{sat}}}\right)^\beta \right]^{-1/\beta}.$$

---

## 2. Finite-Volume Scharfetter–Gummel Discretization

Standard central-difference discretization of $\mathbf{J}_n$ violates positivity and produces spurious oscillations whenever the cell Peclet number $|\Delta \psi| / (2 V_T) > 1$ (which routinely occurs across $p\text{-}n$ junctions and MOS inversion layers).

Integrating the 1D projection of $\mathbf{J}_n$ analytically along each mesh edge $e_{a \to b}$ of length $h$ under constant edge electric field $E_{ab} = -(\psi_b - \psi_a)/h$ yields the **Scharfetter–Gummel** edge current density:

$$J_{n, a \to b} = \frac{q D_{ab}}{h} \Big[ n_b B(\Delta u_{ab}) - n_a B(-\Delta u_{ab}) \Big], \qquad \Delta u_{ab} = \frac{\psi_b - \psi_a}{V_T},$$

where $B(z) = \frac{z}{e^z - 1}$ is the Bernoulli function. To guarantee full floating-point precision near flat-band ($\Delta u_{ab} \to 0$) and prevent exponential overflow at high drain bias ($|\Delta u_{ab}| \gg 1$), $B(z)$ is evaluated via piecewise asymptotic expansion:

$$B(z) = \begin{cases} 1 - \frac{z}{2} + \frac{z^2}{12} - \frac{z^4}{720}, & |z| < 10^{-4}, \\ -z, & z < -50, \\ z e^{-z}, & z > 50, \\ \frac{z}{\operatorname{expm1}(z)}, & \text{otherwise}. \end{cases}$$

### Key Numerical Properties
1. **M-Matrix Positivity**: Since $B(z) > 0$ for all $z \in \mathbb{R}$, the assembled continuity matrix $\mathbf{A}_n$ has strictly positive diagonal entries and non-positive off-diagonal entries, forming a nonsingular **M-matrix** ($\mathbf{A}_n^{-1} \ge 0$). Hence $n_{ij} > 0$ unconditionally.
2. **Exact Thermal-Equilibrium Consistency**: At $V_{DS} = 0$, $n_b / n_a = \exp(\Delta u_{ab})$. Because $e^z B(z) = B(-z)$ identically, every edge flux vanishes to machine precision ($J_{n, a \to b} = 0$), preventing artificial numerical dark currents.
3. **Harmonic Permittivity Averaging**: Across the $\text{Si}/\text{HfO}_2$ discontinuity ($\varepsilon_r: 11.7 \leftrightarrow 22.0$), face permittivity is computed as $\varepsilon_{i+1/2} = \frac{2\varepsilon_i \varepsilon_{i+1}}{\varepsilon_i + \varepsilon_{i+1}}$, preserving second-order normal displacement flux continuity.

---

## 3. Physics-Informed Fourier Neural Operator (PI-FNO)

Let $\mathbf{a}(x, y) \in \mathbb{R}^7$ denote the spatially lifting input field encoding normalized coordinates, silicon mask, signed log-doping, dielectric permittivity, and terminal biases $(V_{GS}, V_{DS})$. The PI-FNO approximates the nonlinear PDE solution operator $\mathcal{G}_\theta: \mathbf{a} \mapsto (\hat{\psi}, \widehat{\log_{10} n}, \widehat{\log_{10} I_D})$ via iterative Fourier integral layers:

$$v^{(\ell+1)}(\mathbf{r}) = v^{(\ell)}(\mathbf{r}) + \sigma\!\left( \mathrm{GN}\!\left( W_\ell v^{(\ell)}(\mathbf{r}) + \mathcal{F}^{-1}\!\big( R_\ell \cdot (\mathcal{F} v^{(\ell)}) \big)(\mathbf{r}) \right) \right),$$

where $\mathcal{F}$ and $\mathcal{F}^{-1}$ denote the 2D discrete Fourier transform (`rfft2` / `irfft2`), and $R_\ell \in \mathbb{C}^{d_v \times d_v \times m_1 \times m_2}$ parameterizes spectral convolution over the lowest $(m_1, m_2)$ Fourier modes. Because $R_\ell$ acts in continuous wavenumber space, a model trained at grid resolution $(N_x, N_y)$ can be evaluated **zero-shot** at finer resolution $(N_x', N_y')$.

The composite training objective couples supervised TCAD field supervision with the finite-volume 2D Poisson PDE residual:

$$\mathcal{L}(\theta) = \|\hat{\psi} - \psi\|_2^2 + \|(\widehat{\log n} - \log n)\odot \mathbb{I}_{\text{Si}}\|_2^2 + \lambda_I \|\widehat{\log I_D} - \log I_D\|_2^2 + \lambda_{\text{PDE}} \left\| \operatorname{arcsinh}\!\left(\frac{-\nabla_h \cdot (\varepsilon \nabla_h \hat{\psi}) - \hat{\rho}}{s_0}\right) \right\|_2^2.$$

---

## 4. $C^\infty$-Smooth Physics-Gated Neural Compact Model (Verilog-A)

To guarantee SPICE DC/transient Newton–Raphson convergence without Gmin-stepping artifacts, a compact model must satisfy:
1. **Exact zero current at zero drain bias**: $I_D(V_{GS}, V_{DS}=0) \equiv 0$,
2. **Continuous higher-order derivatives** ($g_m = \partial I_D / \partial V_{GS}$, $g_{ds} = \partial I_D / \partial V_{DS}$) across subthreshold and saturation.

We parameterize the channel current with a multiplicative odd-symmetric physics gate:

$$I_D(V_{GS}, V_{DS}) = \mathrm{TYPE} \cdot W \cdot \tanh\!\left(\frac{\mathrm{TYPE}\cdot V_{DS}}{V_0}\right) \cdot 10^{\mathcal{N}_\phi(\mathrm{TYPE}\cdot V_{GS},\; \sqrt{V_{DS}^2 + \epsilon^2})},$$

where $\mathcal{N}_\phi$ is a 2-hidden-layer $\tanh$ network with smooth $\tanh$-bounded output range and $\epsilon = 10^{-6}\text{ V}$ eliminates the $C^1$ cusp of $|V_{DS}|$ at $V_{DS}=0$.

---

## 5. Implicit Scharfetter–Gummel Neural Operator (`ISG-FNO`) & Atomistic Variability

### 5.1 Differentiable Implicit Continuity Projection
Naive dual-head neural operators predicting $(\hat{\psi}, \widehat{\log n})$ independently suffer severe Kirchhoff current oscillations ($\text{CV} > 200\%$) across heavily doped ($10^{20}\text{ cm}^{-3}$) source/drain junctions because mV-level errors in $\hat{\psi}$ are exponentially amplified in $n_{i+1} B(\Delta u) - n_i B(-\Delta u)$.

`ImplicitSGLayer2d` embeds the exact discrete continuity M-matrix system inside the computational graph:

$$\mathbf{A}_{\text{SG}}(\hat{\psi}) \hat{\mathbf{n}} = \mathbf{b}_{\text{BC}}, \qquad \frac{\partial \mathcal{L}}{\partial \hat{\psi}} = -\left(\mathbf{A}_{\text{SG}}^{-T} \frac{\partial \mathcal{L}}{\partial \hat{\mathbf{n}}}\right)^T \frac{\partial (\mathbf{A}_{\text{SG}} \hat{\mathbf{n}})}{\partial \hat{\psi}},$$

guaranteeing strict carrier positivity ($\hat{\mathbf{n}} > 0$) and **exact steady-state spatial current continuity** ($\partial_x \hat{I}_D(x) \equiv 0$, $\text{CV} < 10^{-9}\%$) by construction.

### 5.2 Atomistic RDF, Metal-Gate WFV, and Pelgrom Scaling
For a nanosheet control volume $\Delta V_{ij} = \Delta x \Delta y W_{\text{eff}}$, discrete impurity counts follow independent Poisson statistics $K_{D,ij} \sim \operatorname{Poisson}(N_{D,ij}\Delta V_{ij})$, while polycrystalline TiN gate grains of characteristic size $L_g^{\text{grain}} \approx 5\text{ nm}$ induce binomial workfunction fluctuations $\Delta \Phi_G \sim \frac{\Delta \Phi}{N_{\text{grain}}}\big(\operatorname{Binomial}(N_{\text{grain}}, p) - N_{\text{grain}} p\big)$, recovering Pelgrom's inverse square-root area law:

$$\sigma(V_{th}) = \frac{A_{VT}}{\sqrt{L_g W_{\text{eff}}}}.$$
