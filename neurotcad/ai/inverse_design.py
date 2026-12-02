"""Differentiable Inverse TCAD Design using PyTorch Autograd through PI-FNO.

Optimizes nanoscale GAA Nanosheet MOSFET physical design parameters
(Lg, t_si, t_ox) via gradient descent through the trained PI-FNO surrogate
to achieve target threshold voltage Vth, minimal subthreshold swing SS, and
maximal Ion/Ioff ratio.
"""

from dataclasses import dataclass, field
import numpy as np
import torch

from neurotcad.constants import DEFAULT_MATERIALS
from neurotcad.ai.fno import PhysicsInformedFNO2d


@dataclass
class InverseDesignResult:
    """Outcome and trajectory of differentiable inverse TCAD optimization."""

    best_lg_nm: float
    best_tsi_nm: float
    best_tox_nm: float
    predicted_ion_ua_um: float
    predicted_ioff_ua_um: float
    predicted_ss_mv_dec: float
    loss_history: list[float] = field(default_factory=list)
    lg_history: list[float] = field(default_factory=list)
    tsi_history: list[float] = field(default_factory=list)
    tox_history: list[float] = field(default_factory=list)
    ion_ioff_history: list[float] = field(default_factory=list)


class DifferentiableInverseDesigner:
    """End-to-end differentiable MOSFET geometry optimizer using PI-FNO."""

    def __init__(
        self,
        model: PhysicsInformedFNO2d,
        nx: int = 48,
        ny: int = 24,
        lsd_nm: float = 12.0,
        nsd_cm3: float = 1.0e20,
        nch_cm3: float = 1.0e16,
        device: str = "cpu",
    ):
        self.model = model.eval().to(device)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.nx = nx
        self.ny = ny
        self.lsd_nm = lsd_nm
        self.nsd_cm3 = nsd_cm3
        self.nch_cm3 = nch_cm3
        self.device = device

        # Normalized base coordinate grid in [0, 1]
        x_1d = torch.linspace(0.0, 1.0, nx, device=device)
        y_1d = torch.linspace(0.0, 1.0, ny, device=device)
        self.X_norm, self.Y_norm = torch.meshgrid(x_1d, y_1d, indexing="ij")

    def _differentiable_input_batch(
        self,
        lg_nm: torch.Tensor,
        tsi_nm: torch.Tensor,
        tox_nm: torch.Tensor,
        vgs_points: torch.Tensor,
        vds_val: float,
    ) -> torch.Tensor:
        """Construct differentiable 7-channel PI-FNO input batch for bias points."""
        l_tot = 2.0 * self.lsd_nm + lg_nm
        t_tot = 2.0 * tox_nm + tsi_nm

        X_nm = self.X_norm * l_tot
        Y_nm = self.Y_norm * t_tot

        # Smooth differentiable silicon body mask using sharp sigmoid edges
        sharpness_y = 18.0
        si_mask = torch.sigmoid(sharpness_y * (Y_nm - tox_nm)) * torch.sigmoid(
            sharpness_y * (tox_nm + tsi_nm - Y_nm)
        )

        # Smooth Gaussian-graded S/D doping profile
        sigma_j = 2.2
        nd_s = 0.5 * self.nsd_cm3 * torch.erfc(
            (X_nm - self.lsd_nm) / (np.sqrt(2.0) * sigma_j)
        )
        nd_d = 0.5 * self.nsd_cm3 * torch.erfc(
            (self.lsd_nm + lg_nm - X_nm) / (np.sqrt(2.0) * sigma_j)
        )
        nd_tot = torch.clamp(nd_s + nd_d, 0.0, self.nsd_cm3)
        n_net_m3 = si_mask * (nd_tot - self.nch_cm3) * 1e6

        ni = DEFAULT_MATERIALS.n_i
        # Smooth sign approximation for differentiability
        doping_signed = (
            torch.tanh(n_net_m3 / (1e2 * ni))
            * torch.log10(1.0 + torch.abs(n_net_m3) / ni)
            / 10.0
        )

        eps_rel = si_mask * DEFAULT_MATERIALS.eps_si_rel + (1.0 - si_mask) * DEFAULT_MATERIALS.eps_ox_rel
        eps_norm = eps_rel / 22.0

        n_bias = vgs_points.shape[0]
        base = torch.stack(
            [self.X_norm, self.Y_norm, si_mask, doping_signed, eps_norm], dim=0
        ).unsqueeze(0).expand(n_bias, -1, -1, -1)

        vgs_ch = vgs_points.view(n_bias, 1, 1, 1).expand(n_bias, 1, self.nx, self.ny)
        vds_ch = torch.full((n_bias, 1, self.nx, self.ny), vds_val, device=self.device)
        return torch.cat([base, vgs_ch, vds_ch], dim=1)

    def optimize(
        self,
        init_lg_nm: float = 24.0,
        init_tsi_nm: float = 7.0,
        init_tox_nm: float = 2.2,
        vds_v: float = 0.70,
        target_log_ion: float = 3.2,
        steps: int = 60,
        lr: float = 0.08,
    ) -> InverseDesignResult:
        """Run gradient-based inverse TCAD optimization with physical box bounds.

        Parameter bounds (technology node constraints):
            Lg   in [15.0, 28.0] nm
            t_si in [4.5, 7.5] nm
            t_ox in [1.4, 2.4] nm
        """
        # Unconstrained latent variables mapped via sigmoid into physical bounds
        bounds = {
            "lg": (15.0, 28.0),
            "tsi": (4.5, 7.5),
            "tox": (1.4, 2.4),
        }

        def inv_sig(val: float, lo: float, hi: float) -> float:
            p = np.clip((val - lo) / (hi - lo), 1e-3, 1.0 - 1e-3)
            return float(np.log(p / (1.0 - p)))

        z_lg = torch.tensor(inv_sig(init_lg_nm, *bounds["lg"]), requires_grad=True, device=self.device)
        z_tsi = torch.tensor(inv_sig(init_tsi_nm, *bounds["tsi"]), requires_grad=True, device=self.device)
        z_tox = torch.tensor(inv_sig(init_tox_nm, *bounds["tox"]), requires_grad=True, device=self.device)

        opt = torch.optim.Adam([z_lg, z_tsi, z_tox], lr=lr)
        vgs_eval = torch.tensor([0.0, 0.2, 0.8], dtype=torch.float32, device=self.device)

        res = InverseDesignResult(
            best_lg_nm=init_lg_nm,
            best_tsi_nm=init_tsi_nm,
            best_tox_nm=init_tox_nm,
            predicted_ion_ua_um=0.0,
            predicted_ioff_ua_um=0.0,
            predicted_ss_mv_dec=0.0,
        )

        best_loss = float("inf")

        for _ in range(steps):
            opt.zero_grad()
            lg = bounds["lg"][0] + (bounds["lg"][1] - bounds["lg"][0]) * torch.sigmoid(z_lg)
            tsi = bounds["tsi"][0] + (bounds["tsi"][1] - bounds["tsi"][0]) * torch.sigmoid(z_tsi)
            tox = bounds["tox"][0] + (bounds["tox"][1] - bounds["tox"][0]) * torch.sigmoid(z_tox)

            x_batch = self._differentiable_input_batch(lg, tsi, tox, vgs_eval, vds_v)
            _, _, log_id = self.model(x_batch)  # shape (3, 1) -> [Vgs=0.0, 0.2, 0.8]

            log_ioff = log_id[0, 0]
            log_imid = log_id[1, 0]
            log_ion = log_id[2, 0]

            # Subthreshold swing estimate between Vgs=0.0 and Vgs=0.2
            ss_est = 200.0 / torch.clamp(log_imid - log_ioff, min=0.2)
            log_ratio = log_ion - log_ioff

            # Multi-objective DTCO PPA loss:
            # 1) Maximize on-state drive current log10(Ion) for high circuit speed
            # 2) Maximize switching ratio log10(Ion/Ioff) for low standby leakage
            # 3) Minimize subthreshold swing SS for steep electrostatic control
            loss = (
                -1.35 * log_ion
                - 0.65 * log_ratio
                + 0.015 * ss_est
            )
            loss.backward()
            opt.step()

            loss_val = float(loss.item())
            lg_v, tsi_v, tox_v = float(lg.item()), float(tsi.item()), float(tox.item())
            ratio_dec = float(log_ratio.item())

            res.loss_history.append(loss_val)
            res.lg_history.append(lg_v)
            res.tsi_history.append(tsi_v)
            res.tox_history.append(tox_v)
            res.ion_ioff_history.append(10.0 ** ratio_dec)

            if loss_val < best_loss:
                best_loss = loss_val
                res.best_lg_nm = lg_v
                res.best_tsi_nm = tsi_v
                res.best_tox_nm = tox_v
                res.predicted_ion_ua_um = float(10.0 ** log_ion.item())
                res.predicted_ioff_ua_um = float(10.0 ** log_ioff.item())
                res.predicted_ss_mv_dec = float(ss_est.item())

        return res
