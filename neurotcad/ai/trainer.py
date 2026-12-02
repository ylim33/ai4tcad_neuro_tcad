"""TCAD dataset generation and PI-FNO training pipeline."""

from dataclasses import dataclass, field
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from neurotcad.constants import DEFAULT_MATERIALS
from neurotcad.tcad.device import DeviceMesh, NanosheetMOSFET
from neurotcad.tcad.solver import DriftDiffusionSolver2D, TCADSolution
from neurotcad.ai.fno import PhysicsInformedFNO2d
from neurotcad.ai.physics_loss import PoissonPDELoss


def build_input_tensor(mesh: DeviceMesh, vgs: float, vds: float) -> np.ndarray:
    """Convert a 2D DeviceMesh + bias (Vgs, Vds) into a 7-channel FNO input array.

    Returns:
        Array of shape (7, Nx, Ny), dtype float32.
    """
    nx, ny = mesh.shape
    x_norm = mesh.X / (mesh.device.l_total + 1e-30)
    y_norm = mesh.Y / (mesh.device.t_total + 1e-30)
    si_mask = mesh.si_mask.astype(np.float32)

    ni = mesh.device.materials.n_i
    doping_signed = np.sign(mesh.n_net) * np.log10(1.0 + np.abs(mesh.n_net) / ni) / 10.0
    eps_norm = mesh.eps_rel / 22.0
    vgs_ch = np.full((nx, ny), vgs, dtype=np.float32)
    vds_ch = np.full((nx, ny), vds, dtype=np.float32)

    return np.stack(
        [x_norm, y_norm, si_mask, doping_signed, eps_norm, vgs_ch, vds_ch],
        axis=0,
    ).astype(np.float32)


class TCADDataset(Dataset):
    """PyTorch Dataset of 2D TCAD solutions across device geometries and biases."""

    def __init__(self, samples: list[dict[str, np.ndarray]]):
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        s = self.samples[idx]
        return {k: torch.from_numpy(v) for k, v in s.items()}

    @classmethod
    def generate(
        cls,
        lg_list_nm: list[float] = (16.0, 20.0, 26.0),
        tsi_list_nm: list[float] = (5.0, 7.0),
        tox_list_nm: list[float] = (1.6, 2.2),
        vgs_list: list[float] = (0.0, 0.2, 0.4, 0.6, 0.8),
        vds_list: list[float] = (0.05, 0.35, 0.70),
        nx: int = 48,
        ny: int = 24,
    ) -> tuple["TCADDataset", float]:
        """Run 2D Scharfetter-Gummel TCAD sweeps to create a multi-geometry dataset.

        Returns:
            (dataset, total_tcad_time_s)
        """
        samples: list[dict[str, np.ndarray]] = []
        t0 = time.perf_counter()

        for lg in lg_list_nm:
            for tsi in tsi_list_nm:
                for tox in tox_list_nm:
                    dev = NanosheetMOSFET(
                        lg_nm=lg, tsi_nm=tsi, tox_nm=tox, nx=nx, ny=ny
                    )
                    solver = DriftDiffusionSolver2D(dev)
                    mesh = solver.mesh
                    ni = dev.materials.n_i

                    for vds in vds_list:
                        sols = solver.sweep_id_vgs(list(vgs_list), vds=vds)
                        for sol in sols:
                            x_in = build_input_tensor(mesh, sol.vgs, sol.vds)
                            log_n_norm = np.where(
                                mesh.si_mask,
                                np.log10(np.maximum(sol.n, 1e-10) / ni) / 10.0,
                                0.0,
                            ).astype(np.float32)
                            log_id = np.array(
                                [np.log10(max(sol.id_ua_per_um, 1e-15))],
                                dtype=np.float32,
                            )
                            samples.append(
                                {
                                    "x": x_in,
                                    "psi": sol.psi[None, :, :].astype(np.float32),
                                    "log_n": log_n_norm[None, :, :],
                                    "log_id": log_id,
                                    "eps_rel": mesh.eps_rel[None, :, :].astype(np.float32),
                                    "si_mask": mesh.si_mask[None, :, :].astype(np.float32),
                                    "n_net": mesh.n_net[None, :, :].astype(np.float32),
                                    "dx": np.array([[[mesh.dx]]], dtype=np.float32),
                                    "dy": np.array([[[mesh.dy]]], dtype=np.float32),
                                }
                            )

        total_time = time.perf_counter() - t0
        return cls(samples), total_time


@dataclass
class TrainingHistory:
    """Tracks PI-FNO training and validation loss trajectories."""

    train_total: list[float] = field(default_factory=list)
    train_data: list[float] = field(default_factory=list)
    train_pde: list[float] = field(default_factory=list)
    val_psi_rel_l2: list[float] = field(default_factory=list)
    val_id_mae_dec: list[float] = field(default_factory=list)


class PIFNOTrainer:
    """Trains PhysicsInformedFNO2d with supervised TCAD + Poisson PDE residual loss."""

    def __init__(
        self,
        model: PhysicsInformedFNO2d,
        lr: float = 2.5e-3,
        pde_weight: float = 0.05,
        id_weight: float = 0.25,
        device: str = "cpu",
    ):
        self.model = model.to(device)
        self.device = device
        self.pde_weight = pde_weight
        self.id_weight = id_weight
        self.pde_loss_fn = PoissonPDELoss(n_i=DEFAULT_MATERIALS.n_i)
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    def fit(
        self,
        train_ds: Dataset,
        val_ds: Dataset,
        epochs: int = 80,
        batch_size: int = 16,
    ) -> TrainingHistory:
        """Train PI-FNO and return convergence history."""
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=max(epochs, 1)
        )
        history = TrainingHistory()
        mse = nn.MSELoss()

        for _ in range(epochs):
            self.model.train()
            ep_total, ep_data, ep_pde, n_batches = 0.0, 0.0, 0.0, 0

            for batch in train_loader:
                x = batch["x"].to(self.device)
                psi_gt = batch["psi"].to(self.device)
                log_n_gt = batch["log_n"].to(self.device)
                log_id_gt = batch["log_id"].to(self.device)
                si_mask = batch["si_mask"].to(self.device)

                self.optimizer.zero_grad()
                psi_pred, log_n_pred, log_id_pred = self.model(x)

                loss_psi = mse(psi_pred, psi_gt)
                # Mask carrier density loss strictly inside Silicon body
                loss_n = torch.mean(((log_n_pred - log_n_gt) * si_mask) ** 2)
                loss_id = mse(log_id_pred, log_id_gt)
                loss_data = loss_psi + loss_n + self.id_weight * loss_id

                loss_pde = self.pde_loss_fn(
                    psi_pred=psi_pred,
                    log_n_pred=log_n_pred,
                    eps_rel=batch["eps_rel"].to(self.device),
                    si_mask=si_mask,
                    n_net=batch["n_net"].to(self.device),
                    dx=batch["dx"].to(self.device),
                    dy=batch["dy"].to(self.device),
                )

                loss = loss_data + self.pde_weight * loss_pde
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 2.0)
                self.optimizer.step()

                ep_total += float(loss.item())
                ep_data += float(loss_data.item())
                ep_pde += float(loss_pde.item())
                n_batches += 1

            scheduler.step()
            history.train_total.append(ep_total / max(n_batches, 1))
            history.train_data.append(ep_data / max(n_batches, 1))
            history.train_pde.append(ep_pde / max(n_batches, 1))

            # Validation evaluation
            val_psi_l2, val_id_mae = self.evaluate(val_loader)
            history.val_psi_rel_l2.append(val_psi_l2)
            history.val_id_mae_dec.append(val_id_mae)

        return history

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> tuple[float, float]:
        """Compute validation relative L2 error on psi and MAE on log10(Id)."""
        self.model.eval()
        rel_l2_list, id_mae_list = [], []
        for batch in loader:
            x = batch["x"].to(self.device)
            psi_gt = batch["psi"].to(self.device)
            log_id_gt = batch["log_id"].to(self.device)

            psi_pred, _, log_id_pred = self.model(x)
            diff_norm = torch.linalg.norm((psi_pred - psi_gt).flatten(1), dim=1)
            gt_norm = torch.linalg.norm(psi_gt.flatten(1), dim=1) + 1e-8
            rel_l2_list.append(float(torch.mean(diff_norm / gt_norm).item()))
            id_mae_list.append(float(torch.mean(torch.abs(log_id_pred - log_id_gt)).item()))

        return float(np.mean(rel_l2_list)), float(np.mean(id_mae_list))
