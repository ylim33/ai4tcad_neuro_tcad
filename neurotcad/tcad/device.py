"""2D GAA Nanosheet / Double-Gate MOSFET geometry, mesh, and doping profile."""

from dataclasses import dataclass
import numpy as np
from scipy.special import erfc

from neurotcad.constants import DEFAULT_MATERIALS, MaterialParams


@dataclass
class NanosheetMOSFET:
    """Parametric 2D cross-section of a Double-Gate / GAA Nanosheet n-MOSFET.

    Attributes:
        lg_nm: Gate length [nm].
        tsi_nm: Silicon nanosheet channel thickness [nm].
        tox_nm: Top and bottom high-k (HfO2) gate dielectric thickness [nm].
        lsd_nm: Source/drain extension length on each side [nm].
        nsd_cm3: Peak n+ source/drain donor doping [cm^-3].
        nch_cm3: Channel p-type acceptor doping [cm^-3].
        sigma_j_nm: Lateral Gaussian junction roll-off [nm].
        nx: Number of grid points along channel (x-direction).
        ny: Number of grid points vertically across gate stack (y-direction).
        materials: Semiconductor and dielectric material parameters.
    """

    lg_nm: float = 20.0
    tsi_nm: float = 6.0
    tox_nm: float = 2.0
    lsd_nm: float = 12.0
    nsd_cm3: float = 1.0e20
    nch_cm3: float = 1.0e16
    sigma_j_nm: float = 2.2
    nx: int = 48
    ny: int = 24
    materials: MaterialParams = DEFAULT_MATERIALS

    @property
    def lg(self) -> float:
        return self.lg_nm * 1e-9

    @property
    def tsi(self) -> float:
        return self.tsi_nm * 1e-9

    @property
    def tox(self) -> float:
        return self.tox_nm * 1e-9

    @property
    def lsd(self) -> float:
        return self.lsd_nm * 1e-9

    @property
    def l_total(self) -> float:
        return 2.0 * self.lsd + self.lg

    @property
    def t_total(self) -> float:
        return 2.0 * self.tox + self.tsi

    @property
    def eot_nm(self) -> float:
        """Equivalent Oxide Thickness (SiO2 eps_r = 3.9) in nm."""
        return self.tox_nm * (3.9 / self.materials.eps_ox_rel)

    def build_mesh(self) -> "DeviceMesh":
        """Construct the 2D structured mesh, material maps, masks, and doping."""
        x = np.linspace(0.0, self.l_total, self.nx)
        y = np.linspace(0.0, self.t_total, self.ny)
        dx = x[1] - x[0]
        dy = y[1] - y[0]
        X, Y = np.meshgrid(x, y, indexing="ij")  # shape (nx, ny)

        # Silicon nanosheet body mask
        si_mask = (Y >= self.tox - 1e-15) & (Y <= self.tox + self.tsi + 1e-15)
        # Ensure at least interior silicon rows exist
        if not np.any(si_mask):
            raise ValueError("Grid resolution ny is too coarse to resolve silicon body.")

        # Relative and absolute permittivity map
        eps_rel = np.where(si_mask, self.materials.eps_si_rel, self.materials.eps_ox_rel)
        eps = np.where(si_mask, self.materials.eps_si, self.materials.eps_ox)

        # Contact masks
        gate_x = (x >= self.lsd - 1e-15) & (x <= self.lsd + self.lg + 1e-15)
        gate_mask = np.zeros((self.nx, self.ny), dtype=bool)
        gate_mask[gate_x, 0] = True
        gate_mask[gate_x, -1] = True

        source_mask = np.zeros((self.nx, self.ny), dtype=bool)
        source_mask[0, :] = si_mask[0, :]

        drain_mask = np.zeros((self.nx, self.ny), dtype=bool)
        drain_mask[-1, :] = si_mask[-1, :]

        # Net doping profile N_net = N_D - N_A [m^-3]
        # Convert cm^-3 -> m^-3 (factor 1e6)
        nsd_m3 = self.nsd_cm3 * 1e6
        nch_m3 = self.nch_cm3 * 1e6
        sigma_j = self.sigma_j_nm * 1e-9

        nd_source = 0.5 * nsd_m3 * erfc((X - self.lsd) / (np.sqrt(2.0) * sigma_j))
        nd_drain = 0.5 * nsd_m3 * erfc((self.lsd + self.lg - X) / (np.sqrt(2.0) * sigma_j))
        nd_total = np.clip(nd_source + nd_drain, 0.0, nsd_m3)
        n_net = np.where(si_mask, nd_total - nch_m3, 0.0)

        return DeviceMesh(
            device=self,
            x=x,
            y=y,
            dx=dx,
            dy=dy,
            X=X,
            Y=Y,
            si_mask=si_mask,
            eps_rel=eps_rel,
            eps=eps,
            gate_mask=gate_mask,
            source_mask=source_mask,
            drain_mask=drain_mask,
            n_net=n_net,
        )


@dataclass
class DeviceMesh:
    """Discretized 2D TCAD mesh and spatial physical properties."""

    device: NanosheetMOSFET
    x: np.ndarray
    y: np.ndarray
    dx: float
    dy: float
    X: np.ndarray
    Y: np.ndarray
    si_mask: np.ndarray
    eps_rel: np.ndarray
    eps: np.ndarray
    gate_mask: np.ndarray
    source_mask: np.ndarray
    drain_mask: np.ndarray
    n_net: np.ndarray

    @property
    def shape(self) -> tuple[int, int]:
        return (self.device.nx, self.device.ny)
