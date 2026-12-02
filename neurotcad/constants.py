"""Physical constants and semiconductor material parameters (SI units)."""

from dataclasses import dataclass

# Fundamental physical constants (SI)
Q_E: float = 1.602176634e-19       # Elementary charge [C]
K_B: float = 1.380649e-23          # Boltzmann constant [J/K]
EPS_0: float = 8.8541878128e-12    # Vacuum permittivity [F/m]
T_REF: float = 300.0               # Reference room temperature [K]
V_T: float = K_B * T_REF / Q_E     # Thermal voltage at 300K (~0.025852 V)


@dataclass(frozen=True)
class MaterialParams:
    """Silicon + High-k HfO2 gate stack parameters at 300 K."""

    eps_si_rel: float = 11.7           # Relative permittivity of Si
    eps_ox_rel: float = 22.0           # Relative permittivity of High-k HfO2
    n_i: float = 1.0e16                # Intrinsic carrier density of Si [m^-3] (1e10 cm^-3)
    mu_n0: float = 0.045               # Low-field electron mobility in nanosheet [m^2/(V*s)] (450 cm^2/Vs)
    mu_p0: float = 0.015               # Low-field hole mobility [m^2/(V*s)]
    v_sat: float = 1.07e5              # Electron saturation velocity in Si [m/s]
    beta_mob: float = 2.0              # Caughey-Thomas exponent
    tau_n: float = 1.0e-7              # SRH electron lifetime [s]
    tau_p: float = 1.0e-7              # SRH hole lifetime [s]
    phi_ms: float = 0.0                # Gate metal-semiconductor workfunction offset [V] (tuned for ~0.35V Vth)

    @property
    def eps_si(self) -> float:
        return self.eps_si_rel * EPS_0

    @property
    def eps_ox(self) -> float:
        return self.eps_ox_rel * EPS_0


DEFAULT_MATERIALS = MaterialParams()
