"""CMOS Inverter & 3-Stage Ring Oscillator Circuit Simulator using Neural Compact Models.

Bridges device-level TCAD optimizations to circuit-level Power-Performance-Area (PPA)
metrics: VTC, Noise Margins (NMH/NML), Inverter Delay (tpd), and Ring Oscillator
Frequency (f_osc).
"""

from dataclasses import dataclass
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from neurotcad.circuit.veriloga import NeuralCompactModel


@dataclass
class InverterResult:
    """DC and transient metrics for a CMOS inverter built from the neural compact model."""

    vin_v: np.ndarray
    vout_v: np.ndarray
    vm_v: float                # Switching threshold Vm (Vout = Vin) [V]
    peak_gain: float           # Maximum DC voltage gain |dVout/dVin|
    nm_h_v: float              # High noise margin [V]
    nm_l_v: float              # Low noise margin [V]
    tpd_ps: float              # Average propagation delay (tpHL + tpLH)/2 [ps]


@dataclass
class RingOscillatorResult:
    """Transient simulation result for a 3-stage CMOS Ring Oscillator."""

    time_ps: np.ndarray
    v_nodes: np.ndarray        # shape (3, N_t) voltages [V]
    freq_ghz: float            # Oscillation frequency [GHz]
    stage_delay_ps: float      # Per-stage delay 1 / (6 * f_osc) [ps]
    avg_power_uw: float        # Average dynamic + static power [uW]


class CMOSCircuitSimulator:
    """Circuit simulator evaluating NMOS/PMOS compact models in CMOS logic stages."""

    def __init__(
        self,
        nmos_model: NeuralCompactModel,
        vdd: float = 0.75,
        width_n_um: float = 0.15,
        width_p_um: float = 0.20,
        c_load_ff: float = 2.6,
    ):
        self.model = nmos_model
        self.vdd = vdd
        self.width_n_um = width_n_um
        self.width_p_um = width_p_um
        self.c_load_f = c_load_ff * 1e-15

    def _id_nmos_a(self, vgs: float, vds: float) -> float:
        """NMOS drain current in Amperes."""
        id_ua_um = float(self.model.predict_np(vgs, vds))
        return self.width_n_um * 1e-6 * id_ua_um

    def _id_pmos_a(self, vsg: float, vsd: float) -> float:
        """Matched PMOS source-drain current in Amperes (symmetric CMOS sizing)."""
        # Matched PMOS scaled by Wp/Wn with slightly lower hole mobility factor (0.74)
        id_ua_um = float(self.model.predict_np(vsg, vsd))
        return self.width_p_um * 0.74 * 1e-6 * id_ua_um

    def simulate_inverter(self, n_vtc: int = 81) -> InverterResult:
        """Compute DC Voltage Transfer Characteristic (VTC) and step propagation delay."""
        vin_arr = np.linspace(0.0, self.vdd, n_vtc)
        vout_arr = np.zeros_like(vin_arr)

        for idx, vin in enumerate(vin_arr):
            def kcl(vout: float) -> float:
                i_n = self._id_nmos_a(vin, vout)
                i_p = self._id_pmos_a(self.vdd - vin, self.vdd - vout)
                return i_p - i_n

            f_lo = kcl(0.0)
            f_hi = kcl(self.vdd)
            if f_lo * f_hi <= 0.0:
                vout_arr[idx] = brentq(kcl, 0.0, self.vdd, xtol=1e-6)
            else:
                vout_arr[idx] = self.vdd if abs(f_hi) < abs(f_lo) else 0.0

        # Switching threshold Vm where Vout == Vin
        vm = float(np.interp(0.0, (vin_arr - vout_arr), vin_arr))

        # DC gain |dVout / dVin| and Noise Margins (unity-gain points)
        slope = np.gradient(vout_arr, vin_arr)
        peak_gain = float(np.max(np.abs(slope)))
        unity_idx = np.where(slope <= -1.0)[0]
        if len(unity_idx) >= 2:
            vil = float(vin_arr[unity_idx[0]])
            voh = float(vout_arr[unity_idx[0]])
            vih = float(vin_arr[unity_idx[-1]])
            vol = float(vout_arr[unity_idx[-1]])
        else:
            vil, voh, vih, vol = 0.3 * self.vdd, 0.95 * self.vdd, 0.7 * self.vdd, 0.05 * self.vdd

        nm_h = max(voh - vih, 0.0)
        nm_l = max(vil - vol, 0.0)

        # Transient propagation delay tpHL and tpLH
        t_end = 40e-12  # 40 ps window

        def rhs_hl(_t: float, y: np.ndarray) -> np.ndarray:
            vout = float(np.clip(y[0], 0.0, self.vdd))
            return np.array([(self._id_pmos_a(0.0, self.vdd - vout) - self._id_nmos_a(self.vdd, vout)) / self.c_load_f])

        def rhs_lh(_t: float, y: np.ndarray) -> np.ndarray:
            vout = float(np.clip(y[0], 0.0, self.vdd))
            return np.array([(self._id_pmos_a(self.vdd, self.vdd - vout) - self._id_nmos_a(0.0, vout)) / self.c_load_f])

        t_eval = np.linspace(0.0, t_end, 400)
        sol_hl = solve_ivp(rhs_hl, (0.0, t_end), [self.vdd], method="Radau", t_eval=t_eval)
        sol_lh = solve_ivp(rhs_lh, (0.0, t_end), [0.0], method="Radau", t_eval=t_eval)

        v_half = 0.5 * self.vdd
        # Interpolate crossing of Vdd/2
        tphl = float(np.interp(v_half, sol_hl.y[0][::-1], t_eval[::-1])) * 1e12
        tplh = float(np.interp(v_half, sol_lh.y[0], t_eval)) * 1e12
        tpd_ps = 0.5 * (tphl + tplh)

        return InverterResult(
            vin_v=vin_arr,
            vout_v=vout_arr,
            vm_v=vm,
            peak_gain=peak_gain,
            nm_h_v=nm_h,
            nm_l_v=nm_l,
            tpd_ps=tpd_ps,
        )

    def simulate_ring_oscillator(self, t_end_ps: float = 120.0, n_points: int = 600) -> RingOscillatorResult:
        """Simulate a 3-stage CMOS Ring Oscillator and extract f_osc & stage delay."""
        t_end_s = t_end_ps * 1e-12
        t_eval = np.linspace(0.0, t_end_s, n_points)

        def ro_ode(_t: float, y: np.ndarray) -> np.ndarray:
            v0, v1, v2 = np.clip(y, 0.0, self.vdd)
            i0 = self._id_pmos_a(self.vdd - v2, self.vdd - v0) - self._id_nmos_a(v2, v0)
            i1 = self._id_pmos_a(self.vdd - v0, self.vdd - v1) - self._id_nmos_a(v0, v1)
            i2 = self._id_pmos_a(self.vdd - v1, self.vdd - v2) - self._id_nmos_a(v1, v2)
            return np.array([i0, i1, i2]) / self.c_load_f

        # Slight asymmetric initial condition to break metastable equilibrium
        y0 = [self.vdd, 0.0, 0.1 * self.vdd]
        sol = solve_ivp(ro_ode, (0.0, t_end_s), y0, method="Radau", t_eval=t_eval, rtol=1e-5, atol=1e-7)
        v_nodes = sol.y  # shape (3, n_points)
        time_ps = sol.t * 1e12

        # Detect rising-edge crossings of Vdd/2 on node 0 after initial startup
        v0 = v_nodes[0]
        v_half = 0.5 * self.vdd
        crossings = []
        for k in range(1, len(v0)):
            if v0[k - 1] < v_half <= v0[k]:
                frac = (v_half - v0[k - 1]) / (v0[k] - v0[k - 1] + 1e-12)
                crossings.append(time_ps[k - 1] + frac * (time_ps[k] - time_ps[k - 1]))

        if len(crossings) >= 2:
            # Use steady-state periods (skip first cycle if available)
            periods_ps = np.diff(crossings[1:] if len(crossings) >= 3 else crossings)
            period_ps = float(np.mean(periods_ps))
            freq_ghz = 1000.0 / max(period_ps, 1e-6)  # 1 / (ps * 1e-12) / 1e9 = 1000 / ps
            stage_delay_ps = period_ps / 6.0
        else:
            freq_ghz = 0.0
            stage_delay_ps = float("inf")

        # Dynamic + static average power: sum over 3 stages of Vdd * I_pmos(t)
        p_inst_w = np.zeros(len(time_ps))
        for k in range(len(time_ps)):
            v0k, v1k, v2k = np.clip(v_nodes[:, k], 0.0, self.vdd)
            i_supply = (
                self._id_pmos_a(self.vdd - v2k, self.vdd - v0k)
                + self._id_pmos_a(self.vdd - v0k, self.vdd - v1k)
                + self._id_pmos_a(self.vdd - v1k, self.vdd - v2k)
            )
            p_inst_w[k] = self.vdd * i_supply
        avg_power_uw = float(np.mean(p_inst_w[len(time_ps) // 4 :])) * 1e6

        return RingOscillatorResult(
            time_ps=time_ps,
            v_nodes=v_nodes,
            freq_ghz=freq_ghz,
            stage_delay_ps=stage_delay_ps,
            avg_power_uw=avg_power_uw,
        )
