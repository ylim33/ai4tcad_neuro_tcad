"""Semiconductor device Figures of Merit (FoM) extraction from TCAD sweeps."""

from dataclasses import dataclass
import numpy as np


@dataclass
class DeviceMetrics:
    """Standard nanoscale MOSFET electrical figures of merit."""

    vth_v: float                # Threshold voltage [V] (constant-current method)
    ss_mv_per_dec: float        # Subthreshold swing [mV/dec]
    i_on_ua_per_um: float       # On-state current at Vgs=Vdd [uA/um]
    i_off_ua_per_um: float      # Off-state leakage at Vgs=0 [uA/um]
    ion_ioff_ratio: float       # On/Off current ratio
    gm_max_ms_per_um: float     # Peak transconductance [mS/um]
    dibl_mv_per_v: float | None = None  # Drain-Induced Barrier Lowering [mV/V]


def extract_vth_constant_current(
    vgs: np.ndarray,
    id_ua_um: np.ndarray,
    i_thresh_ua_um: float = 1.0,
) -> float:
    """Extract Vth where Id crosses i_thresh (log-linear interpolation)."""
    log_id = np.log10(np.maximum(id_ua_um, 1e-20))
    target = np.log10(i_thresh_ua_um)
    if target <= log_id[0]:
        return float(vgs[0])
    if target >= log_id[-1]:
        return float(vgs[-1])
    return float(np.interp(target, log_id, vgs))


def extract_device_metrics(
    vgs: np.ndarray,
    id_high_vds: np.ndarray,
    vgs_low: np.ndarray | None = None,
    id_low_vds: np.ndarray | None = None,
    vds_low: float = 0.05,
    vds_high: float = 0.70,
    i_thresh_ua_um: float = 1.0,
) -> DeviceMetrics:
    """Extract Vth, SS, Ion, Ioff, Ion/Ioff, gm_max, and optional DIBL."""
    vgs = np.asarray(vgs, dtype=np.float64)
    id_high = np.asarray(id_high_vds, dtype=np.float64)

    vth_high = extract_vth_constant_current(vgs, id_high, i_thresh_ua_um=i_thresh_ua_um)

    # Subthreshold swing SS = min(dVgs / d(log10 Id)) * 1000 [mV/dec] in subthreshold region
    log_id = np.log10(np.maximum(id_high, 1e-20))
    dv = np.diff(vgs)
    dlogi = np.diff(log_id)
    valid = (vgs[:-1] < vth_high) & (dlogi > 1e-6)
    if np.any(valid):
        ss_candidates = (dv[valid] / dlogi[valid]) * 1000.0
        ss_mv_dec = float(np.min(ss_candidates))
    else:
        ss_mv_dec = float(np.min((dv / np.maximum(dlogi, 1e-9)) * 1000.0))

    i_off = float(id_high[0])
    i_on = float(id_high[-1])
    ion_ioff = i_on / max(i_off, 1e-20)

    # Transconductance gm = dId/dVgs [uA/um / V = uS/um -> *1e-3 for mS/um]
    gm = np.gradient(id_high, vgs) * 1e-3
    gm_max = float(np.max(gm))

    dibl = None
    if vgs_low is not None and id_low_vds is not None and vds_high > vds_low:
        vth_low = extract_vth_constant_current(
            np.asarray(vgs_low, dtype=np.float64),
            np.asarray(id_low_vds, dtype=np.float64),
            i_thresh_ua_um=i_thresh_ua_um,
        )
        dibl = float((vth_low - vth_high) / (vds_high - vds_low) * 1000.0)

    return DeviceMetrics(
        vth_v=vth_high,
        ss_mv_per_dec=ss_mv_dec,
        i_on_ua_per_um=i_on,
        i_off_ua_per_um=i_off,
        ion_ioff_ratio=ion_ioff,
        gm_max_ms_per_um=gm_max,
        dibl_mv_per_v=dibl,
    )
