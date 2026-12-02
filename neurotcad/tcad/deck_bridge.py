"""Automated Bridge between NeuroTCAD AI Optimizer and Commercial TCAD Decks.

Generates parameterized Synopsys Sentaurus (SDE / SProcess / SDevice) and
Silvaco Atlas (.in) decks directly from AI-discovered optimal device dimensions
(Lg, t_si, t_ox, N_sd), and parses SVisual CSV / Atlas log outputs back into
NeuroTCAD for closed-loop AI-TCAD training.
"""

from pathlib import Path
import re

from neurotcad.tcad.device import NanosheetMOSFET


def export_sentaurus_sde_deck(
    device: NanosheetMOSFET,
    template_path: str | Path,
    output_path: str | Path,
) -> Path:
    """Write a parameterized Synopsys Sentaurus SDE (.cmd) deck for a device."""
    text = Path(template_path).read_text(encoding="utf-8")
    replacements = {
        r"\(define Lg\s+[0-9.eE+-]+\)": f"(define Lg    {device.lg_nm * 1e-3:.5f})",
        r"\(define Tsi\s+[0-9.eE+-]+\)": f"(define Tsi   {device.tsi_nm * 1e-3:.5f})",
        r"\(define Tox\s+[0-9.eE+-]+\)": f"(define Tox   {device.tox_nm * 1e-3:.5f})",
        r"\(define Lsd\s+[0-9.eE+-]+\)": f"(define Lsd   {device.lsd_nm * 1e-3:.5f})",
        r"\(define Nsd\s+[0-9.eE+-]+\)": f"(define Nsd   {device.nsd_cm3:.3e})",
        r"\(define Nch\s+[0-9.eE+-]+\)": f"(define Nch   {device.nch_cm3:.3e})",
    }
    for pattern, repl in replacements.items():
        text = re.sub(pattern, repl, text)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return out


def export_silvaco_atlas_deck(
    device: NanosheetMOSFET,
    template_path: str | Path,
    output_path: str | Path,
) -> Path:
    """Write a parameterized Silvaco Atlas (.in) deck for a device."""
    text = Path(template_path).read_text(encoding="utf-8")
    replacements = {
        r"set lg=[0-9.eE+-]+": f"set lg={device.lg_nm * 1e-3:.5f}",
        r"set tsi=[0-9.eE+-]+": f"set tsi={device.tsi_nm * 1e-3:.5f}",
        r"set tox=[0-9.eE+-]+": f"set tox={device.tox_nm * 1e-3:.5f}",
        r"set lsd=[0-9.eE+-]+": f"set lsd={device.lsd_nm * 1e-3:.5f}",
    }
    for pattern, repl in replacements.items():
        text = re.sub(pattern, repl, text)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return out
