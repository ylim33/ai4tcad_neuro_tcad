"""Unit tests for Differentiable SG Conservation Layer & Atomistic RDF/WFV Variability."""

import numpy as np
import torch

from neurotcad.ai import (
    DifferentiableSGLayer2d,
    ImplicitSGLayer2d,
    PhysicsInformedFNO2d,
    torch_bernoulli,
)
from neurotcad.tcad import (
    DriftDiffusionSolver2D,
    NanosheetMOSFET,
    apply_atomistic_rdf,
    run_pifno_variability_monte_carlo,
)


def test_torch_bernoulli_autograd_and_equilibrium_sg():
    """Verify autograd stability at z=0 and exact zero current in thermal equilibrium."""
    z = torch.tensor([-80.0, -1e-5, 0.0, 1e-5, 80.0], requires_grad=True)
    b = torch_bernoulli(z)
    assert torch.all(torch.isfinite(b))
    b.sum().backward()
    assert torch.all(torch.isfinite(z.grad))
    assert np.isclose(float(z.grad[2].item()), -0.5, atol=1e-5)

    # Thermal equilibrium identity: when n(x) = n_i * exp(psi(x)/V_T), SG current == 0!
    sg = DifferentiableSGLayer2d()
    psi = torch.linspace(0.0, 0.4, 24).view(1, 1, 24, 1).expand(1, 1, 24, 12).clone()
    psi.requires_grad_(True)
    vt = 0.02585199
    log_n_norm = (psi / vt) / np.log(10.0) / 10.0
    si = torch.ones(1, 1, 24, 12)
    dx = torch.full((1, 1, 1, 1), 1e-9)
    dy = torch.full((1, 1, 1, 1), 5e-10)

    out = sg(psi, log_n_norm, si, dx, dy)
    assert torch.max(torch.abs(out["id_profile_ua_um"])).item() < 1e-3
    out["conservation_loss"].backward()
    assert torch.all(torch.isfinite(psi.grad))

    # ImplicitSGLayer2d: exact Kirchhoff conservation (CV < 1e-9% in float64) even under noisy potential!
    torch.manual_seed(42)
    dev = NanosheetMOSFET(lg_nm=20.0, tsi_nm=6.0, tox_nm=2.0, nx=32, ny=18)
    solver = DriftDiffusionSolver2D(dev)
    si_rows = solver.mesh.si_mask[0]
    n0, _ = solver._ohmic_equilibrium(solver.mesh.n_net)
    noisy_psi = torch.linspace(0.5, 1.2, 32).view(1, 32, 1).expand(1, 32, int(np.sum(si_rows))) + 0.02 * torch.randn(1, 32, int(np.sum(si_rows)))
    noisy_psi.requires_grad_(True)
    ns = torch.tensor(n0[0, si_rows][None, ...], dtype=torch.float32)
    nd = torch.tensor(n0[-1, si_rows][None, ...], dtype=torch.float32)

    isg = ImplicitSGLayer2d()
    n_isg, id_prof = isg(noisy_psi, ns, nd, solver.mesh.dx, solver.mesh.dy)
    assert torch.all(n_isg > 0.0)
    cv_pct = float((torch.std(id_prof[0]) / torch.mean(id_prof[0])).detach().item() * 100.0)
    assert cv_pct < 1e-9
    id_prof.mean().backward()
    assert torch.all(torch.isfinite(noisy_psi.grad))


def test_atomistic_rdf_wfv_monte_carlo():
    """Verify Poisson discrete RDF doping and PI-FNO Monte Carlo variability engine."""
    dev = NanosheetMOSFET(lg_nm=20.0, tsi_nm=6.0, tox_nm=2.0, nx=48, ny=24)
    mesh = dev.build_mesh()
    rng = np.random.default_rng(7)
    rdf_net = apply_atomistic_rdf(mesh, rng, w_eff_nm=25.0)
    assert rdf_net.shape == mesh.n_net.shape
    assert np.all(rdf_net[~mesh.si_mask] == 0.0)

    model = PhysicsInformedFNO2d(in_channels=7, width=16, modes1=8, modes2=6, n_layers=2)
    summary, payload = run_pifno_variability_monte_carlo(model, n_devices=12)
    assert summary.n_devices == 12
    assert payload["curves"].shape == (12, 9)
