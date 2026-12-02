"""Unit tests for PI-FNO architecture, Poisson PDE loss, and inverse design."""

import torch
from neurotcad.ai import (
    DifferentiableInverseDesigner,
    PhysicsInformedFNO2d,
    PoissonPDELoss,
)


def test_pifno_forward_and_pde_loss():
    """Verify PI-FNO output shapes and differentiable 2D Poisson PDE residual."""
    model = PhysicsInformedFNO2d(in_channels=7, width=16, modes1=8, modes2=6, n_layers=2)
    x = torch.randn(2, 7, 32, 16)
    psi_pred, log_n_pred, log_id_pred = model(x)

    assert psi_pred.shape == (2, 1, 32, 16)
    assert log_n_pred.shape == (2, 1, 32, 16)
    assert log_id_pred.shape == (2, 1)

    # Resolution invariance: evaluate the exact same spectral weights on a finer 48x24 mesh
    x_fine = torch.randn(1, 7, 48, 24)
    psi_f, log_n_f, log_id_f = model(x_fine)
    assert psi_f.shape == (1, 1, 48, 24)
    assert log_n_f.shape == (1, 1, 48, 24)
    assert log_id_f.shape == (1, 1)

    pde_loss_fn = PoissonPDELoss()
    eps_rel = torch.full((2, 1, 32, 16), 11.7)
    si_mask = torch.ones((2, 1, 32, 16))
    n_net = torch.full((2, 1, 32, 16), 1e22)
    dx = torch.full((2, 1, 1, 1), 1e-9)
    dy = torch.full((2, 1, 1, 1), 5e-10)

    loss = pde_loss_fn(psi_pred, log_n_pred, eps_rel, si_mask, n_net, dx, dy)
    assert torch.isfinite(loss) and loss.item() >= 0.0
    loss.backward()


def test_differentiable_inverse_designer():
    """Verify autograd inverse TCAD optimization runs within physical bounds."""
    model = PhysicsInformedFNO2d(in_channels=7, width=16, modes1=8, modes2=6, n_layers=2)
    designer = DifferentiableInverseDesigner(model, nx=32, ny=16)
    res = designer.optimize(steps=5, lr=0.05)

    assert 15.0 <= res.best_lg_nm <= 28.0
    assert 4.5 <= res.best_tsi_nm <= 7.5
    assert 1.4 <= res.best_tox_nm <= 2.4
    assert len(res.loss_history) == 5
