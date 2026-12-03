"""Physics-Informed Fourier Neural Operator (PI-FNO) and Inverse TCAD Design."""

from .fno import PhysicsInformedFNO2d, SpectralConv2d
from .hard_physics_sg import DifferentiableSGLayer2d, ImplicitSGLayer2d, torch_bernoulli
from .inverse_design import DifferentiableInverseDesigner, InverseDesignResult
from .physics_loss import PoissonPDELoss
from .trainer import PIFNOTrainer, TCADDataset, TrainingHistory, build_input_tensor

__all__ = [
    "SpectralConv2d",
    "PhysicsInformedFNO2d",
    "DifferentiableSGLayer2d",
    "ImplicitSGLayer2d",
    "torch_bernoulli",
    "PoissonPDELoss",
    "TCADDataset",
    "PIFNOTrainer",
    "TrainingHistory",
    "build_input_tensor",
    "DifferentiableInverseDesigner",
    "InverseDesignResult",
]
