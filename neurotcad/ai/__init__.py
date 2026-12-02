"""Physics-Informed Fourier Neural Operator (PI-FNO) and Inverse TCAD Design."""

from .fno import PhysicsInformedFNO2d, SpectralConv2d
from .inverse_design import DifferentiableInverseDesigner, InverseDesignResult
from .physics_loss import PoissonPDELoss
from .trainer import PIFNOTrainer, TCADDataset, TrainingHistory, build_input_tensor

__all__ = [
    "SpectralConv2d",
    "PhysicsInformedFNO2d",
    "PoissonPDELoss",
    "TCADDataset",
    "PIFNOTrainer",
    "TrainingHistory",
    "build_input_tensor",
    "DifferentiableInverseDesigner",
    "InverseDesignResult",
]
