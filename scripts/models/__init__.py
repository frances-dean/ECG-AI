"""ECG model registry package."""

from scripts.models.counterfactual import Counterfactual_NoECG, ECG1D_ResNet_Counterfactual
from scripts.models.decomposed import ECGResNet1D_Decomposed_Treatments
from scripts.models.ecgfm import ECGFM
from scripts.models.resnet import (
    ECGResNet1D,
    ECGResNet1D_Adaptable_Kernels,
    ECGResNet1D_Improved,
    ECGResNet1D_Tabular_Treatments,
    ECGResNet1D_Tabular_Treatments_Improved,
    ECGResNet1D_for_Pairs,
)
from scripts.models.sota import ECGConformer1D, ECGConvNeXt1D, ECGInceptionNeXt1D
from scripts.models.transformer import ECGTransformer_Tabular_Treatments, PositionalEncoding

__all__ = [
    "ECGResNet1D",
    "ECGResNet1D_Improved",
    "ECGResNet1D_Adaptable_Kernels",
    "ECGResNet1D_Tabular_Treatments",
    "ECGResNet1D_Tabular_Treatments_Improved",
    "ECGResNet1D_Decomposed_Treatments",
    "ECGResNet1D_for_Pairs",
    "PositionalEncoding",
    "ECGTransformer_Tabular_Treatments",
    "ECG1D_ResNet_Counterfactual",
    "Counterfactual_NoECG",
    "ECGFM",
    "ECGConvNeXt1D",
    "ECGConformer1D",
    "ECGInceptionNeXt1D",
]
