"""Optional PyTorch adapters. Core VirtLab imports remain independent of torch."""

from .dataset import DemonstrationDataset
from .policy import TorchPolicy, from_policy, load_weights, save_weights

__all__ = ["DemonstrationDataset", "TorchPolicy", "from_policy", "load_weights", "save_weights"]
