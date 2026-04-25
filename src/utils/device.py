"""Core utilities for device management and reproducibility."""

import os
import random
from typing import Optional, Union

import numpy as np
import torch
import torch.backends.cudnn as cudnn


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility.
    
    Args:
        seed: Random seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # Make CUDA operations deterministic
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # Set environment variables for additional reproducibility
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_device(device: Optional[str] = None) -> torch.device:
    """Get the best available device for computation.
    
    Args:
        device: Preferred device ('auto', 'cuda', 'mps', 'cpu').
        
    Returns:
        torch.device: The selected device.
    """
    if device is None or device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        else:
            return torch.device("cpu")
    
    return torch.device(device)


def setup_mixed_precision(use_mixed_precision: bool = True) -> None:
    """Configure mixed precision training settings.
    
    Args:
        use_mixed_precision: Whether to enable mixed precision.
    """
    if use_mixed_precision and torch.cuda.is_available():
        # Enable TensorFloat-32 for better performance on Ampere GPUs
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def get_model_dtype(device: torch.device) -> torch.dtype:
    """Get appropriate dtype for the given device.
    
    Args:
        device: Target device.
        
    Returns:
        torch.dtype: Appropriate dtype for the device.
    """
    if device.type == "cpu":
        return torch.float32
    elif device.type == "mps":
        return torch.float32  # MPS doesn't support float16 yet
    else:
        return torch.float16
