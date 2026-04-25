"""Base model interface for image captioning."""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
from PIL import Image


class BaseCaptioningModel(ABC):
    """Abstract base class for image captioning models."""

    def __init__(self, config: Dict[str, Any]) -> None:
        """Initialize the model.
        
        Args:
            config: Model configuration dictionary.
        """
        self.config = config
        self.device = torch.device("cpu")
        self.model = None
        self.processor = None

    @abstractmethod
    def load_model(self) -> None:
        """Load the model and processor."""
        pass

    @abstractmethod
    def preprocess_image(self, image: Union[str, Image.Image]) -> torch.Tensor:
        """Preprocess image for model input.
        
        Args:
            image: Input image path or PIL Image.
            
        Returns:
            Preprocessed image tensor.
        """
        pass

    @abstractmethod
    def generate_caption(
        self,
        image: Union[str, Image.Image],
        max_length: Optional[int] = None,
        num_beams: Optional[int] = None,
        temperature: Optional[float] = None,
        do_sample: Optional[bool] = None,
        **kwargs: Any,
    ) -> str:
        """Generate caption for the given image.
        
        Args:
            image: Input image path or PIL Image.
            max_length: Maximum caption length.
            num_beams: Number of beams for beam search.
            temperature: Sampling temperature.
            do_sample: Whether to use sampling.
            **kwargs: Additional generation parameters.
            
        Returns:
            Generated caption string.
        """
        pass

    @abstractmethod
    def generate_caption_with_attention(
        self,
        image: Union[str, Image.Image],
        **kwargs: Any,
    ) -> Tuple[str, torch.Tensor]:
        """Generate caption with attention weights.
        
        Args:
            image: Input image path or PIL Image.
            **kwargs: Additional generation parameters.
            
        Returns:
            Tuple of (caption, attention_weights).
        """
        pass

    def to_device(self, device: Union[str, torch.device]) -> None:
        """Move model to specified device.
        
        Args:
            device: Target device.
        """
        self.device = torch.device(device)
        if self.model is not None:
            self.model = self.model.to(self.device)

    def get_model_info(self) -> Dict[str, Any]:
        """Get model information.
        
        Returns:
            Dictionary containing model metadata.
        """
        return {
            "model_type": self.__class__.__name__,
            "config": self.config,
            "device": str(self.device),
            "num_parameters": sum(p.numel() for p in self.model.parameters()) if self.model else 0,
        }
