"""Model factory for creating captioning models."""

from typing import Any, Dict, Type

from .base import BaseCaptioningModel
from .blip_model import BLIPCaptioningModel
from .blip2_model import BLIP2CaptioningModel


class ModelFactory:
    """Factory class for creating captioning models."""

    _models: Dict[str, Type[BaseCaptioningModel]] = {
        "blip": BLIPCaptioningModel,
        "blip2": BLIP2CaptioningModel,
    }

    @classmethod
    def create_model(cls, model_type: str, config: Dict[str, Any]) -> BaseCaptioningModel:
        """Create a captioning model instance.
        
        Args:
            model_type: Type of model to create.
            config: Model configuration dictionary.
            
        Returns:
            Initialized model instance.
            
        Raises:
            ValueError: If model_type is not supported.
        """
        if model_type not in cls._models:
            available_models = ", ".join(cls._models.keys())
            raise ValueError(f"Unsupported model type: {model_type}. Available: {available_models}")
        
        model_class = cls._models[model_type]
        return model_class(config)

    @classmethod
    def get_available_models(cls) -> list[str]:
        """Get list of available model types.
        
        Returns:
            List of available model type names.
        """
        return list(cls._models.keys())

    @classmethod
    def register_model(cls, name: str, model_class: Type[BaseCaptioningModel]) -> None:
        """Register a new model type.
        
        Args:
            name: Model type name.
            model_class: Model class to register.
        """
        cls._models[name] = model_class
