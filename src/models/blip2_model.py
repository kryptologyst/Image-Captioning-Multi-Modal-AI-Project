"""BLIP-2 model implementation for image captioning."""

import logging
from typing import Any, Dict, Optional, Tuple, Union

import torch
from PIL import Image
from transformers import Blip2ForConditionalGeneration, Blip2Processor

from .base import BaseCaptioningModel

logger = logging.getLogger(__name__)


class BLIP2CaptioningModel(BaseCaptioningModel):
    """BLIP-2 model for image captioning."""

    def __init__(self, config: Dict[str, Any]) -> None:
        """Initialize BLIP-2 model.
        
        Args:
            config: Model configuration dictionary.
        """
        super().__init__(config)
        self.model_name = config.get("model_name", "Salesforce/blip2-opt-2.7b")
        self.max_length = config.get("max_length", 100)
        self.num_beams = config.get("num_beams", 5)
        self.temperature = config.get("temperature", 1.0)
        self.do_sample = config.get("do_sample", False)
        self.early_stopping = config.get("early_stopping", True)
        self.repetition_penalty = config.get("repetition_penalty", 1.0)
        self.length_penalty = config.get("length_penalty", 1.0)

    def load_model(self) -> None:
        """Load BLIP-2 model and processor."""
        try:
            logger.info(f"Loading BLIP-2 model: {self.model_name}")
            self.processor = Blip2Processor.from_pretrained(self.model_name)
            self.model = Blip2ForConditionalGeneration.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16 if self.device.type == "cuda" else torch.float32,
                device_map="auto" if self.device.type == "cuda" else None,
            )
            self.model.eval()
            logger.info("BLIP-2 model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load BLIP-2 model: {e}")
            raise

    def preprocess_image(self, image: Union[str, Image.Image]) -> torch.Tensor:
        """Preprocess image for BLIP-2 model.
        
        Args:
            image: Input image path or PIL Image.
            
        Returns:
            Preprocessed image tensor.
        """
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        
        inputs = self.processor(images=image, return_tensors="pt")
        return inputs["pixel_values"].to(self.device)

    def generate_caption(
        self,
        image: Union[str, Image.Image],
        max_length: Optional[int] = None,
        num_beams: Optional[int] = None,
        temperature: Optional[float] = None,
        do_sample: Optional[bool] = None,
        **kwargs: Any,
    ) -> str:
        """Generate caption using BLIP-2 model.
        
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
        if self.model is None or self.processor is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        # Use provided parameters or fall back to config defaults
        max_length = max_length or self.max_length
        num_beams = num_beams or self.num_beams
        temperature = temperature or self.temperature
        do_sample = do_sample if do_sample is not None else self.do_sample

        if isinstance(image, str):
            image = Image.open(image).convert("RGB")

        # Preprocess image
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)

        # Generate caption
        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_length=max_length,
                num_beams=num_beams,
                temperature=temperature,
                do_sample=do_sample,
                early_stopping=self.early_stopping,
                repetition_penalty=self.repetition_penalty,
                length_penalty=self.length_penalty,
                **kwargs,
            )

        # Decode caption
        caption = self.processor.decode(generated_ids[0], skip_special_tokens=True)
        return caption.strip()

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
        if self.model is None or self.processor is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        if isinstance(image, str):
            image = Image.open(image).convert("RGB")

        # Preprocess image
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)

        # Generate with output_attentions=True
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=self.max_length,
                num_beams=self.num_beams,
                temperature=self.temperature,
                do_sample=self.do_sample,
                early_stopping=self.early_stopping,
                repetition_penalty=self.repetition_penalty,
                length_penalty=self.length_penalty,
                output_attentions=True,
                return_dict_in_generate=True,
                **kwargs,
            )

        # Decode caption
        caption = self.processor.decode(outputs.sequences[0], skip_special_tokens=True)
        
        # Extract attention weights (last layer, last head)
        if hasattr(outputs, 'attentions') and outputs.attentions:
            attention_weights = outputs.attentions[-1][-1]  # Last layer, last head
        else:
            # Fallback: create dummy attention weights
            attention_weights = torch.zeros(1, 1, 1, 1)

        return caption.strip(), attention_weights

    def get_model_info(self) -> Dict[str, Any]:
        """Get BLIP-2 model information.
        
        Returns:
            Dictionary containing model metadata.
        """
        info = super().get_model_info()
        info.update({
            "model_name": self.model_name,
            "max_length": self.max_length,
            "num_beams": self.num_beams,
            "temperature": self.temperature,
            "do_sample": self.do_sample,
        })
        return info
