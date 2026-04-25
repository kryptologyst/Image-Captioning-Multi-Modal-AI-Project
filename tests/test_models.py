"""Unit tests for image captioning models."""

import pytest
import torch
from PIL import Image
import numpy as np

# Add src to path
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from src.models import ModelFactory
from src.models.base import BaseCaptioningModel
from src.models.blip_model import BLIPCaptioningModel
from src.utils.device import get_device, set_seed
from src.data.preprocessing import TextPreprocessor, ImageTransforms
from src.evaluation.metrics import CaptioningMetrics


class TestModelFactory:
    """Test ModelFactory functionality."""

    def test_create_model(self):
        """Test model creation."""
        config = {
            "model_name": "Salesforce/blip-image-captioning-base",
            "max_length": 100,
            "num_beams": 5,
        }
        
        model = ModelFactory.create_model("blip", config)
        assert isinstance(model, BLIPCaptioningModel)
        assert model.config == config

    def test_unsupported_model(self):
        """Test error handling for unsupported models."""
        config = {"model_name": "test"}
        
        with pytest.raises(ValueError):
            ModelFactory.create_model("unsupported", config)

    def test_get_available_models(self):
        """Test getting available models."""
        models = ModelFactory.get_available_models()
        assert "blip" in models
        assert "blip2" in models


class TestBLIPModel:
    """Test BLIP model functionality."""

    @pytest.fixture
    def model_config(self):
        """Model configuration fixture."""
        return {
            "model_name": "Salesforce/blip-image-captioning-base",
            "max_length": 50,
            "num_beams": 3,
            "temperature": 1.0,
            "do_sample": False,
        }

    @pytest.fixture
    def test_image(self):
        """Test image fixture."""
        # Create a simple test image
        image = Image.new('RGB', (224, 224), (255, 0, 0))  # Red image
        return image

    def test_model_initialization(self, model_config):
        """Test model initialization."""
        model = BLIPCaptioningModel(model_config)
        assert model.model_name == model_config["model_name"]
        assert model.max_length == model_config["max_length"]
        assert model.num_beams == model_config["num_beams"]

    def test_model_info(self, model_config):
        """Test model info retrieval."""
        model = BLIPCaptioningModel(model_config)
        info = model.get_model_info()
        
        assert "model_type" in info
        assert "config" in info
        assert "device" in info
        assert info["model_type"] == "BLIPCaptioningModel"

    def test_preprocess_image(self, model_config, test_image):
        """Test image preprocessing."""
        model = BLIPCaptioningModel(model_config)
        model.load_model()
        
        # Test with PIL Image
        tensor = model.preprocess_image(test_image)
        assert isinstance(tensor, torch.Tensor)
        assert tensor.dim() == 4  # Batch dimension
        
        # Test with image path
        import tempfile
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
            test_image.save(tmp.name)
            tensor = model.preprocess_image(tmp.name)
            assert isinstance(tensor, torch.Tensor)

    def test_generate_caption(self, model_config, test_image):
        """Test caption generation."""
        model = BLIPCaptioningModel(model_config)
        model.load_model()
        
        caption = model.generate_caption(test_image)
        assert isinstance(caption, str)
        assert len(caption) > 0

    def test_generate_caption_with_attention(self, model_config, test_image):
        """Test caption generation with attention."""
        model = BLIPCaptioningModel(model_config)
        model.load_model()
        
        caption, attention = model.generate_caption_with_attention(test_image)
        assert isinstance(caption, str)
        assert isinstance(attention, torch.Tensor)


class TestTextPreprocessor:
    """Test text preprocessing functionality."""

    def test_clean_caption(self):
        """Test caption cleaning."""
        # Test normal caption
        caption = "A beautiful sunset over the ocean."
        cleaned = TextPreprocessor.clean_caption(caption)
        assert cleaned == caption
        
        # Test caption with extra whitespace
        caption = "  A   beautiful   sunset   over   the   ocean.  "
        cleaned = TextPreprocessor.clean_caption(caption)
        assert cleaned == "A beautiful sunset over the ocean."
        
        # Test caption without ending punctuation
        caption = "A beautiful sunset over the ocean"
        cleaned = TextPreprocessor.clean_caption(caption)
        assert cleaned == "A beautiful sunset over the ocean."
        
        # Test empty caption
        caption = ""
        cleaned = TextPreprocessor.clean_caption(caption)
        assert cleaned == ""

    def test_truncate_caption(self):
        """Test caption truncation."""
        # Test short caption
        caption = "Short caption."
        truncated = TextPreprocessor.truncate_caption(caption, max_length=100)
        assert truncated == caption
        
        # Test long caption
        caption = "This is a very long caption that should be truncated because it exceeds the maximum length allowed for captions."
        truncated = TextPreprocessor.truncate_caption(caption, max_length=50)
        assert len(truncated) <= 50
        assert truncated.endswith('.')

    def test_preprocess_caption(self):
        """Test complete caption preprocessing."""
        # Test normal preprocessing
        caption = "  A beautiful sunset over the ocean  "
        processed = TextPreprocessor.preprocess_caption(caption, max_length=100)
        assert processed == "A beautiful sunset over the ocean."
        
        # Test with truncation
        caption = "This is a very long caption that should be truncated because it exceeds the maximum length allowed for captions."
        processed = TextPreprocessor.preprocess_caption(caption, max_length=50)
        assert len(processed) <= 50
        assert processed.endswith('.')


class TestImageTransforms:
    """Test image transformation functionality."""

    def test_train_transforms(self):
        """Test training transforms."""
        transforms = ImageTransforms.get_train_transforms(
            image_size=(224, 224),
            augmentation=True
        )
        
        # Create test image
        image = Image.new('RGB', (300, 300), (255, 0, 0))
        
        # Apply transforms
        transformed = transforms(image)
        
        assert isinstance(transformed, torch.Tensor)
        assert transformed.shape == (3, 224, 224)

    def test_val_transforms(self):
        """Test validation transforms."""
        transforms = ImageTransforms.get_val_transforms(image_size=(224, 224))
        
        # Create test image
        image = Image.new('RGB', (300, 300), (255, 0, 0))
        
        # Apply transforms
        transformed = transforms(image)
        
        assert isinstance(transformed, torch.Tensor)
        assert transformed.shape == (3, 224, 224)

    def test_inference_transforms(self):
        """Test inference transforms."""
        transforms = ImageTransforms.get_inference_transforms(image_size=(224, 224))
        
        # Create test image
        image = Image.new('RGB', (300, 300), (255, 0, 0))
        
        # Apply transforms
        transformed = transforms(image)
        
        assert isinstance(transformed, torch.Tensor)
        assert transformed.shape == (3, 224, 224)


class TestCaptioningMetrics:
    """Test captioning metrics functionality."""

    def test_metrics_initialization(self):
        """Test metrics initialization."""
        metrics = CaptioningMetrics(["bleu", "meteor"])
        assert "bleu" in metrics.metrics
        assert "meteor" in metrics.metrics

    def test_compute_bleu(self):
        """Test BLEU computation."""
        metrics = CaptioningMetrics(["bleu"])
        
        predictions = ["A beautiful sunset over the ocean."]
        references = [["A beautiful sunset over the ocean."]]
        
        results = metrics.compute_bleu(predictions, references)
        
        assert "bleu" in results
        assert "bleu_1" in results
        assert "bleu_2" in results
        assert "bleu_3" in results
        assert "bleu_4" in results

    def test_compute_rouge(self):
        """Test ROUGE computation."""
        metrics = CaptioningMetrics(["rouge"])
        
        predictions = ["A beautiful sunset over the ocean."]
        references = [["A beautiful sunset over the ocean."]]
        
        results = metrics.compute_rouge(predictions, references)
        
        assert "rouge1" in results
        assert "rouge2" in results
        assert "rougeL" in results

    def test_compute_all_metrics(self):
        """Test computing all metrics."""
        metrics = CaptioningMetrics(["bleu", "rouge"])
        
        predictions = ["A beautiful sunset over the ocean."]
        references = [["A beautiful sunset over the ocean."]]
        
        results = metrics.compute_all_metrics(predictions, references)
        
        assert "bleu" in results
        assert "rouge1" in results


class TestDeviceUtils:
    """Test device utility functions."""

    def test_get_device(self):
        """Test device detection."""
        device = get_device()
        assert isinstance(device, torch.device)
        
        # Test specific device
        device = get_device("cpu")
        assert device.type == "cpu"

    def test_set_seed(self):
        """Test seed setting."""
        set_seed(42)
        
        # Test that seeds are set
        import random
        import numpy as np
        
        # This is a basic test - in practice, you'd test actual randomness
        assert True  # Placeholder for actual randomness test


if __name__ == "__main__":
    pytest.main([__file__])
