"""Integration tests for the image captioning pipeline."""

import pytest
import torch
from PIL import Image
import tempfile
import json
from pathlib import Path

# Add src to path
import sys
sys.path.append(str(Path(__file__).parent.parent))

from src.data.dataset import ImageCaptionDataset, ImageCaptionDataModule
from src.models import ModelFactory
from src.evaluation.metrics import CaptioningMetrics
from src.utils.device import get_device, set_seed


class TestDataPipeline:
    """Test data pipeline functionality."""

    @pytest.fixture
    def temp_data_dir(self):
        """Create temporary data directory with test data."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            data_dir = Path(tmp_dir)
            
            # Create directories
            images_dir = data_dir / "images"
            annotations_dir = data_dir / "annotations"
            images_dir.mkdir(parents=True)
            annotations_dir.mkdir(parents=True)
            
            # Create test images
            for i in range(3):
                img = Image.new('RGB', (224, 224), (255, 0, 0))
                img.save(images_dir / f"test_{i:03d}.jpg")
            
            # Create test annotations
            annotations = [
                {
                    "id": i,
                    "image_id": f"test_{i:03d}",
                    "image_path": f"test_{i:03d}.jpg",
                    "caption": f"Test caption {i}"
                }
                for i in range(3)
            ]
            
            with open(annotations_dir / "train.json", 'w') as f:
                json.dump(annotations, f)
            
            yield data_dir

    def test_dataset_loading(self, temp_data_dir):
        """Test dataset loading."""
        dataset = ImageCaptionDataset(
            data_dir=temp_data_dir,
            split="train"
        )
        
        assert len(dataset) == 3
        
        # Test getting an item
        item = dataset[0]
        assert "image" in item
        assert "caption" in item
        assert "image_id" in item
        assert isinstance(item["image"], Image.Image)
        assert isinstance(item["caption"], str)

    def test_data_module(self, temp_data_dir):
        """Test data module functionality."""
        data_module = ImageCaptionDataModule(
            data_dir=temp_data_dir,
            batch_size=2,
            num_workers=0  # Use 0 for testing
        )
        
        data_module.setup("fit")
        
        # Test train dataloader
        train_loader = data_module.train_dataloader()
        batch = next(iter(train_loader))
        
        assert "images" in batch
        assert "captions" in batch
        assert "image_ids" in batch
        assert batch["images"].shape[0] == 2  # Batch size

    def test_toy_dataset_creation(self):
        """Test toy dataset creation when no data exists."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            data_dir = Path(tmp_dir)
            
            dataset = ImageCaptionDataset(
                data_dir=data_dir,
                split="train"
            )
            
            # Should create toy dataset
            assert len(dataset) > 0
            
            # Test getting an item
            item = dataset[0]
            assert "image" in item
            assert "caption" in item


class TestModelPipeline:
    """Test complete model pipeline."""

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
        return Image.new('RGB', (224, 224), (255, 0, 0))

    def test_model_loading_and_inference(self, model_config, test_image):
        """Test complete model loading and inference pipeline."""
        # Set up device and seed
        device = get_device("cpu")  # Use CPU for testing
        set_seed(42)
        
        # Create model
        model = ModelFactory.create_model("blip", model_config)
        model.load_model()
        model.to_device(device)
        
        # Test inference
        caption = model.generate_caption(test_image)
        assert isinstance(caption, str)
        assert len(caption) > 0
        
        # Test inference with attention
        caption_with_attn, attention = model.generate_caption_with_attention(test_image)
        assert isinstance(caption_with_attn, str)
        assert isinstance(attention, torch.Tensor)

    def test_model_info(self, model_config):
        """Test model information retrieval."""
        model = ModelFactory.create_model("blip", model_config)
        model.load_model()
        
        info = model.get_model_info()
        assert "model_type" in info
        assert "config" in info
        assert "device" in info
        assert "num_parameters" in info
        assert info["num_parameters"] > 0


class TestEvaluationPipeline:
    """Test evaluation pipeline."""

    def test_metrics_computation(self):
        """Test metrics computation pipeline."""
        metrics = CaptioningMetrics(["bleu", "rouge"])
        
        predictions = [
            "A beautiful sunset over the ocean.",
            "A cat sitting on a windowsill.",
            "People having a picnic in the park."
        ]
        
        references = [
            ["A beautiful sunset over the ocean."],
            ["A cat sitting on a windowsill."],
            ["People having a picnic in the park."]
        ]
        
        results = metrics.compute_all_metrics(predictions, references)
        
        assert "bleu" in results
        assert "rouge1" in results
        assert "rouge2" in results
        assert "rougeL" in results

    def test_leaderboard_creation(self):
        """Test leaderboard creation."""
        metrics = CaptioningMetrics(["bleu", "rouge"])
        
        results = {
            "model1": {"bleu": 0.5, "rouge1": 0.6},
            "model2": {"bleu": 0.6, "rouge1": 0.7},
        }
        
        leaderboard = metrics.create_leaderboard(results)
        assert isinstance(leaderboard, str)
        assert "model1" in leaderboard
        assert "model2" in leaderboard


class TestEndToEndPipeline:
    """Test complete end-to-end pipeline."""

    @pytest.fixture
    def temp_data_dir(self):
        """Create temporary data directory with test data."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            data_dir = Path(tmp_dir)
            
            # Create directories
            images_dir = data_dir / "images"
            annotations_dir = data_dir / "annotations"
            images_dir.mkdir(parents=True)
            annotations_dir.mkdir(parents=True)
            
            # Create test images
            for i in range(5):
                img = Image.new('RGB', (224, 224), (255, 0, 0))
                img.save(images_dir / f"test_{i:03d}.jpg")
            
            # Create test annotations
            annotations = [
                {
                    "id": i,
                    "image_id": f"test_{i:03d}",
                    "image_path": f"test_{i:03d}.jpg",
                    "caption": f"Test caption {i}"
                }
                for i in range(5)
            ]
            
            with open(annotations_dir / "test.json", 'w') as f:
                json.dump(annotations, f)
            
            yield data_dir

    def test_complete_pipeline(self, temp_data_dir):
        """Test complete pipeline from data loading to evaluation."""
        # Set up device and seed
        device = get_device("cpu")
        set_seed(42)
        
        # Load data
        data_module = ImageCaptionDataModule(
            data_dir=temp_data_dir,
            batch_size=2,
            num_workers=0
        )
        data_module.setup("test")
        
        # Load model
        model_config = {
            "model_name": "Salesforce/blip-image-captioning-base",
            "max_length": 50,
            "num_beams": 3,
        }
        
        model = ModelFactory.create_model("blip", model_config)
        model.load_model()
        model.to_device(device)
        
        # Generate predictions
        test_loader = data_module.test_dataloader()
        predictions = []
        references = []
        
        for batch in test_loader:
            images = batch["images"]
            captions = batch["captions"]
            
            for i in range(len(images)):
                pred = model.generate_caption(images[i])
                predictions.append(pred)
                references.append([captions[i]])
        
        # Evaluate
        metrics = CaptioningMetrics(["bleu", "rouge"])
        results = metrics.compute_all_metrics(predictions, references)
        
        assert "bleu" in results
        assert "rouge1" in results
        assert len(predictions) == 5
        assert len(references) == 5


if __name__ == "__main__":
    pytest.main([__file__])
