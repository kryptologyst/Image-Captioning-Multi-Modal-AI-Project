"""Dataset classes for image captioning."""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
from PIL import Image
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


class ImageCaptionDataset(Dataset):
    """Dataset class for image captioning tasks."""

    def __init__(
        self,
        data_dir: Union[str, Path],
        annotations_file: Optional[Union[str, Path]] = None,
        image_dir: Optional[Union[str, Path]] = None,
        split: str = "train",
        max_caption_length: int = 100,
        image_size: Tuple[int, int] = (224, 224),
        transform: Optional[Any] = None,
    ) -> None:
        """Initialize the dataset.
        
        Args:
            data_dir: Root directory containing data.
            annotations_file: Path to annotations JSON file.
            image_dir: Directory containing images.
            split: Dataset split ('train', 'val', 'test').
            max_caption_length: Maximum caption length.
            image_size: Target image size (height, width).
            transform: Image transformations to apply.
        """
        self.data_dir = Path(data_dir)
        self.split = split
        self.max_caption_length = max_caption_length
        self.image_size = image_size
        self.transform = transform
        
        # Set up paths
        if annotations_file is None:
            annotations_file = self.data_dir / "annotations" / f"{split}.json"
        else:
            annotations_file = Path(annotations_file)
            
        if image_dir is None:
            image_dir = self.data_dir / "images"
        else:
            image_dir = Path(image_dir)
            
        self.annotations_file = annotations_file
        self.image_dir = image_dir
        
        # Load annotations
        self.annotations = self._load_annotations()
        
        logger.info(f"Loaded {len(self.annotations)} samples for {split} split")

    def _load_annotations(self) -> List[Dict[str, Any]]:
        """Load annotations from JSON file.
        
        Returns:
            List of annotation dictionaries.
        """
        if not self.annotations_file.exists():
            logger.warning(f"Annotations file not found: {self.annotations_file}")
            return self._create_toy_dataset()
            
        try:
            with open(self.annotations_file, 'r', encoding='utf-8') as f:
                annotations = json.load(f)
            
            # Handle different annotation formats
            if isinstance(annotations, dict) and 'annotations' in annotations:
                annotations = annotations['annotations']
            elif isinstance(annotations, list):
                pass
            else:
                raise ValueError("Invalid annotation format")
                
            return annotations
            
        except Exception as e:
            logger.error(f"Failed to load annotations: {e}")
            return self._create_toy_dataset()

    def _create_toy_dataset(self) -> List[Dict[str, Any]]:
        """Create a toy dataset for testing purposes.
        
        Returns:
            List of toy annotation dictionaries.
        """
        logger.info("Creating toy dataset for testing")
        
        toy_annotations = [
            {
                "id": 1,
                "image_id": "toy_001",
                "image_path": "toy_001.jpg",
                "caption": "A beautiful sunset over the ocean with waves crashing on the shore.",
            },
            {
                "id": 2,
                "image_id": "toy_002", 
                "image_path": "toy_002.jpg",
                "caption": "A cute cat sitting on a windowsill looking outside.",
            },
            {
                "id": 3,
                "image_id": "toy_003",
                "image_path": "toy_003.jpg", 
                "caption": "A group of people having a picnic in a green park.",
            },
        ]
        
        # Create toy images if they don't exist
        self._create_toy_images()
        
        return toy_annotations

    def _create_toy_images(self) -> None:
        """Create toy images for testing."""
        self.image_dir.mkdir(parents=True, exist_ok=True)
        
        # Create simple colored images
        colors = [(255, 100, 100), (100, 255, 100), (100, 100, 255)]
        
        for i, color in enumerate(colors, 1):
            image_path = self.image_dir / f"toy_{i:03d}.jpg"
            if not image_path.exists():
                # Create a simple colored image
                image = Image.new('RGB', self.image_size, color)
                image.save(image_path)
                logger.info(f"Created toy image: {image_path}")

    def __len__(self) -> int:
        """Get dataset length."""
        return len(self.annotations)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Get dataset item.
        
        Args:
            idx: Item index.
            
        Returns:
            Dictionary containing image and caption data.
        """
        annotation = self.annotations[idx]
        
        # Load image
        image_path = self.image_dir / annotation["image_path"]
        try:
            image = Image.open(image_path).convert("RGB")
        except Exception as e:
            logger.error(f"Failed to load image {image_path}: {e}")
            # Return a dummy image
            image = Image.new('RGB', self.image_size, (128, 128, 128))
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        # Get caption
        caption = annotation.get("caption", "")
        
        return {
            "image": image,
            "caption": caption,
            "image_id": annotation.get("image_id", str(idx)),
            "annotation_id": annotation.get("id", idx),
        }

    def get_captions(self) -> List[str]:
        """Get all captions in the dataset.
        
        Returns:
            List of caption strings.
        """
        return [ann.get("caption", "") for ann in self.annotations]

    def get_image_ids(self) -> List[str]:
        """Get all image IDs in the dataset.
        
        Returns:
            List of image ID strings.
        """
        return [ann.get("image_id", str(i)) for i, ann in enumerate(self.annotations)]


class ImageCaptionDataModule:
    """Data module for managing image captioning datasets."""

    def __init__(
        self,
        data_dir: Union[str, Path],
        batch_size: int = 32,
        num_workers: int = 4,
        image_size: Tuple[int, int] = (224, 224),
        max_caption_length: int = 100,
    ) -> None:
        """Initialize data module.
        
        Args:
            data_dir: Root directory containing data.
            batch_size: Batch size for data loaders.
            num_workers: Number of worker processes.
            image_size: Target image size (height, width).
            max_caption_length: Maximum caption length.
        """
        self.data_dir = Path(data_dir)
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.image_size = image_size
        self.max_caption_length = max_caption_length
        
        # Initialize datasets
        self.train_dataset: Optional[ImageCaptionDataset] = None
        self.val_dataset: Optional[ImageCaptionDataset] = None
        self.test_dataset: Optional[ImageCaptionDataset] = None

    def setup(self, stage: Optional[str] = None) -> None:
        """Setup datasets for the given stage.
        
        Args:
            stage: Training stage ('fit', 'test', or None for all).
        """
        if stage == "fit" or stage is None:
            self.train_dataset = ImageCaptionDataset(
                data_dir=self.data_dir,
                split="train",
                max_caption_length=self.max_caption_length,
                image_size=self.image_size,
            )
            self.val_dataset = ImageCaptionDataset(
                data_dir=self.data_dir,
                split="val",
                max_caption_length=self.max_caption_length,
                image_size=self.image_size,
            )
            
        if stage == "test" or stage is None:
            self.test_dataset = ImageCaptionDataset(
                data_dir=self.data_dir,
                split="test",
                max_caption_length=self.max_caption_length,
                image_size=self.image_size,
            )

    def train_dataloader(self) -> torch.utils.data.DataLoader:
        """Get training data loader."""
        if self.train_dataset is None:
            raise RuntimeError("Train dataset not setup. Call setup('fit') first.")
            
        return torch.utils.data.DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            collate_fn=self._collate_fn,
        )

    def val_dataloader(self) -> torch.utils.data.DataLoader:
        """Get validation data loader."""
        if self.val_dataset is None:
            raise RuntimeError("Val dataset not setup. Call setup('fit') first.")
            
        return torch.utils.data.DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            collate_fn=self._collate_fn,
        )

    def test_dataloader(self) -> torch.utils.data.DataLoader:
        """Get test data loader."""
        if self.test_dataset is None:
            raise RuntimeError("Test dataset not setup. Call setup('test') first.")
            
        return torch.utils.data.DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            collate_fn=self._collate_fn,
        )

    def _collate_fn(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Collate function for batching.
        
        Args:
            batch: List of dataset items.
            
        Returns:
            Batched data dictionary.
        """
        images = torch.stack([item["image"] for item in batch])
        captions = [item["caption"] for item in batch]
        image_ids = [item["image_id"] for item in batch]
        annotation_ids = [item["annotation_id"] for item in batch]
        
        return {
            "images": images,
            "captions": captions,
            "image_ids": image_ids,
            "annotation_ids": annotation_ids,
        }
