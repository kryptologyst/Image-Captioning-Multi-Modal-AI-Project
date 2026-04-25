"""Data preprocessing and augmentation utilities."""

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torchvision.transforms as transforms
from PIL import Image

logger = logging.getLogger(__name__)


class ImageTransforms:
    """Image transformation utilities for captioning tasks."""

    @staticmethod
    def get_train_transforms(
        image_size: Tuple[int, int] = (224, 224),
        mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
        augmentation: bool = True,
    ) -> transforms.Compose:
        """Get training image transforms.
        
        Args:
            image_size: Target image size (height, width).
            mean: Normalization mean values.
            std: Normalization standard deviation values.
            augmentation: Whether to apply data augmentation.
            
        Returns:
            Composed transforms for training.
        """
        transform_list = []
        
        if augmentation:
            # Random augmentations
            transform_list.extend([
                transforms.RandomResizedCrop(
                    image_size, 
                    scale=(0.8, 1.0),
                    ratio=(0.8, 1.2)
                ),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(
                    brightness=0.2,
                    contrast=0.2,
                    saturation=0.2,
                    hue=0.1
                ),
                transforms.RandomRotation(degrees=10),
            ])
        else:
            # Simple resize and crop
            transform_list.append(transforms.Resize(image_size))
            transform_list.append(transforms.CenterCrop(image_size))
        
        # Convert to tensor and normalize
        transform_list.extend([
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])
        
        return transforms.Compose(transform_list)

    @staticmethod
    def get_val_transforms(
        image_size: Tuple[int, int] = (224, 224),
        mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
    ) -> transforms.Compose:
        """Get validation/test image transforms.
        
        Args:
            image_size: Target image size (height, width).
            mean: Normalization mean values.
            std: Normalization standard deviation values.
            
        Returns:
            Composed transforms for validation/test.
        """
        return transforms.Compose([
            transforms.Resize(image_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])

    @staticmethod
    def get_inference_transforms(
        image_size: Tuple[int, int] = (224, 224),
        mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
    ) -> transforms.Compose:
        """Get inference image transforms.
        
        Args:
            image_size: Target image size (height, width).
            mean: Normalization mean values.
            std: Normalization standard deviation values.
            
        Returns:
            Composed transforms for inference.
        """
        return transforms.Compose([
            transforms.Resize(image_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])


class TextPreprocessor:
    """Text preprocessing utilities for captions."""

    @staticmethod
    def clean_caption(caption: str) -> str:
        """Clean and normalize caption text.
        
        Args:
            caption: Input caption string.
            
        Returns:
            Cleaned caption string.
        """
        if not caption:
            return ""
        
        # Remove extra whitespace
        caption = " ".join(caption.split())
        
        # Remove special characters that might cause issues
        caption = caption.strip()
        
        # Ensure proper sentence ending
        if caption and not caption.endswith(('.', '!', '?')):
            caption += '.'
        
        return caption

    @staticmethod
    def truncate_caption(caption: str, max_length: int = 100) -> str:
        """Truncate caption to maximum length.
        
        Args:
            caption: Input caption string.
            max_length: Maximum caption length.
            
        Returns:
            Truncated caption string.
        """
        if len(caption) <= max_length:
            return caption
        
        # Truncate at word boundary
        words = caption.split()
        truncated_words = []
        current_length = 0
        
        for word in words:
            if current_length + len(word) + 1 <= max_length:
                truncated_words.append(word)
                current_length += len(word) + 1
            else:
                break
        
        truncated_caption = " ".join(truncated_words)
        
        # Ensure proper ending
        if truncated_caption and not truncated_caption.endswith(('.', '!', '?')):
            truncated_caption += '.'
        
        return truncated_caption

    @staticmethod
    def preprocess_caption(caption: str, max_length: int = 100) -> str:
        """Complete caption preprocessing pipeline.
        
        Args:
            caption: Input caption string.
            max_length: Maximum caption length.
            
        Returns:
            Preprocessed caption string.
        """
        caption = TextPreprocessor.clean_caption(caption)
        caption = TextPreprocessor.truncate_caption(caption, max_length)
        return caption


class DataValidator:
    """Data validation utilities."""

    @staticmethod
    def validate_image(image_path: Union[str, Path]) -> bool:
        """Validate image file.
        
        Args:
            image_path: Path to image file.
            
        Returns:
            True if image is valid, False otherwise.
        """
        try:
            with Image.open(image_path) as img:
                img.verify()
            return True
        except Exception as e:
            logger.warning(f"Invalid image {image_path}: {e}")
            return False

    @staticmethod
    def validate_caption(caption: str, min_length: int = 5, max_length: int = 200) -> bool:
        """Validate caption text.
        
        Args:
            caption: Caption text to validate.
            min_length: Minimum caption length.
            max_length: Maximum caption length.
            
        Returns:
            True if caption is valid, False otherwise.
        """
        if not caption or not isinstance(caption, str):
            return False
        
        caption = caption.strip()
        
        if len(caption) < min_length or len(caption) > max_length:
            return False
        
        # Check for reasonable content (not just punctuation)
        words = caption.split()
        if len(words) < 2:
            return False
        
        return True

    @staticmethod
    def validate_annotation(annotation: Dict[str, Any]) -> bool:
        """Validate annotation dictionary.
        
        Args:
            annotation: Annotation dictionary to validate.
            
        Returns:
            True if annotation is valid, False otherwise.
        """
        required_fields = ["image_path", "caption"]
        
        for field in required_fields:
            if field not in annotation:
                logger.warning(f"Missing required field: {field}")
                return False
        
        if not DataValidator.validate_caption(annotation["caption"]):
            return False
        
        return True
