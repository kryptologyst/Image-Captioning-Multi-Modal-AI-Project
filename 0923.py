#!/usr/bin/env python3
"""
Project 923: Image Captioning Implementation

This is a modernized, production-ready implementation of image captioning using
state-of-the-art vision-language models. This file serves as a simple example
of the basic functionality.

For the full implementation, see the src/ directory and run the demo application:
    streamlit run demo/streamlit_app.py
"""

import logging
import sys
from pathlib import Path
from typing import Optional

# Add src to path for imports
sys.path.append(str(Path(__file__).parent / "src"))

from src.models import ModelFactory
from src.utils.device import get_device, set_seed
from PIL import Image

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main(image_path: Optional[str] = None) -> None:
    """Main function demonstrating basic image captioning.
    
    Args:
        image_path: Path to image file. If None, creates a sample image.
    """
    # Set up device and reproducibility
    device = get_device()
    set_seed(42)
    
    logger.info("Initializing BLIP model...")
    
    # Model configuration
    model_config = {
        "model_name": "Salesforce/blip-image-captioning-base",
        "max_length": 100,
        "num_beams": 5,
        "temperature": 1.0,
        "do_sample": False,
        "early_stopping": True,
        "repetition_penalty": 1.0,
        "length_penalty": 1.0,
    }
    
    # Load model
    model = ModelFactory.create_model("blip", model_config)
    model.load_model()
    model.to_device(device)
    
    logger.info("Model loaded successfully!")
    
    # Load or create image
    if image_path and Path(image_path).exists():
        image = Image.open(image_path).convert("RGB")
        logger.info(f"Loaded image: {image_path}")
    else:
        # Create a sample image if no valid path provided
        image = Image.new('RGB', (224, 224), (255, 100, 100))  # Red image
        logger.info("Created sample image")
    
    # Generate caption
    logger.info("Generating caption...")
    caption = model.generate_caption(image)
    
    print(f"\n{'='*50}")
    print(f"Generated Caption: {caption}")
    print(f"{'='*50}\n")
    
    # Display model information
    model_info = model.get_model_info()
    print("Model Information:")
    print(f"  Model Type: {model_info['model_type']}")
    print(f"  Device: {model_info['device']}")
    print(f"  Parameters: {model_info['num_parameters']:,}")
    print(f"  Model Name: {model_info['model_name']}")
    
    logger.info("Caption generation completed!")


if __name__ == "__main__":
    # Allow command line argument for image path
    image_path = sys.argv[1] if len(sys.argv) > 1 else None
    main(image_path)

