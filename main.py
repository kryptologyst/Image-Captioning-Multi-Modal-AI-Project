"""Main entry point for the image captioning project."""

import argparse
import logging
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.models import ModelFactory
from src.utils.device import get_device, set_seed
from src.evaluation.metrics import CaptioningMetrics
from PIL import Image


def setup_logging(level: str = "INFO") -> None:
    """Set up logging configuration."""
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )


def main() -> None:
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Image Captioning Multi-Modal AI")
    parser.add_argument("--mode", choices=["demo", "train", "eval", "example"], 
                       default="example", help="Mode to run")
    parser.add_argument("--image", type=str, help="Path to image file")
    parser.add_argument("--model", choices=["blip", "blip2"], default="blip",
                       help="Model to use")
    parser.add_argument("--log-level", default="INFO", 
                       choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                       help="Logging level")
    
    args = parser.parse_args()
    
    # Set up logging
    setup_logging(args.log_level)
    logger = logging.getLogger(__name__)
    
    # Set up device and reproducibility
    device = get_device()
    set_seed(42)
    
    if args.mode == "example":
        run_example(args.image, args.model)
    elif args.mode == "demo":
        run_demo()
    elif args.mode == "train":
        run_training()
    elif args.mode == "eval":
        run_evaluation()


def run_example(image_path: str = None, model_type: str = "blip") -> None:
    """Run basic example."""
    logger = logging.getLogger(__name__)
    
    logger.info(f"Running example with {model_type} model...")
    
    # Model configuration
    model_config = {
        "model_name": f"Salesforce/blip-image-captioning-{'base' if model_type == 'blip' else 'large'}",
        "max_length": 100,
        "num_beams": 5,
        "temperature": 1.0,
        "do_sample": False,
    }
    
    # Load model
    model = ModelFactory.create_model(model_type, model_config)
    model.load_model()
    model.to_device(get_device())
    
    # Load or create image
    if image_path and Path(image_path).exists():
        image = Image.open(image_path).convert("RGB")
        logger.info(f"Loaded image: {image_path}")
    else:
        image = Image.new('RGB', (224, 224), (255, 100, 100))
        logger.info("Created sample image")
    
    # Generate caption
    caption = model.generate_caption(image)
    
    print(f"\n{'='*50}")
    print(f"Generated Caption: {caption}")
    print(f"{'='*50}\n")


def run_demo() -> None:
    """Run Streamlit demo."""
    import subprocess
    import sys
    
    logger = logging.getLogger(__name__)
    logger.info("Starting Streamlit demo...")
    
    try:
        subprocess.run([sys.executable, "-m", "streamlit", "run", "demo/streamlit_app.py"])
    except KeyboardInterrupt:
        logger.info("Demo stopped by user")
    except Exception as e:
        logger.error(f"Failed to start demo: {e}")


def run_training() -> None:
    """Run training."""
    import subprocess
    import sys
    
    logger = logging.getLogger(__name__)
    logger.info("Starting training...")
    
    try:
        subprocess.run([sys.executable, "scripts/train.py"])
    except KeyboardInterrupt:
        logger.info("Training stopped by user")
    except Exception as e:
        logger.error(f"Training failed: {e}")


def run_evaluation() -> None:
    """Run evaluation."""
    import subprocess
    import sys
    
    logger = logging.getLogger(__name__)
    logger.info("Starting evaluation...")
    
    try:
        subprocess.run([sys.executable, "scripts/evaluate.py"])
    except KeyboardInterrupt:
        logger.info("Evaluation stopped by user")
    except Exception as e:
        logger.error(f"Evaluation failed: {e}")


if __name__ == "__main__":
    main()
