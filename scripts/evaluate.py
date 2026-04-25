"""Evaluation script for image captioning models."""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

# Add src to path
import sys
sys.path.append(str(Path(__file__).parent.parent))

from src.data.dataset import ImageCaptionDataModule
from src.models import ModelFactory
from src.utils.device import get_device, set_seed
from src.evaluation.metrics import CaptioningEvaluator

logger = logging.getLogger(__name__)


class CaptioningEvaluator:
    """Evaluator for image captioning models."""

    def __init__(self, config: DictConfig) -> None:
        """Initialize evaluator.
        
        Args:
            config: Evaluation configuration.
        """
        self.config = config
        
        # Set up device and reproducibility
        self.device = get_device(config.device)
        set_seed(config.seed)
        
        # Initialize components
        self.model = None
        self.data_module = None
        self.metrics_calculator = None

    def setup(self) -> None:
        """Setup evaluator components."""
        logger.info("Setting up evaluator...")
        
        # Initialize model
        model_config = OmegaConf.to_container(self.config.model, resolve=True)
        self.model = ModelFactory.create_model("blip", model_config)
        self.model.load_model()
        self.model.to_device(self.device)
        
        # Initialize data module
        self.data_module = ImageCaptionDataModule(
            data_dir=self.config.data_dir,
            batch_size=self.config.eval.batch_size,
            num_workers=self.config.eval.num_workers,
        )
        self.data_module.setup("test")
        
        # Initialize metrics calculator
        self.metrics_calculator = CaptioningEvaluator(
            metrics=self.config.eval.metrics
        )
        
        logger.info("Evaluator setup complete")

    def evaluate_model(self) -> Dict[str, float]:
        """Evaluate model on test set.
        
        Returns:
            Evaluation metrics.
        """
        logger.info("Starting model evaluation...")
        
        self.model.model.eval()
        
        predictions = []
        references = []
        image_ids = []
        
        test_loader = self.data_module.test_dataloader()
        
        with torch.no_grad():
            pbar = tqdm(test_loader, desc="Evaluating")
            for batch in pbar:
                images = batch["images"].to(self.device)
                captions = batch["captions"]
                batch_image_ids = batch["image_ids"]
                
                # Generate predictions
                batch_predictions = []
                for i in range(len(images)):
                    pred = self.model.generate_caption(images[i])
                    batch_predictions.append(pred)
                
                predictions.extend(batch_predictions)
                references.extend([[cap] for cap in captions])
                image_ids.extend(batch_image_ids)
                
                # Update progress bar
                pbar.set_postfix({'samples': len(predictions)})
        
        # Compute metrics
        metrics = self.metrics_calculator.compute_all_metrics(predictions, references)
        
        # Save predictions if requested
        if self.config.eval.save_predictions:
            self._save_predictions(predictions, references, image_ids)
        
        logger.info("Evaluation completed!")
        return metrics

    def _save_predictions(
        self, 
        predictions: List[str], 
        references: List[List[str]], 
        image_ids: List[str]
    ) -> None:
        """Save predictions to file.
        
        Args:
            predictions: List of predicted captions.
            references: List of reference captions.
            image_ids: List of image IDs.
        """
        import json
        
        output_dir = Path(self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        results = []
        for pred, refs, img_id in zip(predictions, references, image_ids):
            results.append({
                "image_id": img_id,
                "prediction": pred,
                "references": refs,
            })
        
        output_file = output_dir / "predictions.json"
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"Predictions saved to {output_file}")

    def create_leaderboard(self, results: Dict[str, Dict[str, float]]) -> str:
        """Create evaluation leaderboard.
        
        Args:
            results: Dictionary mapping model names to metrics.
            
        Returns:
            Formatted leaderboard string.
        """
        return self.metrics_calculator.create_leaderboard(results)

    def generate_sample_predictions(self, num_samples: int = 10) -> List[Dict[str, Any]]:
        """Generate sample predictions for qualitative analysis.
        
        Args:
            num_samples: Number of samples to generate.
            
        Returns:
            List of sample predictions.
        """
        logger.info(f"Generating {num_samples} sample predictions...")
        
        self.model.model.eval()
        
        samples = []
        test_loader = self.data_module.test_dataloader()
        
        with torch.no_grad():
            for batch in test_loader:
                if len(samples) >= num_samples:
                    break
                
                images = batch["images"].to(self.device)
                captions = batch["captions"]
                image_ids = batch["image_ids"]
                
                for i in range(min(len(images), num_samples - len(samples))):
                    # Generate prediction
                    pred = self.model.generate_caption(images[i])
                    
                    # Generate with attention if available
                    try:
                        pred_with_attn, attention_weights = self.model.generate_caption_with_attention(images[i])
                    except:
                        pred_with_attn = pred
                        attention_weights = None
                    
                    samples.append({
                        "image_id": image_ids[i],
                        "ground_truth": captions[i],
                        "prediction": pred,
                        "prediction_with_attention": pred_with_attn,
                        "attention_weights": attention_weights,
                    })
        
        logger.info(f"Generated {len(samples)} sample predictions")
        return samples


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(config: DictConfig) -> None:
    """Main evaluation function."""
    
    # Set up logging
    logging.basicConfig(
        level=getattr(logging, config.log_level),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    logger.info("Starting image captioning evaluation")
    logger.info(f"Configuration:\n{OmegaConf.to_yaml(config)}")
    
    # Initialize evaluator
    evaluator = CaptioningEvaluator(config)
    evaluator.setup()
    
    # Run evaluation
    metrics = evaluator.evaluate_model()
    
    # Log results
    logger.info("Evaluation Results:")
    for metric, value in metrics.items():
        logger.info(f"{metric}: {value:.4f}")
    
    # Create leaderboard
    results = {"current_model": metrics}
    leaderboard = evaluator.create_leaderboard(results)
    
    logger.info("Leaderboard:")
    logger.info(leaderboard)
    
    # Generate sample predictions
    if config.eval.generate_samples > 0:
        samples = evaluator.generate_sample_predictions(config.eval.generate_samples)
        
        # Save samples
        import json
        output_dir = Path(config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        samples_file = output_dir / "sample_predictions.json"
        with open(samples_file, 'w') as f:
            json.dump(samples, f, indent=2)
        
        logger.info(f"Sample predictions saved to {samples_file}")


if __name__ == "__main__":
    main()
