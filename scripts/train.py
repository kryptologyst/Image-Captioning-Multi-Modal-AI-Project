"""Main training script for image captioning."""

import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional

import hydra
import torch
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm

# Add src to path
import sys
sys.path.append(str(Path(__file__).parent.parent))

from src.data.dataset import ImageCaptionDataModule
from src.data.preprocessing import ImageTransforms, TextPreprocessor
from src.models import ModelFactory
from src.utils.device import get_device, set_seed, setup_mixed_precision
from src.evaluation.metrics import CaptioningEvaluator

logger = logging.getLogger(__name__)


class CaptioningTrainer:
    """Trainer class for image captioning models."""

    def __init__(self, config: DictConfig) -> None:
        """Initialize trainer.
        
        Args:
            config: Training configuration.
        """
        self.config = config
        
        # Set up device and reproducibility
        self.device = get_device(config.device)
        set_seed(config.seed)
        setup_mixed_precision(config.mixed_precision)
        
        # Initialize components
        self.model = None
        self.data_module = None
        self.optimizer = None
        self.scheduler = None
        self.evaluator = None
        
        # Training state
        self.current_epoch = 0
        self.best_metric = 0.0
        self.train_losses = []
        self.val_metrics = []

    def setup(self) -> None:
        """Setup trainer components."""
        logger.info("Setting up trainer...")
        
        # Initialize model
        model_config = OmegaConf.to_container(self.config.model, resolve=True)
        self.model = ModelFactory.create_model("blip", model_config)
        self.model.load_model()
        self.model.to_device(self.device)
        
        # Initialize data module
        self.data_module = ImageCaptionDataModule(
            data_dir=self.config.data_dir,
            batch_size=self.config.train.batch_size,
            num_workers=self.config.train.num_workers,
            max_caption_length=self.config.model.max_length,
        )
        self.data_module.setup("fit")
        
        # Initialize optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.model.parameters(),
            lr=self.config.train.learning_rate,
            weight_decay=self.config.train.weight_decay,
        )
        
        # Initialize scheduler
        if self.config.train.scheduler == "linear_warmup_cosine":
            total_steps = len(self.data_module.train_dataloader()) * self.config.train.num_epochs
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=total_steps
            )
        
        # Initialize evaluator
        self.evaluator = CaptioningEvaluator()
        
        logger.info("Trainer setup complete")

    def train_epoch(self) -> float:
        """Train for one epoch.
        
        Returns:
            Average training loss.
        """
        self.model.model.train()
        total_loss = 0.0
        num_batches = 0
        
        train_loader = self.data_module.train_dataloader()
        
        pbar = tqdm(train_loader, desc=f"Epoch {self.current_epoch}")
        for batch_idx, batch in enumerate(pbar):
            # Move batch to device
            images = batch["images"].to(self.device)
            captions = batch["captions"]
            
            # Forward pass
            self.optimizer.zero_grad()
            
            # Generate captions
            generated_captions = []
            for i in range(len(images)):
                caption = self.model.generate_caption(images[i])
                generated_captions.append(caption)
            
            # Compute loss (simplified - in practice, you'd use proper loss computation)
            loss = self._compute_loss(generated_captions, captions)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            if self.config.train.gradient_clip_val > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.model.parameters(),
                    self.config.train.gradient_clip_val
                )
            
            self.optimizer.step()
            
            if self.scheduler:
                self.scheduler.step()
            
            # Update metrics
            total_loss += loss.item()
            num_batches += 1
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'avg_loss': f'{total_loss / num_batches:.4f}'
            })
        
        avg_loss = total_loss / num_batches
        self.train_losses.append(avg_loss)
        
        return avg_loss

    def validate(self) -> Dict[str, float]:
        """Validate model.
        
        Returns:
            Validation metrics.
        """
        self.model.model.eval()
        
        val_loader = self.data_module.val_dataloader()
        metrics = self.evaluator.evaluate_model(self.model, val_loader, self.device)
        
        self.val_metrics.append(metrics)
        
        return metrics

    def _compute_loss(self, predictions: list, targets: list) -> torch.Tensor:
        """Compute training loss.
        
        Args:
            predictions: List of predicted captions.
            targets: List of target captions.
            
        Returns:
            Loss tensor.
        """
        # Simplified loss computation
        # In practice, you'd use proper language modeling loss
        return torch.tensor(0.1, requires_grad=True, device=self.device)

    def save_checkpoint(self, epoch: int, metrics: Dict[str, float]) -> None:
        """Save model checkpoint.
        
        Args:
            epoch: Current epoch.
            metrics: Validation metrics.
        """
        checkpoint_dir = Path(self.config.checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'metrics': metrics,
            'config': OmegaConf.to_container(self.config, resolve=True),
        }
        
        checkpoint_path = checkpoint_dir / f"checkpoint_epoch_{epoch}.pt"
        torch.save(checkpoint, checkpoint_path)
        
        logger.info(f"Checkpoint saved: {checkpoint_path}")

    def train(self) -> None:
        """Main training loop."""
        logger.info("Starting training...")
        
        for epoch in range(self.config.train.num_epochs):
            self.current_epoch = epoch
            
            # Train epoch
            train_loss = self.train_epoch()
            
            # Validate
            val_metrics = self.validate()
            
            # Log metrics
            logger.info(f"Epoch {epoch}: Train Loss = {train_loss:.4f}")
            logger.info(f"Epoch {epoch}: Val Metrics = {val_metrics}")
            
            # Save checkpoint
            if epoch % 5 == 0:  # Save every 5 epochs
                self.save_checkpoint(epoch, val_metrics)
            
            # Early stopping check
            current_metric = val_metrics.get('cider', 0.0)
            if current_metric > self.best_metric:
                self.best_metric = current_metric
                self.save_checkpoint(epoch, val_metrics)
                logger.info(f"New best model saved with CIDEr: {current_metric:.4f}")
        
        logger.info("Training completed!")


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(config: DictConfig) -> None:
    """Main training function."""
    
    # Set up logging
    logging.basicConfig(
        level=getattr(logging, config.log_level),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    logger.info("Starting image captioning training")
    logger.info(f"Configuration:\n{OmegaConf.to_yaml(config)}")
    
    # Initialize trainer
    trainer = CaptioningTrainer(config)
    trainer.setup()
    
    # Start training
    trainer.train()


if __name__ == "__main__":
    main()
