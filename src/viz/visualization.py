"""Visualization utilities for image captioning."""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import seaborn as sns

logger = logging.getLogger(__name__)


class AttentionVisualizer:
    """Visualize attention weights for captioning models."""

    def __init__(self, colormap: str = "hot") -> None:
        """Initialize visualizer.
        
        Args:
            colormap: Matplotlib colormap for attention visualization.
        """
        self.colormap = colormap

    def visualize_attention(
        self,
        image: Union[str, Image.Image, torch.Tensor],
        attention_weights: torch.Tensor,
        caption: str,
        tokens: Optional[List[str]] = None,
        save_path: Optional[Union[str, Path]] = None,
        figsize: Tuple[int, int] = (15, 10),
    ) -> plt.Figure:
        """Visualize attention weights overlaid on image.
        
        Args:
            image: Input image.
            attention_weights: Attention weights tensor.
            caption: Generated caption.
            tokens: Tokenized caption words.
            save_path: Path to save visualization.
            figsize: Figure size.
            
        Returns:
            Matplotlib figure.
        """
        # Load and preprocess image
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        elif isinstance(image, torch.Tensor):
            # Convert tensor to PIL Image
            image = self._tensor_to_pil(image)
        
        # Process attention weights
        attention_weights = self._process_attention_weights(attention_weights)
        
        # Create visualization
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        fig.suptitle(f"Caption: {caption}", fontsize=14, fontweight='bold')
        
        # Original image
        axes[0, 0].imshow(image)
        axes[0, 0].set_title("Original Image")
        axes[0, 0].axis('off')
        
        # Attention heatmap
        self._plot_attention_heatmap(axes[0, 1], attention_weights, image.size)
        
        # Attention overlay
        self._plot_attention_overlay(axes[1, 0], image, attention_weights)
        
        # Token-wise attention
        if tokens:
            self._plot_token_attention(axes[1, 1], tokens, attention_weights)
        else:
            axes[1, 1].text(0.5, 0.5, "No token information", 
                           ha='center', va='center', transform=axes[1, 1].transAxes)
            axes[1, 1].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Attention visualization saved to {save_path}")
        
        return fig

    def _tensor_to_pil(self, tensor: torch.Tensor) -> Image.Image:
        """Convert tensor to PIL Image.
        
        Args:
            tensor: Image tensor.
            
        Returns:
            PIL Image.
        """
        # Denormalize if needed
        if tensor.min() < 0:
            tensor = (tensor + 1) / 2
        
        # Convert to numpy
        if tensor.dim() == 4:
            tensor = tensor.squeeze(0)
        
        tensor = tensor.permute(1, 2, 0).cpu().numpy()
        tensor = np.clip(tensor, 0, 1)
        
        return Image.fromarray((tensor * 255).astype(np.uint8))

    def _process_attention_weights(self, attention_weights: torch.Tensor) -> np.ndarray:
        """Process attention weights for visualization.
        
        Args:
            attention_weights: Raw attention weights.
            
        Returns:
            Processed attention weights as numpy array.
        """
        # Handle different attention weight formats
        if attention_weights.dim() == 4:
            # Multi-head attention: average over heads
            attention_weights = attention_weights.mean(dim=1)
        
        if attention_weights.dim() == 3:
            # Batch dimension: take first sample
            attention_weights = attention_weights[0]
        
        # Average over sequence length if needed
        if attention_weights.dim() == 2:
            attention_weights = attention_weights.mean(dim=0)
        
        # Convert to numpy and normalize
        attention_weights = attention_weights.cpu().numpy()
        attention_weights = (attention_weights - attention_weights.min()) / (attention_weights.max() - attention_weights.min())
        
        return attention_weights

    def _plot_attention_heatmap(
        self, 
        ax: plt.Axes, 
        attention_weights: np.ndarray, 
        image_size: Tuple[int, int]
    ) -> None:
        """Plot attention heatmap.
        
        Args:
            ax: Matplotlib axes.
            attention_weights: Attention weights.
            image_size: Original image size.
        """
        # Resize attention weights to image size
        attention_resized = F.interpolate(
            torch.tensor(attention_weights).unsqueeze(0).unsqueeze(0),
            size=image_size[::-1],  # PIL size is (width, height)
            mode='bilinear',
            align_corners=False
        ).squeeze().numpy()
        
        im = ax.imshow(attention_resized, cmap=self.colormap, alpha=0.8)
        ax.set_title("Attention Heatmap")
        ax.axis('off')
        
        # Add colorbar
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    def _plot_attention_overlay(
        self, 
        ax: plt.Axes, 
        image: Image.Image, 
        attention_weights: np.ndarray
    ) -> None:
        """Plot attention overlay on image.
        
        Args:
            ax: Matplotlib axes.
            image: Original image.
            attention_weights: Attention weights.
        """
        # Resize attention weights to image size
        attention_resized = F.interpolate(
            torch.tensor(attention_weights).unsqueeze(0).unsqueeze(0),
            size=image.size[::-1],  # PIL size is (width, height)
            mode='bilinear',
            align_corners=False
        ).squeeze().numpy()
        
        # Show image
        ax.imshow(image)
        
        # Overlay attention
        ax.imshow(attention_resized, cmap=self.colormap, alpha=0.6)
        ax.set_title("Attention Overlay")
        ax.axis('off')

    def _plot_token_attention(
        self, 
        ax: plt.Axes, 
        tokens: List[str], 
        attention_weights: np.ndarray
    ) -> None:
        """Plot token-wise attention.
        
        Args:
            ax: Matplotlib axes.
            tokens: List of tokens.
            attention_weights: Attention weights.
        """
        if len(tokens) != len(attention_weights):
            # Truncate or pad as needed
            min_len = min(len(tokens), len(attention_weights))
            tokens = tokens[:min_len]
            attention_weights = attention_weights[:min_len]
        
        # Create bar plot
        bars = ax.bar(range(len(tokens)), attention_weights, 
                     color=plt.cm.get_cmap(self.colormap)(attention_weights))
        
        ax.set_xticks(range(len(tokens)))
        ax.set_xticklabels(tokens, rotation=45, ha='right')
        ax.set_title("Token-wise Attention")
        ax.set_ylabel("Attention Weight")
        
        # Add value labels on bars
        for i, (bar, weight) in enumerate(zip(bars, attention_weights)):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                   f'{weight:.3f}', ha='center', va='bottom', fontsize=8)


class GradCAMVisualizer:
    """Grad-CAM visualization for captioning models."""

    def __init__(self, model: Any) -> None:
        """Initialize Grad-CAM visualizer.
        
        Args:
            model: Model to visualize.
        """
        self.model = model
        self.gradients = None
        self.activations = None
        self.hooks = []

    def generate_gradcam(
        self,
        image: Union[str, Image.Image, torch.Tensor],
        target_layer: str = "vision_model.encoder.layers.11",
        class_idx: Optional[int] = None,
        save_path: Optional[Union[str, Path]] = None,
    ) -> Tuple[np.ndarray, plt.Figure]:
        """Generate Grad-CAM visualization.
        
        Args:
            image: Input image.
            target_layer: Target layer for Grad-CAM.
            class_idx: Class index for gradient computation.
            save_path: Path to save visualization.
            
        Returns:
            Tuple of (gradcam_heatmap, matplotlib_figure).
        """
        # Register hooks
        self._register_hooks(target_layer)
        
        try:
            # Forward pass
            if isinstance(image, str):
                image = Image.open(image).convert("RGB")
            
            # Preprocess image
            inputs = self.model.processor(images=image, return_tensors="pt")
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
            
            # Forward pass
            outputs = self.model.model(**inputs, output_attentions=True)
            
            # Backward pass
            if class_idx is None:
                # Use the generated caption for gradient computation
                generated_ids = self.model.model.generate(**inputs, max_length=50)
                class_idx = generated_ids[0, -1].item()
            
            # Compute gradients
            self.model.model.zero_grad()
            outputs.logits[0, class_idx].backward()
            
            # Generate Grad-CAM
            gradcam = self._generate_gradcam_heatmap()
            
            # Create visualization
            fig = self._create_gradcam_visualization(image, gradcam)
            
            if save_path:
                fig.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"Grad-CAM visualization saved to {save_path}")
            
            return gradcam, fig
            
        finally:
            # Remove hooks
            self._remove_hooks()

    def _register_hooks(self, target_layer: str) -> None:
        """Register forward and backward hooks.
        
        Args:
            target_layer: Target layer name.
        """
        def forward_hook(module, input, output):
            self.activations = output
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0]
        
        # Find target layer
        target_module = self.model.model
        for name in target_layer.split('.'):
            target_module = getattr(target_module, name)
        
        # Register hooks
        self.hooks.append(target_module.register_forward_hook(forward_hook))
        self.hooks.append(target_module.register_backward_hook(backward_hook))

    def _remove_hooks(self) -> None:
        """Remove registered hooks."""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []

    def _generate_gradcam_heatmap(self) -> np.ndarray:
        """Generate Grad-CAM heatmap.
        
        Returns:
            Grad-CAM heatmap.
        """
        if self.gradients is None or self.activations is None:
            raise RuntimeError("Gradients or activations not available")
        
        # Global average pooling of gradients
        pooled_gradients = torch.mean(self.gradients, dim=[0, 2, 3])
        
        # Weight the activations
        for i in range(self.activations.size()[1]):
            self.activations[:, i, :, :] *= pooled_gradients[i]
        
        # Average over channels
        heatmap = torch.mean(self.activations, dim=1).squeeze()
        
        # Normalize
        heatmap = F.relu(heatmap)
        heatmap = heatmap / heatmap.max()
        
        return heatmap.cpu().numpy()

    def _create_gradcam_visualization(
        self, 
        image: Image.Image, 
        gradcam: np.ndarray
    ) -> plt.Figure:
        """Create Grad-CAM visualization.
        
        Args:
            image: Original image.
            gradcam: Grad-CAM heatmap.
            
        Returns:
            Matplotlib figure.
        """
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Original image
        axes[0].imshow(image)
        axes[0].set_title("Original Image")
        axes[0].axis('off')
        
        # Grad-CAM heatmap
        im = axes[1].imshow(gradcam, cmap='jet', alpha=0.8)
        axes[1].set_title("Grad-CAM Heatmap")
        axes[1].axis('off')
        plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
        
        # Overlay
        axes[2].imshow(image)
        axes[2].imshow(gradcam, cmap='jet', alpha=0.6)
        axes[2].set_title("Grad-CAM Overlay")
        axes[2].axis('off')
        
        plt.tight_layout()
        return fig


class CaptioningVisualizer:
    """Main visualization class for captioning tasks."""

    def __init__(self) -> None:
        """Initialize visualizer."""
        self.attention_visualizer = AttentionVisualizer()
        self.gradcam_visualizer = None

    def visualize_model_output(
        self,
        model: Any,
        image: Union[str, Image.Image],
        caption: str,
        attention_weights: Optional[torch.Tensor] = None,
        save_dir: Optional[Union[str, Path]] = None,
    ) -> Dict[str, plt.Figure]:
        """Create comprehensive visualization of model output.
        
        Args:
            model: Captioning model.
            image: Input image.
            caption: Generated caption.
            attention_weights: Attention weights (optional).
            save_dir: Directory to save visualizations.
            
        Returns:
            Dictionary of matplotlib figures.
        """
        figures = {}
        
        # Attention visualization
        if attention_weights is not None:
            fig_attention = self.attention_visualizer.visualize_attention(
                image, attention_weights, caption
            )
            figures["attention"] = fig_attention
            
            if save_dir:
                save_path = Path(save_dir) / "attention_visualization.png"
                fig_attention.savefig(save_path, dpi=300, bbox_inches='tight')
        
        # Grad-CAM visualization
        if self.gradcam_visualizer is None:
            self.gradcam_visualizer = GradCAMVisualizer(model)
        
        try:
            gradcam, fig_gradcam = self.gradcam_visualizer.generate_gradcam(image)
            figures["gradcam"] = fig_gradcam
            
            if save_dir:
                save_path = Path(save_dir) / "gradcam_visualization.png"
                fig_gradcam.savefig(save_path, dpi=300, bbox_inches='tight')
        except Exception as e:
            logger.warning(f"Failed to generate Grad-CAM: {e}")
        
        return figures
