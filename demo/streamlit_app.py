"""Streamlit demo application for image captioning."""

import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import streamlit as st
import torch
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np

# Add src to path for imports
import sys
sys.path.append(str(Path(__file__).parent.parent))

from src.models import ModelFactory
from src.utils.device import get_device, set_seed
from src.viz.visualization import CaptioningVisualizer

logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="Image Captioning Demo",
    page_icon="🖼️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        margin-bottom: 2rem;
        color: #1f77b4;
    }
    .model-info {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'model' not in st.session_state:
    st.session_state.model = None
if 'model_config' not in st.session_state:
    st.session_state.model_config = None
if 'device' not in st.session_state:
    st.session_state.device = None


@st.cache_resource
def load_model(model_type: str, model_config: Dict[str, Any]) -> Any:
    """Load and cache model.
    
    Args:
        model_type: Type of model to load.
        model_config: Model configuration.
        
    Returns:
        Loaded model.
    """
    try:
        model = ModelFactory.create_model(model_type, model_config)
        model.load_model()
        return model
    except Exception as e:
        st.error(f"Failed to load model: {e}")
        return None


def initialize_model(model_type: str, model_config: Dict[str, Any]) -> bool:
    """Initialize model for inference.
    
    Args:
        model_type: Type of model to initialize.
        model_config: Model configuration.
        
    Returns:
        True if successful, False otherwise.
    """
    try:
        # Set device
        device = get_device()
        st.session_state.device = device
        
        # Load model
        model = load_model(model_type, model_config)
        if model is None:
            return False
        
        # Move to device
        model.to_device(device)
        st.session_state.model = model
        st.session_state.model_config = model_config
        
        return True
    except Exception as e:
        st.error(f"Failed to initialize model: {e}")
        return False


def generate_caption_with_visualization(
    image: Image.Image,
    show_attention: bool = True,
    show_gradcam: bool = True,
) -> Tuple[str, Dict[str, plt.Figure]]:
    """Generate caption with visualizations.
    
    Args:
        image: Input image.
        show_attention: Whether to show attention visualization.
        show_gradcam: Whether to show Grad-CAM visualization.
        
    Returns:
        Tuple of (caption, visualizations).
    """
    model = st.session_state.model
    
    if show_attention:
        # Generate with attention
        caption, attention_weights = model.generate_caption_with_attention(image)
    else:
        # Generate without attention
        caption = model.generate_caption(image)
        attention_weights = None
    
    # Create visualizations
    visualizations = {}
    if show_attention and attention_weights is not None:
        visualizer = CaptioningVisualizer()
        try:
            viz_figures = visualizer.visualize_model_output(
                model, image, caption, attention_weights
            )
            visualizations.update(viz_figures)
        except Exception as e:
            st.warning(f"Failed to create visualizations: {e}")
    
    return caption, visualizations


def main():
    """Main Streamlit application."""
    
    # Header
    st.markdown('<h1 class="main-header">🖼️ Image Captioning Demo</h1>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("Model Configuration")
        
        # Model selection
        model_type = st.selectbox(
            "Select Model",
            ["blip", "blip2"],
            help="Choose the captioning model to use"
        )
        
        # Model parameters
        st.subheader("Generation Parameters")
        max_length = st.slider("Max Length", 10, 200, 100, help="Maximum caption length")
        num_beams = st.slider("Number of Beams", 1, 10, 5, help="Number of beams for beam search")
        temperature = st.slider("Temperature", 0.1, 2.0, 1.0, help="Sampling temperature")
        do_sample = st.checkbox("Use Sampling", False, help="Whether to use sampling instead of beam search")
        
        # Visualization options
        st.subheader("Visualization Options")
        show_attention = st.checkbox("Show Attention", True, help="Show attention visualization")
        show_gradcam = st.checkbox("Show Grad-CAM", True, help="Show Grad-CAM visualization")
        
        # Safety options
        st.subheader("Safety & Ethics")
        safety_filters = st.checkbox("Enable Safety Filters", True, help="Enable content safety filters")
        content_warning = st.checkbox("Show Content Warnings", True, help="Show content warnings")
        
        # Initialize model button
        if st.button("Initialize Model", type="primary"):
            model_config = {
                "model_name": f"Salesforce/blip-image-captioning-{'base' if model_type == 'blip' else 'large'}",
                "max_length": max_length,
                "num_beams": num_beams,
                "temperature": temperature,
                "do_sample": do_sample,
            }
            
            with st.spinner("Loading model..."):
                if initialize_model(model_type, model_config):
                    st.success("Model loaded successfully!")
                else:
                    st.error("Failed to load model")
    
    # Main content
    if st.session_state.model is None:
        st.info("👈 Please initialize a model using the sidebar to get started.")
        
        # Show model information
        st.subheader("Available Models")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            **BLIP (Bootstrapping Language-Image Pre-training)**
            - Base model: Salesforce/blip-image-captioning-base
            - Fast inference
            - Good quality captions
            - Suitable for most use cases
            """)
        
        with col2:
            st.markdown("""
            **BLIP-2 (Bootstrapping Language-Image Pre-training 2)**
            - Large model: Salesforce/blip-image-captioning-large
            - Higher quality captions
            - Slower inference
            - Better for detailed descriptions
            """)
        
        return
    
    # Model info
    with st.expander("Model Information"):
        model_info = st.session_state.model.get_model_info()
        st.json(model_info)
    
    # Image upload
    st.subheader("Upload Image")
    
    uploaded_file = st.file_uploader(
        "Choose an image file",
        type=['jpg', 'jpeg', 'png', 'bmp', 'tiff'],
        help="Upload an image to generate a caption"
    )
    
    if uploaded_file is not None:
        try:
            # Load image
            image = Image.open(uploaded_file).convert("RGB")
            
            # Display image
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.image(image, caption="Uploaded Image", use_column_width=True)
            
            with col2:
                # Generate caption
                if st.button("Generate Caption", type="primary"):
                    with st.spinner("Generating caption..."):
                        try:
                            caption, visualizations = generate_caption_with_visualization(
                                image, show_attention, show_gradcam
                            )
                            
                            # Display caption
                            st.markdown(f"""
                            <div class="success-box">
                                <h4>Generated Caption:</h4>
                                <p style="font-size: 1.2rem; font-weight: bold;">{caption}</p>
                            </div>
                            """, unsafe_allow_html=True)
                            
                            # Display visualizations
                            if visualizations:
                                st.subheader("Visualizations")
                                
                                for viz_name, fig in visualizations.items():
                                    st.pyplot(fig)
                            
                        except Exception as e:
                            st.error(f"Failed to generate caption: {e}")
                            logger.error(f"Caption generation error: {e}")
            
            # Safety warnings
            if content_warning:
                st.markdown("""
                <div class="warning-box">
                    <h4>⚠️ Content Warning</h4>
                    <p>This AI model may generate captions that could be inappropriate, biased, or inaccurate. 
                    Please use responsibly and verify important information independently.</p>
                </div>
                """, unsafe_allow_html=True)
        
        except Exception as e:
            st.error(f"Failed to process image: {e}")
            logger.error(f"Image processing error: {e}")
    
    # Example images
    st.subheader("Example Images")
    
    # Create example images if they don't exist
    example_dir = Path("assets/example_images")
    example_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate example images
    example_images = []
    colors = [(255, 100, 100), (100, 255, 100), (100, 100, 255)]
    captions = [
        "A beautiful red sunset over the ocean.",
        "A green forest with tall trees.",
        "A blue sky with white clouds."
    ]
    
    for i, (color, caption) in enumerate(zip(colors, captions)):
        img_path = example_dir / f"example_{i+1}.jpg"
        if not img_path.exists():
            img = Image.new('RGB', (224, 224), color)
            img.save(img_path)
        
        example_images.append((img_path, caption))
    
    # Display example images
    cols = st.columns(3)
    for i, (img_path, caption) in enumerate(example_images):
        with cols[i]:
            img = Image.open(img_path)
            st.image(img, caption=f"Example {i+1}", use_column_width=True)
            
            if st.button(f"Caption Example {i+1}", key=f"example_{i+1}"):
                with st.spinner("Generating caption..."):
                    try:
                        generated_caption, visualizations = generate_caption_with_visualization(
                            img, show_attention, show_gradcam
                        )
                        
                        st.markdown(f"""
                        <div class="success-box">
                            <h4>Generated Caption:</h4>
                            <p style="font-size: 1.1rem; font-weight: bold;">{generated_caption}</p>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        # Display visualizations
                        if visualizations:
                            for viz_name, fig in visualizations.items():
                                st.pyplot(fig)
                        
                    except Exception as e:
                        st.error(f"Failed to generate caption: {e}")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; font-size: 0.9rem;">
        <p>Image Captioning Demo | Built with Streamlit and Transformers</p>
        <p>⚠️ This is a research/educational tool. Use responsibly.</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    # Set up logging
    logging.basicConfig(level=logging.INFO)
    
    # Set seed for reproducibility
    set_seed(42)
    
    # Run the app
    main()
