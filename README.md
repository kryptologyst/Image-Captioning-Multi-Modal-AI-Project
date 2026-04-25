# Image Captioning Multi-Modal AI Project

A production-ready implementation of image captioning using state-of-the-art vision-language models. This project provides a comprehensive framework for training, evaluating, and deploying image captioning models with support for multiple architectures including BLIP and BLIP-2.

## Features

- **Multiple Model Support**: BLIP, BLIP-2, and extensible architecture for other vision-language models
- **Comprehensive Evaluation**: CIDEr, BLEU, METEOR, ROUGE, and BERTScore metrics
- **Interactive Demo**: Streamlit-based web application for real-time captioning
- **Attention Visualization**: Grad-CAM and attention weight visualization
- **Production Ready**: Proper configuration management, logging, and error handling
- **Device Agnostic**: Automatic device detection (CUDA, MPS, CPU)
- **Reproducible**: Deterministic seeding and mixed precision training

## Quick Start

### Installation

1. Clone the repository:
```bash
git clone https://github.com/kryptologyst/Image-Captioning-Multi-Modal-AI-Project.git
cd Image-Captioning-Multi-Modal-AI-Project
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

Or install with pip:
```bash
pip install -e .
```

### Basic Usage

#### Using the Demo Application

Launch the interactive Streamlit demo:
```bash
streamlit run demo/streamlit_app.py
```

#### Using the Python API

```python
from src.models import ModelFactory
from src.utils.device import get_device, set_seed

# Set up device and reproducibility
device = get_device()
set_seed(42)

# Load model
model_config = {
    "model_name": "Salesforce/blip-image-captioning-base",
    "max_length": 100,
    "num_beams": 5,
    "temperature": 1.0,
    "do_sample": False,
}

model = ModelFactory.create_model("blip", model_config)
model.load_model()
model.to_device(device)

# Generate caption
from PIL import Image
image = Image.open("path/to/image.jpg")
caption = model.generate_caption(image)
print(f"Generated caption: {caption}")
```

## Project Structure

```
image-captioning-mm/
├── src/                    # Source code
│   ├── data/              # Data loading and preprocessing
│   ├── models/            # Model implementations
│   ├── evaluation/        # Evaluation metrics
│   ├── viz/              # Visualization utilities
│   └── utils/             # Utility functions
├── configs/               # Configuration files
│   ├── model/            # Model configurations
│   ├── train/            # Training configurations
│   ├── eval/             # Evaluation configurations
│   └── demo/             # Demo configurations
├── scripts/              # Training and evaluation scripts
├── demo/                 # Demo applications
├── data/                 # Data directory
├── tests/                # Unit tests
├── assets/               # Generated assets
└── docs/                 # Documentation
```

## Configuration

The project uses Hydra for configuration management. All configurations are stored in YAML files in the `configs/` directory.

### Model Configuration

```yaml
# configs/model/blip_base.yaml
_target_: src.models.blip_model.BLIPCaptioningModel

model_name: Salesforce/blip-image-captioning-base
max_length: 100
num_beams: 5
temperature: 1.0
do_sample: false
early_stopping: true
repetition_penalty: 1.0
length_penalty: 1.0
```

### Training Configuration

```yaml
# configs/train/default.yaml
_target_: src.training.trainer.CaptioningTrainer

batch_size: 16
learning_rate: 5e-5
num_epochs: 10
warmup_steps: 1000
weight_decay: 0.01
gradient_clip_val: 1.0
```

## Training

### Prepare Data

The project expects data in the following format:

```
data/
├── images/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
└── annotations/
    ├── train.json
    ├── val.json
    └── test.json
```

Annotation format:
```json
[
  {
    "id": 1,
    "image_id": "image1",
    "image_path": "image1.jpg",
    "caption": "A beautiful sunset over the ocean."
  }
]
```

### Run Training

```bash
python scripts/train.py
```

With custom configuration:
```bash
python scripts/train.py model=blip_large train.batch_size=32
```

## Evaluation

### Run Evaluation

```bash
python scripts/evaluate.py
```

### Metrics

The project supports the following evaluation metrics:

- **BLEU**: Measures n-gram precision between generated and reference captions
- **METEOR**: Considers synonyms and word order
- **ROUGE**: Measures overlap of n-grams
- **CIDEr**: Consensus-based evaluation considering consensus
- **BERTScore**: Semantic similarity using BERT embeddings

### Leaderboard

The evaluation script generates a leaderboard comparing different models:

```
Model                bleu        meteor      rouge1     rouge2     rougeL     cider      bert_score_f1
blip_base            0.2345      0.1876      0.4567     0.2345     0.3456     0.5678     0.6789
blip_large           0.2567      0.1987      0.4678     0.2456     0.3567     0.5890     0.6890
```

## Demo Application

The Streamlit demo provides an interactive interface for:

- **Image Upload**: Upload images for captioning
- **Model Selection**: Choose between different models
- **Parameter Tuning**: Adjust generation parameters
- **Visualization**: View attention maps and Grad-CAM
- **Safety Controls**: Enable/disable safety filters

### Launch Demo

```bash
streamlit run demo/streamlit_app.py
```

## API Reference

### Models

#### BLIPCaptioningModel

```python
from src.models.blip_model import BLIPCaptioningModel

model = BLIPCaptioningModel(config)
model.load_model()
caption = model.generate_caption(image)
```

#### BLIP2CaptioningModel

```python
from src.models.blip2_model import BLIP2CaptioningModel

model = BLIP2CaptioningModel(config)
model.load_model()
caption = model.generate_caption(image)
```

### Evaluation

```python
from src.evaluation.metrics import CaptioningMetrics

metrics = CaptioningMetrics(["bleu", "meteor", "cider"])
results = metrics.compute_all_metrics(predictions, references)
```

### Visualization

```python
from src.viz.visualization import CaptioningVisualizer

visualizer = CaptioningVisualizer()
figures = visualizer.visualize_model_output(model, image, caption)
```

## Safety and Ethics

### Content Warnings

This AI model may generate captions that could be:
- Inappropriate or offensive
- Biased or stereotypical
- Inaccurate or misleading
- Potentially harmful

### Responsible Use

- Use for research and educational purposes
- Verify important information independently
- Be aware of potential biases
- Respect privacy and consent
- Follow applicable laws and regulations

### Safety Features

- Content filtering options
- Safety disclaimers
- Bias detection tools
- Privacy protection measures

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

### Development Setup

```bash
# Install development dependencies
pip install -e ".[dev]"

# Run tests
pytest tests/

# Format code
black src/ scripts/ demo/
ruff check src/ scripts/ demo/
```

## License

This project is licensed under the MIT License. See LICENSE file for details.

## Citation

If you use this project in your research, please cite:

```bibtex
@software{image_captioning_mm,
  title={Image Captioning Multi-Modal AI Project},
  author={Kryptologyst},
  year={2026},
  url={https://github.com/kryptologyst/Image-Captioning-Multi-Modal-AI-Project}
}
```

## Acknowledgments

- Salesforce for the BLIP and BLIP-2 models
- Hugging Face for the Transformers library
- The open-source community for various evaluation metrics

## Support

For questions and support:
- Open an issue on GitHub
- Check the documentation
- Review the examples in the demo

## Disclaimer

This software is provided for research and educational purposes only. The authors are not responsible for any misuse or harm caused by this software. Users should ensure compliance with applicable laws and regulations when using this software.
# Image-Captioning-Multi-Modal-AI-Project
