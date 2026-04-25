"""Makefile for common development tasks."""

.PHONY: help install install-dev test lint format clean demo train eval

help: ## Show this help message
	@echo "Available commands:"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

install: ## Install the package
	pip install -e .

install-dev: ## Install development dependencies
	pip install -e ".[dev]"
	pre-commit install

test: ## Run tests
	pytest tests/ -v --cov=src --cov-report=html --cov-report=term

test-unit: ## Run unit tests only
	pytest tests/test_models.py -v

test-integration: ## Run integration tests only
	pytest tests/test_integration.py -v

lint: ## Run linting
	ruff check src/ scripts/ demo/ tests/
	black --check src/ scripts/ demo/ tests/

format: ## Format code
	black src/ scripts/ demo/ tests/
	ruff check --fix src/ scripts/ demo/ tests/

clean: ## Clean up generated files
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info/
	rm -rf .pytest_cache/
	rm -rf .coverage
	rm -rf htmlcov/
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

demo: ## Run the Streamlit demo
	streamlit run demo/streamlit_app.py

train: ## Run training
	python scripts/train.py

eval: ## Run evaluation
	python scripts/evaluate.py

example: ## Run the basic example
	python 0923.py

setup-data: ## Set up example data
	mkdir -p data/images data/annotations
	python -c "
from PIL import Image
import json
import os

# Create example images
for i in range(3):
    img = Image.new('RGB', (224, 224), (255, 100, 100))
    img.save(f'data/images/example_{i:03d}.jpg')

# Create example annotations
annotations = [
    {
        'id': i,
        'image_id': f'example_{i:03d}',
        'image_path': f'example_{i:03d}.jpg',
        'caption': f'Example image {i} with a red background.'
    }
    for i in range(3)
]

with open('data/annotations/train.json', 'w') as f:
    json.dump(annotations, f, indent=2)

print('Example data created successfully!')
"

ci: ## Run CI checks locally
	make lint
	make test
	make format
	make clean

all: ## Run all checks and tests
	make ci
	make demo
