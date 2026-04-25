"""Setup script for the image captioning project."""

from setuptools import setup, find_packages

# Read README for long description
with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

# Read requirements
with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="image-captioning-mm",
    version="0.1.0",
    author="AI Projects",
    author_email="projects@example.com",
    description="Modern Multi-Modal Image Captioning Implementation",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/kryptologyst/image-captioning-mm",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.10",
    install_requires=requirements,
    extras_require={
        "dev": [
            "black>=23.0.0",
            "ruff>=0.0.280",
            "pytest>=7.4.0",
            "pre-commit>=3.3.0",
        ],
        "tracking": [
            "wandb>=0.15.0",
            "tensorboard>=2.13.0",
        ],
        "ann": [
            "faiss-cpu>=1.7.4",
            "hnswlib>=0.7.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "image-captioning-train=scripts.train:main",
            "image-captioning-eval=scripts.evaluate:main",
            "image-captioning-demo=demo.streamlit_app:main",
        ],
    },
    include_package_data=True,
    package_data={
        "": ["*.yaml", "*.yml", "*.json"],
    },
)
