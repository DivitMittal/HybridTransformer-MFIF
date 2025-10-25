# CLAUDE.md

## Project Overview

This repository implements a hybrid transformer architecture combining Focal Transformer and CrossViT for Multi-Focus Image Fusion (MFIF). The project processes image pairs with different focal planes (near/far focus) to create a single fused image that combines the best focused regions from both inputs.

## Architecture Components

### Core Model Structure
- **FocalCrossViTHybrid**: Main model class in `scripts/aux/model.py`
- **Patch Embedding**: Converts images to patch tokens using `PatchEmbed` class
- **Cross-Attention Blocks**: `CrossViTBlock` handles cross-modal attention between near/far images
- **Focal Transformer Blocks**: `FocalTransformerBlock` applies spatial focal modulation
- **Decoder**: Upsampling decoder with transposed convolutions to reconstruct full-resolution images

### Key Components
- **FocalModulation**: Adaptive spatial attention with multi-scale focal windows
- **CrossAttention**: Cross-view attention mechanism between input image pairs
- **MFIFLoss**: Multi-component loss combining L1, SSIM, perceptual, gradient, and focus losses
- **Data Loading**: `LytroDataset` class handles the Lytro multi-focus dataset

## Development Commands

### Environment Setup
**NOTE: This project runs on Kaggle compute instances, not local development environment.**

For local development reference:
```bash
# Using Nix (recommended for reproducible builds)
nix develop

# Using UV package manager
uv sync

# Traditional pip installation
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Training and Development
```bash
# Run training script
python scripts/training.py

# Run inference and evaluation
python scripts/inference.py
```

### Testing and Validation
```bash
# Nix flake checks (CI/CD validation)
nix flake check --impure --all-systems --no-build
```

## File Structure and Key Files

### Core Implementation (`scripts/`)

#### Main Scripts
- `training.py`: Main training script with comprehensive pipeline (compiled to notebook via py2nb)
- `inference.py`: Main inference and evaluation script (compiled to notebook via py2nb)

#### Auxiliary Modules (`scripts/aux/`)
- `model.py`: Complete hybrid transformer architecture
- `train.py`: Training utilities and loops
- `data_loader.py`: Dataset handling and augmentation
- `losses.py`: Multi-component loss functions
- `metrics.py`: Evaluation metrics (PSNR, SSIM, QABF, etc.)
- `inference.py`: Inference helper functions and utilities

### Notebooks (`notebooks/`)

#### Training Notebooks (`notebooks/training/`)
- `main.ipynb`: Jupyter notebook for model training (compiled from `scripts/training.py` via py2nb)
- `kernel-metadata.json`: Kaggle kernel metadata for notebook execution

#### Inference Notebooks (`notebooks/inference/`)
- `main.ipynb`: Jupyter notebook for model inference and evaluation (compiled from `scripts/inference.py` via py2nb)
- `kernel-metadata.json`: Kaggle kernel metadata for notebook execution

### Assets (`assets/`)
- `model_architecture.png`: Diagram of the hybrid transformer architecture
- `model_computation_graph.png`: Computational graph visualization
- `logo.png`: Project logo and branding

### Configuration and Environment
- `pyproject.toml`: Python dependencies and project metadata
- `flake.nix`: Nix configuration for reproducible development environment
- `uv.lock`: Dependency lock file for UV package manager

### Dataset
- `datasets/lytro-multi-focal/`: Contains image pairs with different focal planes
- Main series: 20 pairs (lytro-XX-A.jpg for near, lytro-XX-B.jpg for far)
- Triple series: 4 series with three focus levels each

## Model Configuration

### Default Hyperparameters
- Image size: 224x224
- Patch size: 16x16
- Embedding dimension: 768
- CrossViT depth: 4 blocks
- Focal Transformer depth: 6 blocks
- Attention heads: 12
- Focal window: 9x9
- Focal levels: 3

### Loss Function Weights
- L1 loss: α=1.0
- SSIM loss: β=0.5
- Perceptual loss: γ=0.3
- Gradient loss: δ=0.2
- Focus map loss: ε=0.1

## Important Implementation Details

### Memory Management
- Uses automatic mixed precision (AMP) for GPU training
- Gradient clipping with norm 1.0
- Batch size automatically adjusted based on dataset size
- Memory cleanup during training and validation

### Training Features
- Cosine annealing learning rate schedule
- Early stopping with patience of 15 epochs
- Automatic checkpointing every 10 epochs
- Weights & Biases integration for experiment tracking
- Comprehensive validation metrics

### Data Augmentation
- Random horizontal flip (p=0.5)
- Random rotation (±10 degrees)
- Color jitter (brightness, contrast, saturation)
- ImageNet normalization (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

## Development Tips

### Working with the Model
- The model expects normalized tensors as input
- Forward pass: `model(near_tensor, far_tensor)` returns fused image
- Use `denormalize()` function for visualization
- Model outputs are in [0,1] range after sigmoid activation

### Dataset Handling
- Images should be RGB format
- Dataset automatically detects available image pairs
- Supports both main series and triple series datasets
- Handles missing or corrupted images gracefully

### Debugging
- Set `Config.DEBUG_MODE = True` for reduced dataset and epochs
- Use smaller batch sizes if encountering OOM errors
- Check GPU memory usage with `torch.cuda.empty_cache()`

## Notebook Compilation (py2nb)

The main scripts (`scripts/training.py` and `scripts/inference.py`) are Python scripts with special comment syntax that can be compiled into Jupyter notebooks using the py2nb tool:

### Comment Syntax
- **`# |`** - Markdown cells (comments prefixed with `# |` become markdown)
- **`#!`** - Shell cells (comments prefixed with `#!` become shell commands)
- **`#-`** - Cell delimiters (separates code into different notebook cells)
- **Regular code** - Everything else between delimiters becomes code cells

### Usage
This allows the scripts to serve dual purposes:
1. **Direct execution**: Run as standard Python scripts
   - `python scripts/training.py` - Run training pipeline
   - `python scripts/inference.py` - Run inference and evaluation
2. **Notebook conversion**: Convert to `.ipynb` format for interactive development and sharing
   - Compiled notebooks are stored in `notebooks/training/` and `notebooks/inference/` directories

The notebook format is particularly useful for:
- Step-by-step training visualization
- Interactive parameter tuning
- Educational demonstrations
- Kaggle kernel submissions (with kernel-metadata.json for configuration)
