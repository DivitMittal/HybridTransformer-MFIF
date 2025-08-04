# Agent Guidelines for Focal Transformer & CrossViT Hybrid MFIF

## Build & Test Commands
- **Setup**: `uv sync` (preferred) or `pip install -r requirements.txt`
- **Train Basic**: `cd scripts && python train.py --data_root ../datasets/Lytro --epochs 100 --batch_size 4`
- **Train Advanced**: `cd scripts && python train.py --data_root ../datasets/Lytro --epochs 200 --batch_size 8 --wandb`
- **Resume Training**: `cd scripts && python train.py --data_root ../datasets/Lytro --resume ../checkpoints/best_model.pth --epochs 200`
- **Single Inference**: `cd scripts && python inference.py --model ../checkpoints/best_model.pth --near ../datasets/Lytro/lytro-01-A.jpg --far ../datasets/Lytro/lytro-01-B.jpg`
- **Dataset Inference**: `cd scripts && python inference.py --model ../checkpoints/best_model.pth --dataset ../datasets/Lytro --output ../results`
- **Jupyter**: `jupyter notebook` or `jupyter lab`

## Code Style
- **Language**: Python 3.12+, PyTorch-based transformer architecture
- **Imports**: Standard library first, third-party (torch, timm, einops), then local imports
- **Naming**: snake_case for functions/variables, PascalCase for classes
- **Types**: Use type hints (`torch.Tensor`, `Tuple`, `Optional`, etc.)
- **Docstrings**: Use for public functions, follow NumPy style
- **Error handling**: Use try/except for file I/O and model operations

## Project Structure
- **scripts/main.py**: A special script formatted for conversion into a Kaggle Notebook/Jupyter Notebook using tools like `py2nb`. It contains the entire end-to-end workflow from data loading to inference. Adhere to the special comment syntax (`#|`, `#-`, `#!`) when modifying this file to ensure proper notebook cell generation.
- **scripts/**: Core implementation (model.py, train.py, losses.py, metrics.py, inference.py, data_loader.py)
- **notebooks/**: Jupyter notebooks for experimentation
- **checkpoints/**: Model checkpoints (auto-created during training)
- **results/**: Inference outputs (auto-created during inference)
- **datasets/Lytro/**: Lytro multi-focus dataset

## Key Architecture Components
- **FocalCrossViTHybrid**: Main hybrid model combining Focal Transformer + CrossViT
- **FocalModulation**: Adaptive spatial attention with multi-scale focal windows
- **CrossAttention**: Cross-attention mechanism between near/far focus images
- **MFIFLoss**: Multi-component loss (L1 + SSIM + Perceptual + Gradient + Focus)
- **LytroDataset**: Custom dataset loader with augmentation support

## Key Conventions
- Models saved to `checkpoints/` directory with automatic best model tracking
- Use `torch.device('cuda' if torch.cuda.is_available() else 'cpu')`
- Follow existing transformer patterns in model.py
- Use tqdm for progress bars in training loops
- Implement proper gradient clipping (`max_norm=1.0`)
- Use cosine annealing scheduler for learning rate
- Support both single pair and full dataset inference
- Include comprehensive evaluation metrics (PSNR, SSIM, VIF, QABF, etc.)

## Model Configuration
- **Default image size**: 224x224
- **Patch size**: 16x16
- **Embedding dimension**: 768
- **CrossViT depth**: 4 blocks
- **Focal Transformer depth**: 6 blocks
- **Attention heads**: 12
- **Focal window**: 9 (base size)
- **Focal levels**: 3

## Training Features
- **Data augmentation**: Random flips, rotations, color jittering
- **Mixed precision**: Automatic with PyTorch
- **Gradient clipping**: max_norm=1.0
- **Learning rate scheduling**: CosineAnnealingLR
- **Checkpointing**: Automatic best model + periodic saves
- **Wandb integration**: Optional logging with --wandb flag
- **Validation**: Separate validation set using Triple Series

## Evaluation Metrics
- **Standard**: PSNR, SSIM, VIF, MI
- **Fusion-specific**: QABF, SF, EI
- **Custom**: Focus transfer, detail preservation
- **Statistical**: Mean ± standard deviation reporting