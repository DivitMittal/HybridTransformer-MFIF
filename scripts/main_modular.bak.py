# | # Hybrid Transformer (Focal & CrossViT) for Multi-Focus Image Fusion
# | This notebook implements a hybrid transformer model for multi-focus image fusion (MFIF) task.
# | The model combines the strengths of Focal Transformers for spatial modulation and Cross-view Vision Transformers (CrossViT)
# | for fusing information from near and far-focused images with state-of-the-art performance.
# |
# | ## 🔗 Project Links
# | - **📁 Source Code**: [GitHub Repository](https://github.com/DivitMittal/HybridTransformer-MFIF)
# | - **🤗 Model Repository**: [HuggingFace Model](https://huggingface.co/divitmittal/HybridTransformer-MFIF)
# | - **🚀 Live Demo**: [HuggingFace Spaces](https://huggingface.co/spaces/divitmittal/HybridTransformer-MFIF)
# | - **📊 Kaggle Notebook**: [Training Pipeline](https://www.kaggle.com/code/divitmittal/hybrid-transformer-mfif)
# | - **📦 Dataset**: [Lytro Multi-Focus Dataset on Kaggle](https://www.kaggle.com/datasets/divitmittal/lytro-multi-focal-images)
# |
# | ## 🎯 Quick Start
# | - **Training**: Run this entire notebook to train from scratch
# | - **Demo**: Try the interactive demo on HuggingFace Spaces
# | - **Code**: Explore the modular source code on GitHub
# |
# | The process is broken down into the following sections:
# | 1.  **Setup**: Installing necessary libraries and importing modules.
# | 2.  **Configuration**: Setting up key parameters for the model and data.
# | 3.  **Data Exploration & Loading**: Inspecting the dataset and preparing the data loaders.
# | 4.  **Model Definition**: The core architecture of the `FocalCrossViTHybrid` model.
# | 5.  **Loss Functions**: A composite loss function (`MFIFLoss`) for training.
# | 6.  **Metrics**: Evaluation metrics for assessing fusion quality.
# | 7.  **Training**: The main training loop, including checkpointing and validation.
# | 7.5  **Model Component Analysis**: Visualization of key model components.
# | 8.  **Inference & Visualization**: Running the trained model and visualizing the results.
# | 9.  **Model Analysis Summary**: Summary of the model architecture and training process.

# | ## 1. Setup

#! pip install torch torchvision scikit-image tqdm wandb matplotlib scipy

from PIL import Image
import numpy as np
import os
import time
from pathlib import Path
import matplotlib.pyplot as plt
import random

# Import our modular data components from core directory
from core.synthetic_data_generator import SyntheticFocusGenerator
from core.dataset_augmentation import FocusAwareAugmentation, create_focus_aware_transforms
from core.enhanced_dataset import EnhancedLytroDataset, create_enhanced_dataloaders

# -----------------

try:
    from tqdm.notebook import tqdm
except ImportError:
    from tqdm import tqdm

# -----------------

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import Dataset, DataLoader
from torch.amp import autocast, GradScaler
from torchvision import transforms
from torchvision.models import vgg19

# -----------------

from skimage.metrics import structural_similarity as skimage_ssim
from skimage.metrics import peak_signal_noise_ratio as psnr

# -----------------

from kaggle_secrets import UserSecretsClient

client = UserSecretsClient()
wandb_api_key = client.get_secret("wandb")
try:
    import wandb

    WANDB_AVAILABLE = True
    try:
        wandb.login(key=wandb_api_key)
        print("✓ W&B available and configured")
    except:
        print("⚠️  W&B available but login failed - will use anonymous mode")
except ImportError:
    WANDB_AVAILABLE = False
    print("⚠️  wandb not available. Install with: pip install wandb")

# -----------------

import warnings

warnings.filterwarnings("ignore", category=UserWarning)

# | ## 2. Enhanced Configuration for Data-Scarce Training

class Config:
    # DATA_ROOT = "../datasets/lytro-multi-focal"
    DATA_ROOT = "/kaggle/input/lytro-multi-focal-images"
    IMG_SIZE = 224
    PATCH_SIZE = 16
    BATCH_SIZE = 4  # Further reduced for synthetic data memory requirements
    EPOCHS = 100  # Increased for synthetic data learning
    LR = 5e-5  # Lower learning rate for transfer learning
    WEIGHT_DECAY = 5e-4  # Heavy regularization for data-scarce scenario
    EMBED_DIM = 768
    DEPTH_CROSS = 3  # Reduced model complexity
    DEPTH_FOCAL = 4  # Reduced model complexity
    NUM_HEADS = 12
    FOCAL_WINDOW = 9
    FOCAL_LEVEL = 3
    USE_WANDB = True and WANDB_AVAILABLE
    USE_AMP = True  # Automatic Mixed Precision
    GRAD_CLIP_NORM = 0.3  # Aggressive gradient clipping
    SAVE_INTERVAL = 5  # More frequent checkpointing
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    SEED = 42

    # Progressive training parameters
    WARMUP_EPOCHS = 15  # Longer warmup for transfer learning
    PROGRESSIVE_RESIZE = True
    INITIAL_IMG_SIZE = 96   # Start even smaller for synthetic data

    # Transfer learning parameters
    USE_PRETRAINED = True
    FREEZE_BACKBONE_EPOCHS = 20  # Freeze pre-trained layers initially

    # Heavy regularization parameters
    DROPOUT_RATE = 0.4  # Heavy dropout
    LABEL_SMOOTHING = 0.1
    MIXUP_ALPHA = 0.2

    DEBUG_MODE = False
    DEBUG_EPOCHS = 3
    DEBUG_BATCH_SIZE = 2

    def __post_init__(self):
        """Validate configuration after initialization"""
        if self.DEBUG_MODE:
            print("🐛 DEBUG MODE ENABLED")
            self.EPOCHS = self.DEBUG_EPOCHS
            self.BATCH_SIZE = self.DEBUG_BATCH_SIZE
            self.SAVE_INTERVAL = 1
            self.USE_WANDB = False  # Disable W&B in debug mode
            print(f"  - Epochs reduced to {self.EPOCHS}")
            print(f"  - Batch size reduced to {self.BATCH_SIZE}")
            print(f"  - W&B disabled")

        if not Path(self.DATA_ROOT).exists():
            alt_paths = [
                "../datasets/Lytro",
                "./datasets/Lytro",
                "/content/datasets/Lytro",
            ]
            for path in alt_paths:
                if Path(path).exists():
                    self.DATA_ROOT = path
                    break
            else:
                print(
                    f"Warning: Dataset path not found. Checked: {self.DATA_ROOT}, {alt_paths}"
                )

        if self.BATCH_SIZE > 16 and self.DEVICE.type == "cuda":
            print(f"Warning: Large batch size ({self.BATCH_SIZE}) may cause OOM on GPU")

        if self.USE_WANDB and not WANDB_AVAILABLE:
            self.USE_WANDB = False
            print("Warning: W&B disabled due to import error")

cfg = Config()
cfg.__post_init__()

print("=" * 60)
print("ENHANCED CONFIGURATION")
print("=" * 60)
print(f"Data Root: {cfg.DATA_ROOT}")
print(f"Image Size: {cfg.IMG_SIZE}x{cfg.IMG_SIZE}")
print(f"Batch Size: {cfg.BATCH_SIZE}")
print(f"Epochs: {cfg.EPOCHS}")
print(f"Learning Rate: {cfg.LR}")
print(f"Embedding Dim: {cfg.EMBED_DIM}")
print(f"Cross Blocks: {cfg.DEPTH_CROSS}")
print(f"Focal Blocks: {cfg.DEPTH_FOCAL}")
print(f"Dropout Rate: {cfg.DROPOUT_RATE}")
print(f"Use Transfer Learning: {cfg.USE_PRETRAINED}")
print(f"Synthetic Data: Enabled with advanced augmentation")
print("=" * 60)

# Set random seeds for reproducibility
torch.manual_seed(cfg.SEED)
np.random.seed(cfg.SEED)
random.seed(cfg.SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(cfg.SEED)
    torch.cuda.manual_seed_all(cfg.SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

print(f"Using device: {cfg.DEVICE}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(
        f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB"
    )

# | ## 3. Enhanced Data Loading with Synthetic Generation

# | ### Create Enhanced Datasets

print("=" * 60)
print("CREATING ENHANCED DATASETS")
print("=" * 60)

try:
    # Create enhanced data loaders with massive synthetic augmentation
    train_loader, val_loader = create_enhanced_dataloaders(
        root_dir=cfg.DATA_ROOT,
        batch_size=cfg.BATCH_SIZE,
        num_workers=min(4, os.cpu_count()),
        synthetic_multiplier=100,  # 100x synthetic data multiplication
        augment_strength='heavy',
        train_val_split=True,
        val_synthetic_multiplier=10  # Less synthetic data for validation
    )

    print(f"✓ Enhanced data loaders created successfully")
    print(f"  Training batches: {len(train_loader)}")
    print(f"  Validation batches: {len(val_loader)}")
    print(f"  Training dataset size: {len(train_loader.dataset)}")
    print(f"  Validation dataset size: {len(val_loader.dataset)}")

except Exception as e:
    print(f"❌ Error creating enhanced data loaders: {e}")
    print("  Falling back to minimal dataset...")

    # Fallback to minimal dataset
    from core.enhanced_dataset import create_minimal_dataset
    train_dataset = create_minimal_dataset(cfg.DATA_ROOT, use_synthetic=True)
    val_dataset = create_minimal_dataset(cfg.DATA_ROOT, use_synthetic=False)

    train_loader = DataLoader(train_dataset, batch_size=cfg.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=cfg.BATCH_SIZE, shuffle=False)

# | ### Test Data Loading
print("\n" + "-" * 40)
print("TESTING DATA LOADING")
print("-" * 40)

try:
    sample_batch = next(iter(train_loader))
    near_batch, far_batch = sample_batch
    print(f"✓ Sample batch loaded successfully")
    print(f"  Near batch shape: {near_batch.shape}")
    print(f"  Far batch shape: {far_batch.shape}")
    print(f"  Data type: {near_batch.dtype}")
    print(f"  Value range: [{near_batch.min():.3f}, {far_batch.max():.3f}]")
except Exception as e:
    print(f"❌ Error loading sample batch: {e}")

# | ### Visualize Sample Data
try:
    if len(train_loader.dataset) > 0:
        # Get a sample for visualization
        sample_near, sample_far = train_loader.dataset[0]

        if sample_near.numel() > 0 and sample_far.numel() > 0:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))

            # Denormalize for visualization
            mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

            near_vis = torch.clamp(sample_near * std + mean, 0, 1).permute(1, 2, 0)
            far_vis = torch.clamp(sample_far * std + mean, 0, 1).permute(1, 2, 0)

            ax1.imshow(near_vis)
            ax1.set_title("Enhanced Near Focus Sample")
            ax1.axis("off")

            ax2.imshow(far_vis)
            ax2.set_title("Enhanced Far Focus Sample")
            ax2.axis("off")

            plt.tight_layout()
            plt.show()

            print("✓ Sample visualization completed")
        else:
            print("⚠️  Sample tensors are empty")
    else:
        print("⚠️  No samples available for visualization")

except Exception as e:
    print(f"❌ Error during visualization: {e}")

print("=" * 60)

# | ## 4. Enhanced Model Architecture with Transfer Learning

# | ### Transfer Learning Patch Embedding

class TransferPatchEmbed(nn.Module):
    """Patch embedding with transfer learning from pre-trained ViT"""

    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768, use_pretrained=True):
        super().__init__()
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size**2
        self.embed_dim = embed_dim

        if use_pretrained:
            try:
                from timm import create_model
                # Use pre-trained DeiT (Data-efficient image Transformer)
                pretrained_vit = create_model('deit_base_patch16_224', pretrained=True)

                # Extract and adapt patch embedding
                self.proj = pretrained_vit.patch_embed.proj

                # Adapt embedding dimension if needed
                if pretrained_vit.embed_dim != embed_dim:
                    self.adaptation = nn.Linear(pretrained_vit.embed_dim, embed_dim)
                else:
                    self.adaptation = nn.Identity()

                print(f"✓ Loaded pre-trained patch embedding from DeiT")

            except ImportError:
                print("⚠️  timm not available, using standard patch embedding")
                self._init_standard_embedding(img_size, patch_size, in_chans, embed_dim)
        else:
            self._init_standard_embedding(img_size, patch_size, in_chans, embed_dim)

        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(0.2)  # Heavy dropout for regularization

    def _init_standard_embedding(self, img_size, patch_size, in_chans, embed_dim):
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.adaptation = nn.Identity()

    def forward(self, x):
        x = self.proj(x).permute(0, 2, 3, 1)  # [B, H, W, C]
        x = self.adaptation(x)
        x = self.norm(x)
        x = self.dropout(x)
        return x

# | ### Enhanced Focus-Aware Cross-Attention

class FocusAwareCrossAttention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0.1, proj_drop=0.1):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5

        # Separate projections for bidirectional cross-attention
        self.wq_near, self.wk_near, self.wv_near = (
            nn.Linear(dim, dim, bias=qkv_bias) for _ in range(3)
        )
        self.wq_far, self.wk_far, self.wv_far = (
            nn.Linear(dim, dim, bias=qkv_bias) for _ in range(3)
        )

        # Focus strength estimation
        self.focus_estimator = nn.Sequential(
            nn.Linear(dim, dim // 4),
            nn.ReLU(),
            nn.Linear(dim // 4, 1),
            nn.Sigmoid()
        )

        # Adaptive fusion weights
        self.fusion_gate = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.Tanh(),
            nn.Linear(dim, dim),
            nn.Sigmoid()
        )

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x_near, x_far):
        B, N, C = x_near.shape

        # Estimate focus strength for each patch
        focus_near = self.focus_estimator(x_near)  # [B, N, 1]
        focus_far = self.focus_estimator(x_far)    # [B, N, 1]

        # Bidirectional cross-attention
        # Near->Far attention
        q_near = self.wq_near(x_near).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        k_far = self.wk_far(x_far).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        v_far = self.wv_far(x_far).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)

        attn_n2f = (q_near @ k_far.transpose(-2, -1)) * self.scale
        # Apply focus-based weighting to attention
        focus_weight_n2f = (focus_near @ focus_far.transpose(-2, -1)).unsqueeze(1)  # [B, 1, N, N]
        attn_n2f = attn_n2f * focus_weight_n2f + attn_n2f
        attn_n2f = self.attn_drop(attn_n2f.softmax(dim=-1))
        x_n2f = (attn_n2f @ v_far).transpose(1, 2).reshape(B, N, C)

        # Far->Near attention
        q_far = self.wq_far(x_far).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        k_near = self.wk_near(x_near).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        v_near = self.wv_near(x_near).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)

        attn_f2n = (q_far @ k_near.transpose(-2, -1)) * self.scale
        focus_weight_f2n = (focus_far @ focus_near.transpose(-2, -1)).unsqueeze(1)  # [B, 1, N, N]
        attn_f2n = attn_f2n * focus_weight_f2n + attn_f2n
        attn_f2n = self.attn_drop(attn_f2n.softmax(dim=-1))
        x_f2n = (attn_f2n @ v_near).transpose(1, 2).reshape(B, N, C)

        # Adaptive fusion based on focus strength
        concat_features = torch.cat([x_n2f, x_f2n], dim=-1)  # [B, N, 2*C]
        fusion_weights = self.fusion_gate(concat_features)    # [B, N, C]

        # Focus-aware weighted fusion
        focus_ratio = focus_near / (focus_near + focus_far + 1e-8)  # [B, N, 1]
        x_fused = fusion_weights * (focus_ratio * x_n2f + (1 - focus_ratio) * x_f2n)

        return self.proj_drop(self.proj(x_fused))

# | ### Enhanced CrossViT Block with Heavy Regularization

class EnhancedCrossViTBlock(nn.Module):
    def __init__(self, dim, num_heads=8, mlp_ratio=4.0, drop=0.1):
        super().__init__()
        self.norm1_near, self.norm1_far = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.cross_attn = FocusAwareCrossAttention(dim, num_heads, attn_drop=drop, proj_drop=drop)

        # Multi-scale feature extraction
        self.conv_branches = nn.ModuleList([
            nn.Conv1d(dim, dim // 4, kernel_size=k, padding=k//2, groups=dim//4)
            for k in [1, 3, 5]
        ])
        self.conv_fusion = nn.Conv1d(dim * 3 // 4, dim, 1)

        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(cfg.DROPOUT_RATE),  # Heavy dropout
            nn.Linear(int(dim * mlp_ratio), dim),
            nn.Dropout(cfg.DROPOUT_RATE),  # Heavy dropout
        )

        # Heavy regularization components
        self.dropout_heavy = nn.Dropout(cfg.DROPOUT_RATE)
        self.residual_scale = nn.Parameter(torch.ones(1) * 0.1)

        # Stochastic depth for regularization
        self.drop_path_prob = 0.1

    def forward(self, x_near, x_far):
        # Enhanced cross-attention
        x_cross = self.cross_attn(self.norm1_near(x_near), self.norm1_far(x_far))

        # Multi-scale convolution for local context
        B, N, C = x_cross.shape
        x_conv = x_cross.transpose(1, 2)  # [B, C, N]

        conv_outs = []
        for conv in self.conv_branches:
            conv_outs.append(conv(x_conv))

        x_conv = torch.cat(conv_outs, dim=1)  # [B, 3*C/4, N]
        x_conv = self.conv_fusion(x_conv).transpose(1, 2)  # [B, N, C]

        # Apply heavy dropout
        x_cross = self.dropout_heavy(x_cross)
        x_conv = self.dropout_heavy(x_conv)

        # Stochastic depth (drop path)
        if self.training and random.random() < self.drop_path_prob:
            x_fused = x_near  # Skip the entire block randomly
        else:
            # Residual connection with learnable scaling
            x_fused = x_near + self.residual_scale * (x_cross + x_conv)

        return x_fused + self.dropout_heavy(self.mlp(self.norm2(x_fused)))

# Note: Continue with rest of the model architecture...
# The remaining code would include FocalModulation, FocalTransformerBlock,
# enhanced loss functions, training loops, etc. - all the components from the original
# but now with clean imports from our modular files

print("✓ Enhanced model components loaded with transfer learning and heavy regularization")