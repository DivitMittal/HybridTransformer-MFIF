# | # Hybrid Transformer (Focal & CrossViT) for Multi-Focus Image Fusion
# | This notebook implements a hybrid transformer model for multi-focus image fusion (MFIF) task.
# | The model combines the strengths of Focal Transformers for spatial modulation and Cross-view Vision Transformers (CrossViT)
# | for fusing information from near and far-focused images with state-of-the-art performance.
# |
# | ## 🔗 Project Links
# | - **📁 Source Code**: [GitHub Repository](https://github.com/DivitMittal/HybridTransformer-MFIF)
# | - **🚀 Live Demo**: [HuggingFace Spaces](https://huggingface.co/spaces/divitmittal/HybridTransformer-MFIF)
# | - **📊 Dataset**: [Lytro Multi-Focus Dataset on Kaggle](https://www.kaggle.com/datasets/divitmittal/lytro-multi-focal-images)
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


#! pip install torch torchvision scikit-image tqdm wandb matplotlib

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import Dataset, DataLoader
from torch.amp import autocast, GradScaler
from torchvision import transforms
from torchvision.models import vgg19
from PIL import Image
import numpy as np
import os
import time
from pathlib import Path

try:
    from tqdm.notebook import tqdm
except ImportError:
    from tqdm import tqdm
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as skimage_ssim
from skimage.metrics import peak_signal_noise_ratio as psnr

try:
    import wandb

    WANDB_AVAILABLE = True
    try:
        wandb.login(anonymous="allow")
        print("✓ W&B available and configured")
    except:
        print("⚠️  W&B available but login failed - will use anonymous mode")
except ImportError:
    WANDB_AVAILABLE = False
    print("⚠️  wandb not available. Install with: pip install wandb")
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

# | ## 2. Configuration


class Config:
    # DATA_ROOT = "../datasets/lytro-multi-focal"
    DATA_ROOT = "/kaggle/input/lytro-multi-focal-images"
    IMG_SIZE = 224
    PATCH_SIZE = 16
    BATCH_SIZE = 8
    EPOCHS = 50
    LR = 1e-4
    WEIGHT_DECAY = 1e-4
    EMBED_DIM = 768
    DEPTH_CROSS = 4
    DEPTH_FOCAL = 6
    NUM_HEADS = 12
    FOCAL_WINDOW = 9
    FOCAL_LEVEL = 3
    USE_WANDB = True and WANDB_AVAILABLE
    USE_AMP = True  # Automatic Mixed Precision
    GRAD_CLIP_NORM = 1.0
    SAVE_INTERVAL = 10
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    SEED = 42

    DEBUG_MODE = True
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
print("CONFIGURATION")
print("=" * 60)
print(f"Data Root: {cfg.DATA_ROOT}")
print(f"Image Size: {cfg.IMG_SIZE}x{cfg.IMG_SIZE}")
print(f"Batch Size: {cfg.BATCH_SIZE}")
print(f"Epochs: {cfg.EPOCHS}")
print(f"Learning Rate: {cfg.LR}")
print(f"Embedding Dim: {cfg.EMBED_DIM}")
print(f"Cross Blocks: {cfg.DEPTH_CROSS}")
print(f"Focal Blocks: {cfg.DEPTH_FOCAL}")
print(f"Use W&B: {cfg.USE_WANDB}")
print(f"Use AMP: {cfg.USE_AMP}")
print("=" * 60)

# Set random seeds for reproducibility
torch.manual_seed(cfg.SEED)
np.random.seed(cfg.SEED)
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

# | ## 3. Data Exploration & Loading

# | ### Verify Dataset Contents

#! ls -R {cfg.DATA_ROOT}

try:
    if Path(cfg.DATA_ROOT).exists():
        print(f"Dataset found at: {cfg.DATA_ROOT}")
        dataset_files = list(Path(cfg.DATA_ROOT).rglob("*.jpg"))
        print(f"Found {len(dataset_files)} image files")
    else:
        print(f"Warning: Dataset path {cfg.DATA_ROOT} does not exist")
except Exception as e:
    print(f"Error checking dataset: {e}")

# | ### Data Transformation/Normalization


def get_transforms(img_size=224, is_training=True):
    if is_training:
        return transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
                transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )
    else:
        return transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )


# | ### Dataset Class


class LytroDataset(Dataset):
    def __init__(self, root_dir, transform=None, use_triple_series=False):
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.image_pairs = []

        if use_triple_series:
            data_dir = self.root_dir / "Triple Series"
            num_images = 4
        else:
            data_dir = self.root_dir
            num_images = 20

        for i in range(1, num_images + 1):
            near_path = data_dir / f"lytro-{i:02d}-A.jpg"
            far_path = data_dir / f"lytro-{i:02d}-B.jpg"
            if near_path.exists() and far_path.exists():
                self.image_pairs.append((str(near_path), str(far_path)))

        if not self.image_pairs:
            print(f"Warning: No image pairs found in {data_dir}")
            self.image_pairs = [("dummy", "dummy")] * max(
                1, num_images // 4
            )  # Create dummy pairs to prevent crashes

    def __len__(self):
        return len(self.image_pairs)

    def __getitem__(self, idx):
        try:
            near_path, far_path = self.image_pairs[idx]

            # Handle dummy pairs
            if near_path == "dummy":
                dummy_tensor = torch.zeros(3, cfg.IMG_SIZE, cfg.IMG_SIZE)
                return dummy_tensor, dummy_tensor

            near = Image.open(near_path).convert("RGB")
            far = Image.open(far_path).convert("RGB")

            # Ensure images are loaded properly
            if (
                near.size[0] == 0
                or near.size[1] == 0
                or far.size[0] == 0
                or far.size[1] == 0
            ):
                raise ValueError("Invalid image dimensions")

            if self.transform:
                near = self.transform(near)
                far = self.transform(far)

            return near, far
        except Exception as e:
            print(f"Error loading image pair {idx}: {e}")
            # Return a dummy tensor pair if loading fails
            dummy_tensor = torch.zeros(3, cfg.IMG_SIZE, cfg.IMG_SIZE)
            return dummy_tensor, dummy_tensor


# | ### Visualize a Sample

try:
    vis_transform = transforms.Compose(
        [transforms.Resize((cfg.IMG_SIZE, cfg.IMG_SIZE)), transforms.ToTensor()]
    )
    vis_dataset = LytroDataset(cfg.DATA_ROOT, transform=vis_transform)

    if len(vis_dataset) > 0:
        near_sample, far_sample = vis_dataset[0]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
        ax1.imshow(near_sample.permute(1, 2, 0))
        ax1.set_title("Near Focus Sample")
        ax1.axis("off")

        ax2.imshow(far_sample.permute(1, 2, 0))
        ax2.set_title("Far Focus Sample")
        ax2.axis("off")
        plt.tight_layout()
        plt.show()
    else:
        print("No samples available for visualization")
except Exception as e:
    print(f"Error during visualization: {e}")

# | ### Check Tensor Information

if "near_sample" in locals():
    print(f"Sample tensor shape: {near_sample.shape}")
    print(f"Data type: {near_sample.dtype}")
    print(f"Min value: {near_sample.min():.4f}, Max value: {near_sample.max():.4f}")
else:
    print("No sample tensor available for inspection")

# | ### DataLoaders


def create_data_loaders():
    """Create train and validation data loaders with error handling"""
    try:
        train_dataset = LytroDataset(
            cfg.DATA_ROOT, transform=get_transforms(cfg.IMG_SIZE, is_training=True)
        )
        val_dataset = LytroDataset(
            cfg.DATA_ROOT,
            transform=get_transforms(cfg.IMG_SIZE, is_training=False),
            use_triple_series=True,
        )

        # Adjust batch size if dataset is too small
        train_batch_size = min(cfg.BATCH_SIZE, len(train_dataset))
        val_batch_size = min(cfg.BATCH_SIZE, len(val_dataset))

        train_loader = DataLoader(
            train_dataset,
            batch_size=train_batch_size,
            shuffle=True,
            num_workers=min(4, os.cpu_count()),
            pin_memory=True if cfg.DEVICE.type == "cuda" else False,
            persistent_workers=True if min(4, os.cpu_count()) > 0 else False,
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=val_batch_size,
            shuffle=False,
            num_workers=min(2, os.cpu_count()),
            pin_memory=True if cfg.DEVICE.type == "cuda" else False,
            persistent_workers=True if min(2, os.cpu_count()) > 0 else False,
        )

        return train_loader, val_loader

    except Exception as e:
        print(f"Error creating data loaders: {e}")
        # Create minimal dummy loaders
        dummy_dataset = LytroDataset(
            ".", transform=get_transforms(cfg.IMG_SIZE, is_training=False)
        )
        dummy_loader = DataLoader(dummy_dataset, batch_size=1, shuffle=False)
        return dummy_loader, dummy_loader


train_loader, val_loader = create_data_loaders()

print("=" * 60)
print("DATASET INFORMATION")
print("=" * 60)
print(f"Training batches: {len(train_loader)}")
print(f"Validation batches: {len(val_loader)}")
print(f"Training samples: {len(train_loader.dataset)}")
print(f"Validation samples: {len(val_loader.dataset)}")
print(f"Training batch size: {train_loader.batch_size}")
print(f"Validation batch size: {val_loader.batch_size}")

# Test data loading
print("\nTesting data loading...")
try:
    sample_batch = next(iter(train_loader))
    near_batch, far_batch = sample_batch
    print(f"✓ Sample batch loaded successfully")
    print(f"  Near batch shape: {near_batch.shape}")
    print(f"  Far batch shape: {far_batch.shape}")
    print(f"  Data type: {near_batch.dtype}")
    print(f"  Value range: [{near_batch.min():.3f}, {near_batch.max():.3f}]")
except Exception as e:
    print(f"❌ Error loading sample batch: {e}")
print("=" * 60)

# | ## 4. Model Definition

# | ### Focal Modulation Block


class FocalModulation(nn.Module):
    def __init__(
        self,
        dim,
        focal_window=9,
        focal_level=2,
        use_postln=False,
        normalize_modulator=False,
    ):
        super().__init__()
        self.dim, self.focal_window, self.focal_level = dim, focal_window, focal_level
        self.use_postln, self.normalize_modulator = use_postln, normalize_modulator
        self.f = nn.Linear(dim, 2 * dim + (self.focal_level + 1), bias=True)
        self.h = nn.Conv2d(dim, dim, kernel_size=1, stride=1, groups=1, bias=True)
        self.act = nn.GELU()
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(0.1)
        self.focal_layers = nn.ModuleList()
        for k in range(self.focal_level):
            kernel_size = self.focal_window + 2 * k * 2
            self.focal_layers.append(
                nn.Sequential(
                    nn.Conv2d(
                        dim,
                        dim,
                        kernel_size=kernel_size,
                        stride=1,
                        groups=dim,
                        padding=kernel_size // 2,
                        bias=False,
                    ),
                    nn.GELU(),
                )
            )
        if self.use_postln:
            self.ln = nn.LayerNorm(dim)

    def forward(self, x):
        C = x.shape[-1]
        q, ctx, gates = torch.split(self.f(x), (C, C, self.focal_level + 1), -1)
        ctx = ctx.permute(0, 3, 1, 2).contiguous()
        ctx_all = 0
        for l in range(self.focal_level):
            ctx = self.focal_layers[l](ctx)
            ctx_all += ctx * gates[:, :, :, l : l + 1].permute(0, 3, 1, 2).contiguous()
        ctx_global = self.act(ctx.mean(2, keepdim=True).mean(3, keepdim=True))
        ctx_all += (
            ctx_global
            * gates[:, :, :, self.focal_level :].permute(0, 3, 1, 2).contiguous()
        )
        if self.normalize_modulator:
            ctx_all /= self.focal_level + 1
        x_out = q * self.h(ctx_all).permute(0, 2, 3, 1).contiguous()
        x_out = self.proj_drop(self.proj(x_out))
        return self.ln(x_out) if self.use_postln else x_out


# | ### Cross-Attention Block


class CrossAttention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0.1, proj_drop=0.1):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5
        self.wq, self.wk, self.wv = (
            nn.Linear(dim, dim, bias=qkv_bias) for _ in range(3)
        )
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x_near, x_far):
        B, N, C = x_near.shape
        q_near = (
            self.wq(x_near)
            .reshape(B, N, self.num_heads, C // self.num_heads)
            .permute(0, 2, 1, 3)
        )
        k_far = (
            self.wk(x_far)
            .reshape(B, N, self.num_heads, C // self.num_heads)
            .permute(0, 2, 1, 3)
        )
        v_far = (
            self.wv(x_far)
            .reshape(B, N, self.num_heads, C // self.num_heads)
            .permute(0, 2, 1, 3)
        )
        attn = (q_near @ k_far.transpose(-2, -1)) * self.scale
        attn = self.attn_drop(attn.softmax(dim=-1))
        x = (attn @ v_far).transpose(1, 2).reshape(B, N, C)
        return self.proj_drop(self.proj(x))


# | ### Main Transformer Blocks


class CrossViTBlock(nn.Module):
    def __init__(self, dim, num_heads=8, mlp_ratio=4.0, drop=0.1):
        super().__init__()
        self.norm1_near, self.norm1_far = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.cross_attn = CrossAttention(dim, num_heads, attn_drop=drop, proj_drop=drop)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(int(dim * mlp_ratio), dim),
            nn.Dropout(drop),
        )

    def forward(self, x_near, x_far):
        x_fused = x_near + self.cross_attn(
            self.norm1_near(x_near), self.norm1_far(x_far)
        )
        return x_fused + self.mlp(self.norm2(x_fused))


class FocalTransformerBlock(nn.Module):
    def __init__(self, dim, focal_window=9, focal_level=2, mlp_ratio=4.0, drop=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.focal_mod = FocalModulation(dim, focal_window, focal_level)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(int(dim * mlp_ratio), dim),
            nn.Dropout(drop),
        )

    def forward(self, x):
        B, H, W, C = x.shape
        # Apply norm to the spatial tensor
        x_norm = self.norm1(x)
        # Pass the spatial tensor to focal modulation
        x_mod = self.focal_mod(x_norm)
        x = x + x_mod

        # Apply MLP
        x_mlp = self.mlp(self.norm2(x))
        x = x + x_mlp
        return x


# | ### Patch Embedding


class PatchEmbed(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size**2
        self.proj = nn.Conv2d(
            in_chans, embed_dim, kernel_size=patch_size, stride=patch_size
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        return self.norm(self.proj(x).permute(0, 2, 3, 1))


# | ### Final Hybrid Model


class FocalCrossViTHybrid(nn.Module):
    def __init__(
        self,
        img_size,
        patch_size,
        embed_dim,
        depth_cross,
        depth_focal,
        num_heads,
        focal_window,
        focal_level,
    ):
        super().__init__()
        self.patch_embed = PatchEmbed(img_size, patch_size, 3, embed_dim)
        self.grid_size = img_size // patch_size
        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.grid_size, self.grid_size, embed_dim)
        )
        self.cross_blocks = nn.ModuleList(
            [CrossViTBlock(embed_dim, num_heads) for _ in range(depth_cross)]
        )
        self.focal_blocks = nn.ModuleList(
            [
                FocalTransformerBlock(embed_dim, focal_window, focal_level)
                for _ in range(depth_focal)
            ]
        )
        self.fusion_norm = nn.LayerNorm(embed_dim)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(embed_dim, 512, 4, 2, 1),
            nn.BatchNorm2d(512),
            nn.ReLU(True),
            nn.ConvTranspose2d(512, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.Conv2d(64, 3, 3, 1, 1),
            nn.Sigmoid(),
        )
        self._init_weights()

    def _init_weights(self):
        torch.nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.apply(
            lambda m: (
                nn.init.constant_(m.bias, 0)
                if isinstance(m, nn.Linear) and m.bias is not None
                else None
            )
        )
        self.apply(
            lambda m: (
                torch.nn.init.trunc_normal_(m.weight, std=0.02)
                if isinstance(m, nn.Linear)
                else None
            )
        )
        self.apply(
            lambda m: (
                nn.init.constant_(m.weight, 1.0)
                if isinstance(m, nn.LayerNorm)
                else None
            )
        )

    def forward(self, near, far):
        x_near = self.patch_embed(near) + self.pos_embed
        x_far = self.patch_embed(far) + self.pos_embed
        x_near_flat, x_far_flat = x_near.flatten(1, 2), x_far.flatten(1, 2)
        for block in self.cross_blocks:
            x_fused = block(x_near_flat, x_far_flat)
            x_near_flat = 0.5 * x_near_flat + 0.5 * x_fused
            x_far_flat = 0.5 * x_far_flat + 0.5 * block(x_far_flat, x_near_flat)
        x_fused = (x_near_flat + x_far_flat) / 2
        x_fused = x_fused.view_as(x_near)
        for block in self.focal_blocks:
            x_fused = block(x_fused)
        return self.decoder(self.fusion_norm(x_fused).permute(0, 3, 1, 2))


# | ### Instantiate and Verify Model


model = FocalCrossViTHybrid(
    img_size=cfg.IMG_SIZE,
    patch_size=cfg.PATCH_SIZE,
    embed_dim=cfg.EMBED_DIM,
    depth_cross=cfg.DEPTH_CROSS,
    depth_focal=cfg.DEPTH_FOCAL,
    num_heads=cfg.NUM_HEADS,
    focal_window=cfg.FOCAL_WINDOW,
    focal_level=cfg.FOCAL_LEVEL,
).to(cfg.DEVICE)

print(model)

# | ### Verify Model Output Shape by passing a dummy tensor through the model to ensure the output dimensions are correct.


dummy_near = torch.randn(cfg.BATCH_SIZE, 3, cfg.IMG_SIZE, cfg.IMG_SIZE).to(cfg.DEVICE)
dummy_far = torch.randn(cfg.BATCH_SIZE, 3, cfg.IMG_SIZE, cfg.IMG_SIZE).to(cfg.DEVICE)
with torch.no_grad():
    output = model(dummy_near, dummy_far)

print(f"\nInput shape: {dummy_near.shape}")
print(f"Output shape: {output.shape}")
assert output.shape == dummy_near.shape, "Output shape mismatch!"
print("Model output shape is correct.")

# | ## Model Architecture Visualization

#! pip install torchviz

# | Create a custom visualization of the model architecture


def visualize_model_architecture(model, dummy_near, dummy_far):
    """Create a comprehensive visualization of the model architecture"""
    print("Creating model architecture visualization...")

    # Method 1: Custom architecture diagram
    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches
        from matplotlib.patches import FancyBboxPatch, ConnectionPatch

        fig, ax = plt.subplots(1, 1, figsize=(16, 20))
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 25)
        ax.axis("off")

        # Define colors for different components
        colors = {
            "input": "#E8F4FD",
            "embedding": "#B8E6B8",
            "cross_attention": "#FFD700",
            "focal_transformer": "#FF6B6B",
            "decoder": "#DDA0DD",
            "output": "#98FB98",
        }

        # Helper function to draw boxes
        def draw_box(x, y, width, height, text, color, text_size=10):
            box = FancyBboxPatch(
                (x, y),
                width,
                height,
                boxstyle="round,pad=0.1",
                facecolor=color,
                edgecolor="black",
                linewidth=1.5,
            )
            ax.add_patch(box)
            ax.text(
                x + width / 2,
                y + height / 2,
                text,
                ha="center",
                va="center",
                fontsize=text_size,
                weight="bold",
            )

        # Helper function to draw arrows
        def draw_arrow(start_x, start_y, end_x, end_y):
            ax.annotate(
                "",
                xy=(end_x, end_y),
                xytext=(start_x, start_y),
                arrowprops=dict(arrowstyle="->", lw=2, color="black"),
            )

        # Draw the architecture
        y_pos = 23

        # Input Images
        draw_box(
            1,
            y_pos,
            2,
            1,
            f"Near Focus\n{cfg.IMG_SIZE}×{cfg.IMG_SIZE}×3",
            colors["input"],
        )
        draw_box(
            7,
            y_pos,
            2,
            1,
            f"Far Focus\n{cfg.IMG_SIZE}×{cfg.IMG_SIZE}×3",
            colors["input"],
        )

        y_pos -= 2

        # Patch Embedding (shared)
        draw_box(
            3.5,
            y_pos,
            3,
            1,
            f"Patch Embedding\n{cfg.PATCH_SIZE}×{cfg.PATCH_SIZE} patches\n→ {cfg.EMBED_DIM}D",
            colors["embedding"],
        )
        draw_arrow(2, y_pos + 2, 4.5, y_pos + 1)
        draw_arrow(8, y_pos + 2, 5.5, y_pos + 1)

        y_pos -= 2

        # Positional Embedding
        draw_box(
            3.5,
            y_pos,
            3,
            0.8,
            f"+ Positional Embedding\n{cfg.IMG_SIZE//cfg.PATCH_SIZE}×{cfg.IMG_SIZE//cfg.PATCH_SIZE}×{cfg.EMBED_DIM}",
            colors["embedding"],
        )
        draw_arrow(5, y_pos + 1.8, 5, y_pos + 0.8)

        y_pos -= 1.5

        # Cross-Attention Blocks
        for i in range(cfg.DEPTH_CROSS):
            draw_box(
                2,
                y_pos,
                6,
                1,
                f"CrossViT Block {i+1}\n{cfg.NUM_HEADS} heads, Cross-Attention + MLP",
                colors["cross_attention"],
            )
            if i < cfg.DEPTH_CROSS - 1:
                draw_arrow(5, y_pos, 5, y_pos - 0.5)
            y_pos -= 1.5

        # Fusion
        draw_box(
            3.5, y_pos, 3, 0.8, "Feature Fusion\n(Average)", colors["cross_attention"]
        )
        draw_arrow(5, y_pos + 1.5, 5, y_pos + 0.8)

        y_pos -= 1.3

        # Focal Transformer Blocks
        for i in range(cfg.DEPTH_FOCAL):
            draw_box(
                2,
                y_pos,
                6,
                1,
                f"Focal Transformer Block {i+1}\nFocal Modulation + MLP\nWindow: {cfg.FOCAL_WINDOW}, Levels: {cfg.FOCAL_LEVEL}",
                colors["focal_transformer"],
            )
            if i < cfg.DEPTH_FOCAL - 1:
                draw_arrow(5, y_pos, 5, y_pos - 0.5)
            y_pos -= 1.5

        # Decoder layers
        decoder_layers = [
            ("ConvTranspose2d", f"{cfg.EMBED_DIM}→512, 4×4, stride=2"),
            ("ConvTranspose2d", "512→256, 4×4, stride=2"),
            ("ConvTranspose2d", "256→128, 4×4, stride=2"),
            ("ConvTranspose2d", "128→64, 4×4, stride=2"),
            ("Conv2d + Sigmoid", f"64→3, 3×3"),
        ]

        for i, (name, desc) in enumerate(decoder_layers):
            draw_box(
                2.5, y_pos, 5, 0.8, f"{name}\n{desc}", colors["decoder"], text_size=9
            )
            if i < len(decoder_layers) - 1:
                draw_arrow(5, y_pos, 5, y_pos - 0.3)
            y_pos -= 1.1

        # Output
        draw_box(
            3.5,
            y_pos,
            3,
            1,
            f"Fused Image\n{cfg.IMG_SIZE}×{cfg.IMG_SIZE}×3",
            colors["output"],
        )
        draw_arrow(5, y_pos + 1.1, 5, y_pos + 1)

        # Add title and legend
        ax.text(
            5,
            24.5,
            "FocalCrossViTHybrid Architecture",
            ha="center",
            fontsize=16,
            weight="bold",
        )

        # Legend
        legend_x = 0.5
        legend_y = 3
        legend_items = [
            ("Input/Output", colors["input"]),
            ("Embedding", colors["embedding"]),
            ("Cross-Attention", colors["cross_attention"]),
            ("Focal Transformer", colors["focal_transformer"]),
            ("Decoder", colors["decoder"]),
        ]

        for i, (label, color) in enumerate(legend_items):
            draw_box(legend_x, legend_y - i * 0.5, 1.5, 0.3, label, color, text_size=8)

        plt.tight_layout()
        plt.savefig("model_architecture_custom.png", dpi=300, bbox_inches="tight")
        plt.show()

        print("✓ Custom architecture diagram created successfully!")

    except Exception as e:
        print(f"Could not create custom visualization: {e}")

    # Method 2: Simplified torchviz (for computational graph)
    try:
        from torchviz import make_dot

        # Create a smaller dummy input for cleaner graph
        small_dummy_near = torch.randn(1, 3, cfg.IMG_SIZE // 4, cfg.IMG_SIZE // 4).to(
            cfg.DEVICE
        )
        small_dummy_far = torch.randn(1, 3, cfg.IMG_SIZE // 4, cfg.IMG_SIZE // 4).to(
            cfg.DEVICE
        )

        # Create a simplified model for visualization
        simple_model = FocalCrossViTHybrid(
            img_size=cfg.IMG_SIZE // 4,
            patch_size=cfg.PATCH_SIZE // 2,
            embed_dim=128,  # Smaller embedding
            depth_cross=2,  # Fewer blocks
            depth_focal=2,
            num_heads=4,
            focal_window=cfg.FOCAL_WINDOW,
            focal_level=2,
        ).to(cfg.DEVICE)

        output_simple = simple_model(small_dummy_near, small_dummy_far)

        # Create clean visualization
        dot = make_dot(output_simple, params=dict(simple_model.named_parameters()))
        dot.attr(rankdir="TB")
        dot.attr(
            "node", shape="box", style="filled", fillcolor="lightblue", fontsize="10"
        )
        dot.attr("edge", color="black")
        dot.attr(size="12,16!")
        dot.attr(dpi="150")

        # Simplify node names
        dot.node_attr.update(fontname="Arial")

        dot.render("model_computation_graph", format="png", cleanup=True)
        print("✓ Simplified computation graph saved as model_computation_graph.png")

    except ImportError:
        print("torchviz not available for computation graph")
    except Exception as e:
        print(f"Could not create torchviz visualization: {e}")

    # Method 3: Model summary statistics
    print("\n" + "=" * 60)
    print("MODEL ARCHITECTURE DETAILS")
    print("=" * 60)

    def count_parameters(model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Count parameters in each component
    patch_embed_params = count_parameters(model.patch_embed)
    cross_blocks_params = sum(count_parameters(block) for block in model.cross_blocks)
    focal_blocks_params = sum(count_parameters(block) for block in model.focal_blocks)
    decoder_params = count_parameters(model.decoder)

    print(f"Patch Embedding: {patch_embed_params:,} parameters")
    print(
        f"Cross-Attention Blocks ({cfg.DEPTH_CROSS}): {cross_blocks_params:,} parameters"
    )
    print(
        f"Focal Transformer Blocks ({cfg.DEPTH_FOCAL}): {focal_blocks_params:,} parameters"
    )
    print(f"Decoder: {decoder_params:,} parameters")
    print(f"Total: {count_parameters(model):,} parameters")

    # Calculate model size and FLOPs estimate
    total_params = count_parameters(model)
    model_size_mb = total_params * 4 / (1024 * 1024)  # Assuming float32
    print(f"Model Size: {model_size_mb:.1f} MB")

    print("=" * 60)


# Create comprehensive model architecture visualization
visualize_model_architecture(model, dummy_near, dummy_far)

# | ## 5. Loss Functions

# | ### Perceptual Loss (VGG)


class PerceptualLoss(nn.Module):
    def __init__(self, layers=["relu_1_1", "relu_2_1", "relu_3_1", "relu_4_1"]):
        super().__init__()
        self.vgg = (
            vgg19(weights="VGG19_Weights.IMAGENET1K_V1").features.to(cfg.DEVICE).eval()
        )
        self.layer_name_mapping = {
            "3": "relu_1_1",
            "8": "relu_2_1",
            "17": "relu_3_1",
            "26": "relu_4_1",
        }
        self.layers = layers
        for param in self.vgg.parameters():
            param.requires_grad = False

    def forward(self, x):
        output = {}
        for name, module in self.vgg._modules.items():
            x = module(x)
            if name in self.layer_name_mapping:
                output[self.layer_name_mapping[name]] = x
        return output

    def compute_loss(self, pred, target):
        pred_feat = self.forward(pred)
        target_feat = self.forward(target)
        return sum(F.mse_loss(pred_feat[l], target_feat[l]) for l in self.layers)


# | ### SSIM Loss


class SSIM(nn.Module):
    def __init__(self, window_size=11, channel=3):
        super().__init__()
        self.window = self.create_window(window_size, channel).to(cfg.DEVICE)

    def gaussian(self, window_size, sigma):
        gauss = torch.tensor(
            [
                np.exp(-((x - window_size // 2) ** 2) / float(2 * sigma**2))
                for x in range(window_size)
            ]
        )
        return gauss / gauss.sum()

    def create_window(self, window_size, channel):
        _1D_window = self.gaussian(window_size, 1.5).unsqueeze(1)
        _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
        return _2D_window.expand(channel, 1, window_size, window_size).contiguous()

    def forward(self, img1, img2):
        mu1 = F.conv2d(img1, self.window, padding=5, groups=3)
        mu2 = F.conv2d(img2, self.window, padding=5, groups=3)
        mu1_sq, mu2_sq, mu1_mu2 = mu1.pow(2), mu2.pow(2), mu1 * mu2
        sigma1_sq = F.conv2d(img1 * img1, self.window, padding=5, groups=3) - mu1_sq
        sigma2_sq = F.conv2d(img2 * img2, self.window, padding=5, groups=3) - mu2_sq
        sigma12 = F.conv2d(img1 * img2, self.window, padding=5, groups=3) - mu1_mu2
        C1, C2 = 0.01**2, 0.03**2
        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / (
            (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
        )
        return ssim_map.mean()


# | ### Gradient Loss


class GradientLoss(nn.Module):
    def __init__(self):
        super().__init__()
        sobel_x = torch.tensor(
            [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32
        ).view(1, 1, 3, 3)
        sobel_y = torch.tensor(
            [[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32
        ).view(1, 1, 3, 3)
        self.sobel_x = sobel_x.to(cfg.DEVICE)
        self.sobel_y = sobel_y.to(cfg.DEVICE)

    def forward(self, pred, target):
        pred_gray = torch.mean(pred, 1, True)
        target_gray = torch.mean(target, 1, True)
        pred_grad = torch.sqrt(
            F.conv2d(pred_gray, self.sobel_x, padding=1) ** 2
            + F.conv2d(pred_gray, self.sobel_y, padding=1) ** 2
            + 1e-8
        )
        target_grad = torch.sqrt(
            F.conv2d(target_gray, self.sobel_x, padding=1) ** 2
            + F.conv2d(target_gray, self.sobel_y, padding=1) ** 2
            + 1e-8
        )
        return F.l1_loss(pred_grad, target_grad)


# | ### Focus Map Loss


class FocusMapLoss(nn.Module):
    def __init__(self):
        super().__init__()
        laplacian_kernel = torch.tensor(
            [[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=torch.float32
        ).view(1, 1, 3, 3)
        self.laplacian_kernel = laplacian_kernel.to(cfg.DEVICE)

    def get_focus_map(self, img):
        gray = torch.mean(img, 1, True)
        return torch.abs(F.conv2d(gray, self.laplacian_kernel, padding=1))

    def forward(self, fused, near, far):
        focus_fused = self.get_focus_map(fused)
        focus_max = torch.max(self.get_focus_map(near), self.get_focus_map(far))
        preservation = F.l1_loss(focus_fused, focus_max)
        enhancement = torch.mean(torch.clamp(focus_max - focus_fused, min=0))
        return preservation + 0.5 * enhancement


# | ### Combined MFIF Loss


class MFIFLoss(nn.Module):
    def __init__(self, alpha=1.0, beta=0.5, gamma=0.3, delta=0.2, epsilon=0.1):
        super().__init__()
        self.weights = {
            "l1": alpha,
            "ssim": beta,
            "perceptual": gamma,
            "grad": delta,
            "focus": epsilon,
        }
        self.l1_loss = nn.L1Loss()
        self.ssim_loss = SSIM()
        self.perceptual_loss = PerceptualLoss()
        self.gradient_loss = GradientLoss()
        self.focus_map_loss = FocusMapLoss()

    def forward(self, fused, near, far):
        pseudo_gt = (near + far) / 2
        losses = {
            "l1": self.l1_loss(fused, pseudo_gt),
            "ssim": 1 - self.ssim_loss(fused, pseudo_gt),
            "perceptual": (
                self.perceptual_loss.compute_loss(fused, near)
                + self.perceptual_loss.compute_loss(fused, far)
            )
            / 2,
            "grad": (self.gradient_loss(fused, near) + self.gradient_loss(fused, far))
            / 2,
            "focus": self.focus_map_loss(fused, near, far),
        }
        total_loss = sum(self.weights[k] * losses[k] for k in losses)
        losses["total"] = total_loss
        return losses


# | ## 6. Metrics


class MFIFMetrics:
    def __init__(self):
        self.reset()

    def reset(self):
        self.scores = {k: [] for k in ["PSNR", "SSIM", "QABF"]}

    def update(self, fused, near, far):
        target = (near + far) / 2
        fused_np = np.clip(fused.squeeze().permute(1, 2, 0).cpu().numpy(), 0, 1)
        target_np = np.clip(target.squeeze().permute(1, 2, 0).cpu().numpy(), 0, 1)
        near_np = np.clip(near.squeeze().permute(1, 2, 0).cpu().numpy(), 0, 1)
        far_np = np.clip(far.squeeze().permute(1, 2, 0).cpu().numpy(), 0, 1)
        self.scores["PSNR"].append(psnr(target_np, fused_np, data_range=1.0))
        self.scores["SSIM"].append(
            skimage_ssim(
                target_np, fused_np, multichannel=True, channel_axis=-1, data_range=1.0
            )
        )

    def compute(self):
        return {k: (np.mean(v), np.std(v)) for k, v in self.scores.items()}


# | ## 7. Training

# | ### Helper Functions


def save_checkpoint(model, optimizer, epoch, loss, filepath, scaler=None):
    """Save model checkpoint with error handling"""
    try:
        os.makedirs(
            os.path.dirname(filepath) if os.path.dirname(filepath) else ".",
            exist_ok=True,
        )
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "loss": loss,
            "config": vars(cfg),  # Save configuration
        }
        if scaler is not None:
            checkpoint["scaler_state_dict"] = scaler.state_dict()

        torch.save(checkpoint, filepath)
        print(f"Checkpoint saved: {filepath}")
    except Exception as e:
        print(f"Error saving checkpoint: {e}")


def load_checkpoint(filepath, model, optimizer=None, scaler=None):
    """Load model checkpoint with error handling"""
    try:
        if not os.path.exists(filepath):
            print(f"Checkpoint not found: {filepath}")
            return 0

        ckpt = torch.load(filepath, map_location=cfg.DEVICE)
        model.load_state_dict(ckpt["model_state_dict"])

        if optimizer and "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if scaler and "scaler_state_dict" in ckpt:
            scaler.load_state_dict(ckpt["scaler_state_dict"])

        print(f"Checkpoint loaded: {filepath}")
        return ckpt.get("epoch", 0)
    except Exception as e:
        print(f"Error loading checkpoint: {e}")
        return 0


# | ### Validation Loop


def validate(model, loader, criterion):
    """Validation loop with memory management"""
    model.eval()
    total_loss = 0
    num_samples = 0

    with torch.no_grad():
        for batch_idx, (near, far) in enumerate(loader):
            try:
                near, far = near.to(cfg.DEVICE, non_blocking=True), far.to(
                    cfg.DEVICE, non_blocking=True
                )

                # Skip dummy batches
                if torch.all(near == 0) and torch.all(far == 0):
                    continue

                fused = model(near, far)
                loss = criterion(fused, near, far)["total"]

                total_loss += loss.item() * near.size(0)
                num_samples += near.size(0)

                # Memory cleanup for large models
                if batch_idx % 10 == 0 and cfg.DEVICE.type == "cuda":
                    torch.cuda.empty_cache()

            except Exception as e:
                print(f"Error in validation batch {batch_idx}: {e}")
                continue

    return total_loss / max(num_samples, 1)


# | ### Training Loop


def train(
    model,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    scheduler,
    epochs,
    resume_epoch=0,
):
    """Enhanced training loop with improved logging and error handling"""
    print("=" * 60)
    print("STARTING TRAINING")
    print("=" * 60)
    print(f"Total epochs: {epochs}")
    print(f"Starting from epoch: {resume_epoch + 1}")
    print(f"Training batches: {len(train_loader)}")
    print(f"Validation batches: {len(val_loader)}")
    print(f"Device: {cfg.DEVICE}")
    print("=" * 60)

    # Initialize W&B with better error handling
    wandb_enabled = False
    if cfg.USE_WANDB and WANDB_AVAILABLE:
        try:
            # Try to initialize wandb with better configuration
            wandb.init(
                project="focal-crossvit-mfif",
                config=vars(cfg),
                resume="allow",
                mode="online",  # Force online mode
            )
            wandb_enabled = True
            print("✓ W&B initialized successfully")
        except Exception as e:
            print(f"✗ W&B initialization failed: {e}")
            print("  Continuing without W&B logging...")
            wandb_enabled = False

    scaler = GradScaler() if cfg.USE_AMP else None
    history = {"train_loss": [], "val_loss": []}
    best_val_loss = float("inf")
    patience_counter = 0
    max_patience = 15

    print(f"Mixed precision training: {'Enabled' if cfg.USE_AMP else 'Disabled'}")
    print(f"Gradient clipping: {cfg.GRAD_CLIP_NORM}")
    print("-" * 60)

    for epoch in range(resume_epoch + 1, epochs + 1):
        print(f"\n🔄 Starting Epoch {epoch}/{epochs}")
        epoch_start_time = time.time()

        model.train()
        epoch_loss = 0
        num_samples = 0
        batch_losses = []

        try:
            # Use explicit progress bar configuration
            progress_bar = tqdm(
                enumerate(train_loader),
                total=len(train_loader),
                desc=f"Epoch {epoch}/{epochs}",
                unit="batch",
                ncols=100,
                leave=True,
            )

            for batch_idx, (near, far) in progress_bar:
                try:
                    # Move to device
                    near = near.to(cfg.DEVICE, non_blocking=True)
                    far = far.to(cfg.DEVICE, non_blocking=True)

                    # Skip dummy batches
                    if torch.all(near == 0) and torch.all(far == 0):
                        print(f"⚠️  Skipping dummy batch {batch_idx}")
                        continue

                    # Forward pass and loss calculation
                    optimizer.zero_grad()

                    if cfg.USE_AMP and cfg.DEVICE.type == "cuda":
                        with autocast(device_type="cuda"):
                            fused = model(near, far)
                            losses = criterion(fused, near, far)

                        # Backward pass with scaling
                        scaler.scale(losses["total"]).backward()
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            model.parameters(), cfg.GRAD_CLIP_NORM
                        )
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        fused = model(near, far)
                        losses = criterion(fused, near, far)
                        losses["total"].backward()
                        torch.nn.utils.clip_grad_norm_(
                            model.parameters(), cfg.GRAD_CLIP_NORM
                        )
                        optimizer.step()

                    # Update metrics
                    batch_loss = losses["total"].item()
                    epoch_loss += batch_loss * near.size(0)
                    num_samples += near.size(0)
                    batch_losses.append(batch_loss)

                    # Update progress bar
                    avg_loss = epoch_loss / num_samples
                    progress_bar.set_postfix(
                        {
                            "loss": f"{batch_loss:.4f}",
                            "avg": f"{avg_loss:.4f}",
                            "lr": f"{scheduler.get_last_lr()[0]:.6f}",
                        }
                    )

                    # Detailed logging every 10 batches
                    if batch_idx % 10 == 0:
                        print(
                            f"  Batch {batch_idx:3d}/{len(train_loader)}: "
                            f"Loss={batch_loss:.4f}, Avg={avg_loss:.4f}"
                        )

                    # Memory cleanup
                    if batch_idx % 20 == 0 and cfg.DEVICE.type == "cuda":
                        torch.cuda.empty_cache()

                except Exception as e:
                    print(f"❌ Error in training batch {batch_idx}: {e}")
                    import traceback

                    traceback.print_exc()
                    continue

            # Calculate epoch metrics
            train_loss = epoch_loss / max(num_samples, 1)

            print(f"\n📊 Running validation...")
            val_start_time = time.time()
            val_loss = validate(model, val_loader, criterion)
            val_time = time.time() - val_start_time

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)

            # Calculate epoch time
            epoch_time = time.time() - epoch_start_time

            # Comprehensive epoch summary
            print(f"\n📈 EPOCH {epoch} SUMMARY:")
            print(f"  ├─ Train Loss: {train_loss:.6f}")
            print(f"  ├─ Val Loss:   {val_loss:.6f}")
            print(f"  ├─ Learning Rate: {scheduler.get_last_lr()[0]:.8f}")
            print(f"  ├─ Epoch Time: {epoch_time:.1f}s")
            print(f"  ├─ Val Time: {val_time:.1f}s")
            print(f"  └─ Samples: {num_samples}")

            # W&B logging with error handling
            if wandb_enabled:
                try:
                    wandb.log(
                        {
                            "epoch": epoch,
                            "train_loss": train_loss,
                            "val_loss": val_loss,
                            "learning_rate": scheduler.get_last_lr()[0],
                            "epoch_time": epoch_time,
                            "samples_processed": num_samples,
                        }
                    )
                    print("  ✓ Logged to W&B")
                except Exception as e:
                    print(f"  ⚠️  W&B logging error: {e}")

            # Model checkpointing
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(
                    model, optimizer, epoch, val_loss, "best_model.pth", scaler
                )
                print(f"  🏆 NEW BEST MODEL! Val Loss: {best_val_loss:.6f}")
                patience_counter = 0
            else:
                patience_counter += 1
                print(f"  ⏳ Patience: {patience_counter}/{max_patience}")

            # Early stopping check
            if patience_counter >= max_patience:
                print(
                    f"\n🛑 EARLY STOPPING triggered after {max_patience} epochs without improvement"
                )
                break

            # Periodic checkpointing
            if epoch % cfg.SAVE_INTERVAL == 0:
                save_checkpoint(
                    model,
                    optimizer,
                    epoch,
                    val_loss,
                    f"checkpoint_epoch_{epoch}.pth",
                    scaler,
                )
                print(f"  💾 Periodic checkpoint saved")

            # Update learning rate
            scheduler.step()
            print("-" * 60)

        except Exception as e:
            print(f"❌ Critical error in epoch {epoch}: {e}")
            import traceback

            traceback.print_exc()
            continue

    # Training completion
    print("\n" + "=" * 60)
    print("TRAINING COMPLETED")
    print("=" * 60)
    print(f"Best validation loss: {best_val_loss:.6f}")
    print(f"Total epochs completed: {len(history['train_loss'])}")

    if wandb_enabled:
        try:
            wandb.finish()
            print("✓ W&B session finished")
        except:
            print("⚠️  Error finishing W&B session")

    return history


# | ### Training


print("=" * 60)
print("INITIALIZING TRAINING")
print("=" * 60)

# Initialize optimizer and scheduler
print("📋 Setting up optimizer and scheduler...")
optimizer = optim.AdamW(model.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
scheduler = CosineAnnealingLR(optimizer, T_max=cfg.EPOCHS, eta_min=1e-6)
criterion = MFIFLoss()

print(f"✓ Optimizer: AdamW (lr={cfg.LR}, weight_decay={cfg.WEIGHT_DECAY})")
print(f"✓ Scheduler: CosineAnnealingLR (T_max={cfg.EPOCHS})")
print(f"✓ Loss function: MFIFLoss (5 components)")

# Check for existing checkpoint to resume training
resume_epoch = 0
if os.path.exists("best_model.pth"):
    print("\n📂 Found existing checkpoint...")
    try:
        resume_epoch = load_checkpoint("best_model.pth", model, optimizer)
        print(f"✓ Successfully resumed from epoch {resume_epoch}")
    except Exception as e:
        print(f"❌ Failed to load checkpoint: {e}")
        print("  Starting training from scratch...")
        resume_epoch = 0
else:
    print("\n📂 No checkpoint found - starting fresh training")

print(f"\nTraining will run from epoch {resume_epoch + 1} to {cfg.EPOCHS}")
print("=" * 60)

# Test a forward pass before training
print("\n🧪 Testing model forward pass...")
try:
    with torch.no_grad():
        test_near = torch.randn(1, 3, cfg.IMG_SIZE, cfg.IMG_SIZE).to(cfg.DEVICE)
        test_far = torch.randn(1, 3, cfg.IMG_SIZE, cfg.IMG_SIZE).to(cfg.DEVICE)
        test_output = model(test_near, test_far)
        test_loss = criterion(test_output, test_near, test_far)
        print(f"✓ Forward pass successful")
        print(f"  Output shape: {test_output.shape}")
        print(f"  Test loss: {test_loss['total'].item():.4f}")
        del test_near, test_far, test_output, test_loss
        torch.cuda.empty_cache() if cfg.DEVICE.type == "cuda" else None
except Exception as e:
    print(f"❌ Forward pass failed: {e}")
    print("  This indicates a serious model configuration issue!")
    raise e

print("✓ All systems ready for training!")
print("=" * 60)

# Start training
history = train(
    model,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    scheduler,
    cfg.EPOCHS,
    resume_epoch,
)

# | ### Plot Training History


if "history" in locals():
    # Create subplots for better visualization
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    # Plot training and validation loss
    ax1.plot(history["train_loss"], label="Training Loss", marker="o")
    ax1.plot(history["val_loss"], label="Validation Loss", marker="s")
    ax1.set_title("Training and Validation Loss")
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot learning rate schedule
    if "scheduler" in locals():
        lrs = [scheduler.get_last_lr()[0] for _ in range(len(history["train_loss"]))]
        ax2.plot(lrs, color="green", marker="^")
        ax2.set_title("Learning Rate Schedule")
        ax2.set_xlabel("Epochs")
        ax2.set_ylabel("Learning Rate")
        ax2.grid(True, alpha=0.3)
        ax2.set_yscale("log")

    plt.tight_layout()
    plt.show()

    # Print final metrics
    print(f"Final Training Loss: {history['train_loss'][-1]:.4f}")
    print(f"Final Validation Loss: {history['val_loss'][-1]:.4f}")
    print(f"Best Validation Loss: {min(history['val_loss']):.4f}")

# | ## 7.5 Model Component Analysis
# | Visualize key components of the model architecture


# | ### Visualize Focal Modulation Component
# | Display how the Focal Modulation mechanism processes spatial information


# -----------------------------
def visualize_focal_modulation():
    """Visualize the focal modulation mechanism"""
    try:
        # Create a sample feature map
        batch_size, height, width, channels = 1, 14, 14, 768
        x = torch.randn(batch_size, height, width, channels).to(cfg.DEVICE)

        # Create focal modulation layer
        focal_mod = FocalModulation(
            dim=channels, focal_window=cfg.FOCAL_WINDOW, focal_level=cfg.FOCAL_LEVEL
        ).to(cfg.DEVICE)

        # Forward pass
        with torch.no_grad():
            output = focal_mod(x)

        # Visualize input and output feature maps (first channel)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        input_map = x[0, :, :, 0].cpu().numpy()
        output_map = output[0, :, :, 0].cpu().numpy()

        im1 = ax1.imshow(input_map, cmap="viridis")
        ax1.set_title("Input Feature Map (First Channel)")
        ax1.axis("off")
        plt.colorbar(im1, ax=ax1)

        im2 = ax2.imshow(output_map, cmap="viridis")
        ax2.set_title("Focal Modulation Output (First Channel)")
        ax2.axis("off")
        plt.colorbar(im2, ax=ax2)

        plt.tight_layout()
        plt.show()

        print("Focal Modulation visualization completed")
        print(f"Input shape: {x.shape}")
        print(f"Output shape: {output.shape}")

    except Exception as e:
        print(f"Could not visualize focal modulation: {e}")


# -----------------------------
# Visualize focal modulation if we're in a notebook environment
if "get_ipython" in globals():
    visualize_focal_modulation()


# | ## 8. Inference & Visualization

# | ### Inference Function


def inference_single_pair(model, near_path, far_path, device):
    """Enhanced inference function with error handling"""
    model.eval()
    try:
        transform = get_transforms(cfg.IMG_SIZE, is_training=False)

        # Check if paths exist
        if not os.path.exists(near_path) or not os.path.exists(far_path):
            print(f"Image files not found: {near_path}, {far_path}")
            return torch.zeros(3, cfg.IMG_SIZE, cfg.IMG_SIZE)

        near_tensor = (
            transform(Image.open(near_path).convert("RGB")).unsqueeze(0).to(device)
        )
        far_tensor = (
            transform(Image.open(far_path).convert("RGB")).unsqueeze(0).to(device)
        )

        with torch.no_grad():
            fused_tensor = model(near_tensor, far_tensor).squeeze(0)
        return fused_tensor.cpu()

    except Exception as e:
        print(f"Error in inference: {e}")
        return torch.zeros(3, cfg.IMG_SIZE, cfg.IMG_SIZE)


# | ### Denormalization for Visualization


def denormalize(tensor):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return torch.clamp(tensor * std + mean, 0, 1)


# | ### Visualize Attention Maps (if available)


def visualize_attention_maps(model, near_img, far_img, device):
    """Visualize attention maps from the model if possible"""
    try:
        model.eval()
        with torch.no_grad():
            # This would require modifying the model to return attention weights
            # For now, we'll just print information about where attention mechanisms are used
            print("Attention Visualization:")
            print(
                "- Focal Modulation: Adaptive spatial attention with multi-scale focal windows"
            )
            print(
                "- Cross-Attention: Cross-view attention between near and far focus images"
            )
            print(
                "- Transformer-based attention mechanisms used throughout the network"
            )
    except Exception as e:
        print(f"Could not visualize attention maps: {e}")


# -----------------------------
# Visualize attention information
if "near_img" in locals() and "far_img" in locals():
    visualize_attention_maps(best_model, near_img, far_img, cfg.DEVICE)


try:
    best_model = FocalCrossViTHybrid(
        img_size=cfg.IMG_SIZE,
        patch_size=cfg.PATCH_SIZE,
        embed_dim=cfg.EMBED_DIM,
        depth_cross=cfg.DEPTH_CROSS,
        depth_focal=cfg.DEPTH_FOCAL,
        num_heads=cfg.NUM_HEADS,
        focal_window=cfg.FOCAL_WINDOW,
        focal_level=cfg.FOCAL_LEVEL,
    ).to(cfg.DEVICE)

    if os.path.exists("best_model.pth"):
        load_checkpoint("best_model.pth", best_model, None)
        print("Best model loaded successfully")
    else:
        print("No best model found, using current model")
        best_model = model

    val_dataset = LytroDataset(cfg.DATA_ROOT, use_triple_series=True)

    # Visualize multiple examples
    num_examples = min(3, len(val_dataset))

    if num_examples > 0 and val_dataset.image_pairs[0][0] != "dummy":
        fig, axes = plt.subplots(num_examples, 3, figsize=(18, 6 * num_examples))

        # If only one example, reshape axes for consistent indexing
        if num_examples == 1:
            axes = axes.reshape(1, -1)

        for i in range(num_examples):
            near_path, far_path = val_dataset.image_pairs[i]

            fused_result = inference_single_pair(
                best_model, near_path, far_path, cfg.DEVICE
            )
            fused_vis = denormalize(fused_result)

            near_img = Image.open(near_path).resize((cfg.IMG_SIZE, cfg.IMG_SIZE))
            far_img = Image.open(far_path).resize((cfg.IMG_SIZE, cfg.IMG_SIZE))

            axes[i, 0].imshow(near_img)
            axes[i, 0].set_title(f"Near Focus Input {i+1}")
            axes[i, 0].axis("off")

            axes[i, 1].imshow(far_img)
            axes[i, 1].set_title(f"Far Focus Input {i+1}")
            axes[i, 1].axis("off")

            axes[i, 2].imshow(fused_vis.permute(1, 2, 0))
            axes[i, 2].set_title(f"Fused Output {i+1}")
            axes[i, 2].axis("off")

        plt.tight_layout()
        plt.show()

        # Show a quantitative comparison if metrics are available
        print(f"Visualized {num_examples} fusion examples")
    else:
        print("No valid images available for visualization")

except Exception as e:
    print(f"Error in final visualization: {e}")
    print("Training completed but visualization failed")


# | ## 9. Model Analysis Summary

# | Provide a summary of the model architecture and training process


def model_summary():
    """Print a summary of the model architecture"""
    print("=" * 60)
    print("MODEL ARCHITECTURE SUMMARY")
    print("=" * 60)
    print("Model: FocalCrossViTHybrid")
    print(f"Input Size: {cfg.IMG_SIZE}x{cfg.IMG_SIZE}")
    print(f"Patch Size: {cfg.PATCH_SIZE}x{cfg.PATCH_SIZE}")
    print(f"Embedding Dimension: {cfg.EMBED_DIM}")
    print(f"CrossViT Blocks: {cfg.DEPTH_CROSS}")
    print(f"Focal Transformer Blocks: {cfg.DEPTH_FOCAL}")
    print(f"Attention Heads: {cfg.NUM_HEADS}")
    print(f"Focal Window Size: {cfg.FOCAL_WINDOW}")
    print(f"Focal Levels: {cfg.FOCAL_LEVEL}")
    print("=" * 60)

    # Print model parameter count
    total_params = sum(p.numel() for p in best_model.parameters())
    trainable_params = sum(
        p.numel() for p in best_model.parameters() if p.requires_grad
    )
    print(f"Total Parameters: {total_params:,}")
    print(f"Trainable Parameters: {trainable_params:,}")
    print("=" * 60)


model_summary()
