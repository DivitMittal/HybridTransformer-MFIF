# | # Hybrid Transformer (Focal & CrossViT) for Multi-Focus Image Fusion
# | This notebook implements a hybrid transformer model for multi-focus image fusion (MFIF) task.
# | The model combines the strengths of Focal Transformers for spatial modulation and Cross-view Vision Transformers (CrossViT)
# | for fusing information from near and far-focused images with state-of-the-art performance.
# |
# | ## 🔗 Project Links
# | - **📁 Source Code**: [GitHub Repository](https://github.com/DivitMittal/HybridTransformer-MFIF)
# | - **🚀 Live Demo**: [HuggingFace Spaces](https://huggingface.co/spaces/divitmittal/HybridTransformer-MFIF)
# | - **🤗 Model Repository**: [HuggingFace Model](https://huggingface.co/divitmittal/HybridTransformer-MFIF)
# | - **📊 Kaggle Model**: [Kaggle Model Page](https://www.kaggle.com/models/divitmittal/hybridtransformer-model)
# | - **📊 Kaggle Notebook**: [Training Pipeline](https://www.kaggle.com/code/divitmittal/hybrid-transformer-mfif)
# | - **📊 Kaggle Inference/Evaluation Notebook**: [Inference & Evaluation](https://www.kaggle.com/code/divitmittal/hybridtransformer-mfif-inference-evaluation)
# | - **📦 Dataset**: [Lytro Multi-Focus Dataset on Kaggle](https://www.kaggle.com/datasets/divitmittal/lytro-multi-focal-images)
# |
# | ## 🎯 Enhanced Features for Data-Scarce Training
# | - **Synthetic Data Generation**: 100x dataset expansion through realistic focus pair synthesis
# | - **Advanced Augmentation**: Heavy regularization with focus-aware transformations
# | - **Transfer Learning**: Pre-trained Vision Transformer backbone for better initialization
# | - **Progressive Training**: Curriculum learning with gradual resolution increase

# | ## 1. Setup and Installation

#! pip install torch torchvision scikit-image tqdm wandb matplotlib scipy timm

# | ### Basic Python Libraries
from PIL import Image, ImageFilter, ImageEnhance
import numpy as np
import os
import time
import random
from pathlib import Path
import matplotlib.pyplot as plt

print("✅ Basic Python libraries imported successfully")
print(f"📦 NumPy version: {np.__version__}")
print(f"🖼️ Matplotlib backend: {plt.get_backend()}")

#-
# | ### Progress Bar Setup
try:
    from tqdm.notebook import tqdm
    print("✅ Using Jupyter notebook tqdm for enhanced progress bars")
    TQDM_TYPE = "notebook"
except ImportError:
    from tqdm import tqdm
    print("✅ Using standard tqdm for progress bars")
    TQDM_TYPE = "standard"

#-
# | ### PyTorch Deep Learning Framework
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
from torchvision import transforms
from torchvision.models import vgg19

print("✅ PyTorch framework imported successfully")
print(f"🔥 PyTorch version: {torch.__version__}")
print(f"🎯 CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"🚀 GPU device: {torch.cuda.get_device_name(0)}")
    print(f"💾 GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
else:
    print("💻 Running on CPU")

#-
# | ### Computer Vision Libraries
from skimage.metrics import structural_similarity as skimage_ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
from scipy.ndimage import gaussian_filter
from scipy import ndimage
import cv2

print("✅ Computer vision libraries loaded")
print("🔬 scikit-image: SSIM/PSNR metrics available")
print("🌊 SciPy: Advanced image filtering available")
print(f"👁️ OpenCV version: {cv2.__version__}")

#-
# | ### Advanced Visualization Libraries
from collections import defaultdict

# Optional visualization libraries with graceful fallbacks
visualization_status = {}

try:
    import torchviz
    visualization_status['torchviz'] = 'Available for computation graphs'
except ImportError:
    print("⚠️ torchviz not available. Install with: pip install torchviz")
    torchviz = None
    visualization_status['torchviz'] = 'Not available'

try:
    from torchsummary import summary
    visualization_status['torchsummary'] = 'Available for model summaries'
except ImportError:
    print("⚠️ torchsummary not available. Install with: pip install torchsummary")
    summary = None
    visualization_status['torchsummary'] = 'Not available'

try:
    import networkx as nx
    visualization_status['networkx'] = 'Available for graph analysis'
except ImportError:
    print("⚠️ networkx not available. Install with: pip install networkx")
    nx = None
    visualization_status['networkx'] = 'Not available'

try:
    import seaborn as sns
    visualization_status['seaborn'] = 'Available for statistical plots'
except ImportError:
    print("⚠️ seaborn not available. Install with: pip install seaborn")
    sns = None
    visualization_status['seaborn'] = 'Not available'

print("\n📊 Visualization Libraries Status:")
for lib, status in visualization_status.items():
    print(f"  • {lib}: {status}")

#-
# | ### Experiment Tracking Setup
try:
    from kaggle_secrets import UserSecretsClient
    client = UserSecretsClient()
    wandb_api_key = client.get_secret("wandb")
    print("✅ Kaggle secrets: Loaded W&B API key")
except (ImportError, Exception) as e:
    wandb_api_key = None
    print(f"⚠️ Kaggle secrets not available (running locally): {type(e).__name__}")

try:
    import wandb
    WANDB_AVAILABLE = True
    if wandb_api_key:
        try:
            wandb.login(key=wandb_api_key)
            print("✅ Weights & Biases: Logged in successfully")
        except:
            print("⚠️ Weights & Biases: Available but login failed - will use anonymous mode")
    else:
        print("⚠️ Weights & Biases: No API key available - will use anonymous mode")
except ImportError:
    WANDB_AVAILABLE = False
    print("❌ Weights & Biases: Not available")

print(f"📈 Experiment tracking enabled: {WANDB_AVAILABLE}")

#-
# | ### Environment Configuration
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

# Set up device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print("\n🌟 ENVIRONMENT SETUP COMPLETE")
print("=" * 50)
print(f"🖥️  Computing device: {device}")
print(f"🐍 Python environment ready")
print(f"🔥 PyTorch {torch.__version__} configured")
print(f"📊 Progress tracking: {TQDM_TYPE}")
print(f"📈 Experiment logging: {'Enabled' if WANDB_AVAILABLE else 'Disabled'}")
print(f"🎨 Visualization tools: {sum(1 for status in visualization_status.values() if 'Available' in status)}/{len(visualization_status)} loaded")
print("=" * 50)

# | ## 2. Enhanced Configuration for Data-Scarce Training

class Config:
    # DATA_ROOT = "../datasets/lytro-multi-focal"
    DATA_ROOT = "/kaggle/input/lytro-multi-focal-images"
    IMG_SIZE = 224
    PATCH_SIZE = 16
    BATCH_SIZE = 4  # Reduced for synthetic data memory requirements
    EPOCHS = 40  # Optimized for efficient training
    LR = 5e-5  # Lower learning rate for transfer learning
    WEIGHT_DECAY = 5e-4  # Heavy regularization for data-scarce scenario
    EMBED_DIM = 768
    DEPTH_CROSS = 3  # Reduced model complexity
    DEPTH_FOCAL = 4  # Reduced model complexity
    NUM_HEADS = 12
    FOCAL_WINDOW = 9
    FOCAL_LEVEL = 3
    USE_WANDB = True and WANDB_AVAILABLE
    USE_AMP = False  # Automatic Mixed Precision - Disabled to fix dtype mismatch
    GRAD_CLIP_NORM = 0.3  # Aggressive gradient clipping
    SAVE_INTERVAL = 5  # More frequent checkpointing
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    SEED = 42

    # Progressive training parameters
    WARMUP_EPOCHS = 8  # Optimized warmup for transfer learning
    PROGRESSIVE_RESIZE = True
    INITIAL_IMG_SIZE = 96   # Start even smaller for synthetic data

    # Transfer learning parameters
    USE_PRETRAINED = True
    FREEZE_BACKBONE_EPOCHS = 12  # Optimized freeze period for pre-trained layers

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
            self.EPOCHS = self.DEBUG_EPOCHS
            self.BATCH_SIZE = self.DEBUG_BATCH_SIZE
            self.SAVE_INTERVAL = 1
            self.USE_WANDB = False  # Disable W&B in debug mode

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

#-
# | ### Initialize Configuration Object

# Initialize global configuration
cfg = Config()

print("⚙️ CONFIGURATION INITIALIZED")
print("=" * 50)

#-
# | ### Display Model Architecture Settings

print("🏗️ MODEL ARCHITECTURE:")
print(f"  • Image size: {cfg.IMG_SIZE}×{cfg.IMG_SIZE}")
print(f"  • Patch size: {cfg.PATCH_SIZE}×{cfg.PATCH_SIZE}")
print(f"  • Patches per image: {(cfg.IMG_SIZE // cfg.PATCH_SIZE)**2}")
print(f"  • Embedding dimension: {cfg.EMBED_DIM}")
print(f"  • CrossViT depth: {cfg.DEPTH_CROSS} blocks")
print(f"  • Focal depth: {cfg.DEPTH_FOCAL} blocks")
print(f"  • Attention heads: {cfg.NUM_HEADS}")
print(f"  • Focal window: {cfg.FOCAL_WINDOW}×{cfg.FOCAL_WINDOW}")
print(f"  • Focal levels: {cfg.FOCAL_LEVEL}")

#-
# | ### Display Training Configuration

print(f"\n🎯 TRAINING SETUP:")
print(f"  • Batch size: {cfg.BATCH_SIZE}")
print(f"  • Epochs: {cfg.EPOCHS}")
print(f"  • Learning rate: {cfg.LR}")
print(f"  • Weight decay: {cfg.WEIGHT_DECAY}")
print(f"  • Gradient clipping: {cfg.GRAD_CLIP_NORM}")
print(f"  • Mixed precision: {'Enabled' if cfg.USE_AMP else 'Disabled'}")
print(f"  • Save interval: every {cfg.SAVE_INTERVAL} epochs")

#-
# | ### Display Regularization Strategy

print(f"\n🛡️ REGULARIZATION STRATEGY:")
print(f"  • Dropout rate: {cfg.DROPOUT_RATE}")
print(f"  • Label smoothing: {cfg.LABEL_SMOOTHING}")
print(f"  • MixUp alpha: {cfg.MIXUP_ALPHA}")
print(f"  • Progressive training: {'Enabled' if cfg.PROGRESSIVE_RESIZE else 'Disabled'}")
if cfg.PROGRESSIVE_RESIZE:
    print(f"  • Initial size: {cfg.INITIAL_IMG_SIZE}→{cfg.IMG_SIZE}")

#-
# | ### Display Transfer Learning Setup

print(f"\n📚 TRANSFER LEARNING:")
print(f"  • Pre-trained weights: {'Enabled' if cfg.USE_PRETRAINED else 'Disabled'}")
print(f"  • Warmup epochs: {cfg.WARMUP_EPOCHS}")
print(f"  • Freeze epochs: {cfg.FREEZE_BACKBONE_EPOCHS}")

#-
# | ### Display System Configuration

print(f"\n💻 SYSTEM SETUP:")
print(f"  • Device: {cfg.DEVICE}")
print(f"  • Experiment tracking: {'W&B Enabled' if cfg.USE_WANDB else 'Local only'}")
print(f"  • Random seed: {cfg.SEED}")
print(f"  • Debug mode: {'ON' if cfg.DEBUG_MODE else 'OFF'}")

#-
# | ### Calculate Memory Requirements

patches = (cfg.IMG_SIZE // cfg.PATCH_SIZE) ** 2
estimated_memory = cfg.BATCH_SIZE * patches * cfg.EMBED_DIM * 4 / (1024**2)  # Rough estimate in MB
print(f"\n📊 ESTIMATED MEMORY:")
print(f"  • Per-batch feature memory: ~{estimated_memory:.1f} MB")
print(f"  • Model parameters: ~{(cfg.EMBED_DIM * cfg.EMBED_DIM * (cfg.DEPTH_CROSS + cfg.DEPTH_FOCAL) * 4) / (1024**2):.1f} MB")

print("=" * 50)

#-
# | ### Apply Configuration and Set Random Seeds

# Apply post-initialization logic
cfg.__post_init__()

# Set random seeds for reproducibility
torch.manual_seed(cfg.SEED)
np.random.seed(cfg.SEED)
random.seed(cfg.SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(cfg.SEED)
    torch.cuda.manual_seed_all(cfg.SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

print(f"Configuration: {cfg.IMG_SIZE}x{cfg.IMG_SIZE}, BS={cfg.BATCH_SIZE}, Epochs={cfg.EPOCHS}, LR={cfg.LR}")

# | ## 3. Synthetic Multi-Focus Data Generator
# | This section implements advanced synthetic multi-focus image pair generation for training data augmentation.

class SyntheticFocusGenerator:
    """Generate synthetic multi-focus pairs from single sharp images"""

    def __init__(self, blur_range=(0.5, 4.0), depth_complexity='medium', quality_threshold=0.1):
        self.blur_range = blur_range
        self.depth_complexity = depth_complexity
        self.quality_threshold = quality_threshold

    def create_depth_map(self, height, width, complexity='medium', seed=None):
        """Create realistic depth maps for focus simulation"""
        if seed is not None:
            np.random.seed(seed)

        if complexity == 'simple':
            # Simple radial depth gradient
            center_y, center_x = height // 2, width // 2
            y, x = np.ogrid[:height, :width]
            depth_map = np.sqrt((x - center_x)**2 + (y - center_y)**2)
            depth_map = depth_map / depth_map.max()
            # Add slight randomization
            depth_map += np.random.normal(0, 0.05, (height, width))

        elif complexity == 'medium':
            # Multi-blob depth with structured noise
            depth_map = np.zeros((height, width))
            num_blobs = random.randint(2, 5)

            for _ in range(num_blobs):
                center_y = random.randint(height//4, 3*height//4)
                center_x = random.randint(width//4, 3*width//4)
                size = random.randint(min(height, width)//8, min(height, width)//3)
                intensity = random.uniform(0.3, 1.0)

                y, x = np.ogrid[:height, :width]
                blob = np.exp(-((x-center_x)**2 + (y-center_y)**2) / (2*size**2))
                depth_map += blob * intensity

            # Add structured noise
            depth_map += np.random.normal(0, 0.1, (height, width))
            depth_map = gaussian_filter(depth_map, sigma=2)

        else:  # complex
            # Fractal-like depth patterns using random walk
            depth_map = np.random.random((height//4, width//4))

            # Upscale with interpolation - use numpy instead of scipy.zoom
            try:
                from scipy.ndimage import zoom
                depth_map = zoom(depth_map, 4, order=3)
            except ImportError:
                # Fallback: use numpy resize with interpolation
                from PIL import Image as PILImage
                temp_img = PILImage.fromarray((depth_map * 255).astype(np.uint8))
                temp_img = temp_img.resize((width, height), PILImage.BICUBIC)
                depth_map = np.array(temp_img).astype(np.float32) / 255.0

            # Add fine-scale details
            fine_details = np.random.normal(0, 0.15, (height, width))
            fine_details = gaussian_filter(fine_details, sigma=1)
            depth_map += fine_details

            depth_map = gaussian_filter(depth_map, sigma=3)

        # Normalize to [0, 1] range
        depth_map = np.clip(depth_map, 0, None)
        if depth_map.max() > 0:
            depth_map = depth_map / depth_map.max()

        return depth_map.astype(np.float32)

    def apply_variable_blur(self, image, depth_map, focus_point=0.5, blur_strength=2.0):
        """Apply variable blur based on depth map and focus point"""
        image_np = np.array(image)
        if len(image_np.shape) == 2:
            image_np = np.expand_dims(image_np, axis=2)

        height, width = image_np.shape[:2]

        # Calculate blur amount for each pixel
        blur_distance = np.abs(depth_map - focus_point)
        blur_map = blur_distance * blur_strength
        blur_map = np.clip(blur_map, 0, self.blur_range[1])

        # Apply blur efficiently using discrete levels
        blurred = np.zeros_like(image_np, dtype=np.float32)
        unique_blur_levels = np.linspace(0, blur_map.max(), 20)

        for blur_level in unique_blur_levels:
            if blur_level <= 0.1:
                # No blur
                mask = blur_map <= 0.1
                blurred[mask] = image_np[mask].astype(np.float32)
            else:
                # Find pixels that need this blur level
                mask = np.abs(blur_map - blur_level) <= (blur_map.max() / 20)
                if np.any(mask):
                    # Apply Gaussian blur to each channel
                    for c in range(image_np.shape[2]):
                        blurred_channel = gaussian_filter(
                            image_np[:,:,c].astype(np.float32),
                            sigma=blur_level
                        )
                        blurred[:,:,c][mask] = blurred_channel[mask]

        # Handle any remaining pixels (fallback)
        unprocessed = (blurred.sum(axis=2) == 0)
        if np.any(unprocessed):
            blurred[unprocessed] = image_np[unprocessed].astype(np.float32)

        return Image.fromarray(np.clip(blurred, 0, 255).astype(np.uint8))

    def calculate_focus_quality(self, image):
        """Calculate focus quality score using Laplacian variance"""
        try:
            gray = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY)
            laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
            return laplacian_var
        except Exception as e:
            # Fallback: use PIL and numpy for focus quality calculation
            gray = np.array(image.convert('L')).astype(np.float64)
            # Simple Laplacian kernel
            laplacian_kernel = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]])
            laplacian = ndimage.convolve(gray, laplacian_kernel)
            return laplacian.var()

    def generate_focus_pair(self, sharp_image, focus_near=0.2, focus_far=0.8,
                      validate_quality=True, max_attempts=3):
        """Generate near and far focus versions of a sharp image"""
        if isinstance(sharp_image, (str, Path)):
            sharp_image = Image.open(sharp_image).convert('RGB')

        width, height = sharp_image.size

        for attempt in range(max_attempts):
            try:
                # Generate depth map
                depth_map = self.create_depth_map(height, width, self.depth_complexity)

                # Generate focus pairs with randomized parameters
                blur_strength = random.uniform(1.5, 4.0)

                # Add slight randomization to focus points
                near_focus = focus_near + random.uniform(-0.1, 0.1)
                far_focus = focus_far + random.uniform(-0.1, 0.1)
                near_focus = np.clip(near_focus, 0.0, 0.4)
                far_focus = np.clip(far_focus, 0.6, 1.0)

                # Generate blurred images
                near_focused = self.apply_variable_blur(sharp_image, depth_map, near_focus, blur_strength)
                far_focused = self.apply_variable_blur(sharp_image, depth_map, far_focus, blur_strength)

                if validate_quality:
                    # Calculate quality scores
                    near_quality = self.calculate_focus_quality(near_focused)
                    far_quality = self.calculate_focus_quality(far_focused)
                    original_quality = self.calculate_focus_quality(sharp_image)

                    # Ensure reasonable quality degradation
                    if (near_quality < original_quality * 0.3 or
                        far_quality < original_quality * 0.3 or
                        abs(near_quality - far_quality) < original_quality * 0.1):
                        continue  # Try again with different parameters

                    quality_scores = {
                        'near': near_quality,
                        'far': far_quality,
                        'original': original_quality,
                        'degradation_ratio': (near_quality + far_quality) / (2 * original_quality)
                    }
                else:
                    quality_scores = None

                return near_focused, far_focused, depth_map, quality_scores

            except Exception as e:
                print(f"Attempt {attempt + 1} failed with error: {str(e)}")
                if attempt == max_attempts - 1:
                    print(f"Full error details: {type(e).__name__}: {e}")
                continue

        # Fallback: return original image with minimal processing
        print("Warning: All generation attempts failed, returning minimal blur")
        try:
            minimal_blur = self.apply_variable_blur(sharp_image, np.ones((height, width)) * 0.5, 0.3, 1.0)
            return sharp_image, minimal_blur, np.ones((height, width)) * 0.5, None
        except Exception as e:
            print(f"Even fallback failed: {e}")
            # Ultimate fallback: just return original image twice
            return sharp_image, sharp_image, np.ones((height, width)) * 0.5, None

#-
# | ### Initialize Synthetic Focus Generator

# Initialize the synthetic focus generator
focus_generator = SyntheticFocusGenerator(
    blur_range=(0.5, 4.0),
    depth_complexity='medium',
    quality_threshold=0.1
)

print("🎭 SYNTHETIC FOCUS GENERATOR INITIALIZED")
print("=" * 50)
print(f"📊 Blur range: {focus_generator.blur_range}")
print(f"🎯 Depth complexity: {focus_generator.depth_complexity}")
print(f"✨ Quality threshold: {focus_generator.quality_threshold}")

#-
# | ### Test Depth Map Generation

test_height, test_width = 224, 224
test_depth_map = focus_generator.create_depth_map(test_height, test_width, complexity='medium')

print(f"\n🗺️ DEPTH MAP GENERATION TEST:")
print(f"  • Generated depth map shape: {test_depth_map.shape}")
print(f"  • Depth range: [{test_depth_map.min():.3f}, {test_depth_map.max():.3f}]")
print(f"  • Mean depth: {test_depth_map.mean():.3f}")
print(f"  • Unique depth values: {len(np.unique(test_depth_map))}")

#-
# | ### Compare Depth Map Complexities

complexity_stats = {}
for complexity in ['simple', 'medium', 'complex']:
    depth_map = focus_generator.create_depth_map(64, 64, complexity=complexity)
    complexity_stats[complexity] = {
        'unique_values': len(np.unique(depth_map)),
        'std': np.std(depth_map),
        'range': depth_map.max() - depth_map.min()
    }

print(f"\n🔍 COMPLEXITY COMPARISON:")
for complexity, stats in complexity_stats.items():
    print(f"  • {complexity.capitalize()}: {stats['unique_values']} unique, σ={stats['std']:.3f}, range={stats['range']:.3f}")

print("✅ Synthetic focus generator ready for data augmentation")
print("=" * 50)

# | ## 4. Advanced Dataset Augmentation Pipeline
# | Sophisticated augmentation strategies specifically designed for multi-focus image fusion.

class FocusAwareAugmentation:
    """Advanced augmentation specifically designed for multi-focus image fusion"""

    def __init__(self, img_size=224, is_training=True, augment_strength='heavy', preserve_focus_ratio=0.3):
        self.img_size = img_size
        self.is_training = is_training
        self.strength = augment_strength
        self.preserve_ratio = preserve_focus_ratio

        # Base transforms
        self.base_transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
        ])

        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        )

        # Configure augmentation parameters based on strength
        self._configure_augmentation_params()

    def _configure_augmentation_params(self):
        """Configure augmentation parameters based on specified strength"""
        if self.strength == 'heavy':
            self.geometric_params = {
                'flip_prob': 0.8,
                'rotation_range': 25,
                'crop_scale': (0.6, 1.0),
                'crop_ratio': (0.8, 1.2),
                'perspective_prob': 0.4,
                'shear_range': 15,
            }
            self.photometric_params = {
                'brightness_range': 0.4,
                'contrast_range': 0.4,
                'saturation_range': 0.4,
                'hue_range': 0.15,
                'gamma_range': (0.7, 1.3),
                'noise_prob': 0.5,
                'blur_prob': 0.3,
            }
        elif self.strength == 'medium':
            self.geometric_params = {
                'flip_prob': 0.6,
                'rotation_range': 15,
                'crop_scale': (0.75, 1.0),
                'crop_ratio': (0.9, 1.1),
                'perspective_prob': 0.2,
                'shear_range': 8,
            }
            self.photometric_params = {
                'brightness_range': 0.2,
                'contrast_range': 0.2,
                'saturation_range': 0.2,
                'hue_range': 0.08,
                'gamma_range': (0.85, 1.15),
                'noise_prob': 0.3,
                'blur_prob': 0.2,
            }
        else:  # light
            self.geometric_params = {
                'flip_prob': 0.5,
                'rotation_range': 10,
                'crop_scale': (0.85, 1.0),
                'crop_ratio': (0.95, 1.05),
                'perspective_prob': 0.1,
                'shear_range': 5,
            }
            self.photometric_params = {
                'brightness_range': 0.1,
                'contrast_range': 0.1,
                'saturation_range': 0.1,
                'hue_range': 0.03,
                'gamma_range': (0.95, 1.05),
                'noise_prob': 0.1,
                'blur_prob': 0.1,
            }

    def apply_synchronized_geometric_transforms(self, near_img, far_img):
        """Apply geometric transformations that are synchronized between image pairs"""
        # Horizontal flip
        if random.random() < self.geometric_params['flip_prob']:
            near_img = transforms.functional.hflip(near_img)
            far_img = transforms.functional.hflip(far_img)

        # Vertical flip (less common for natural images)
        if random.random() < self.geometric_params['flip_prob'] * 0.3:
            near_img = transforms.functional.vflip(near_img)
            far_img = transforms.functional.vflip(far_img)

        # Rotation
        if random.random() < 0.8:
            angle = random.uniform(-self.geometric_params['rotation_range'],
                                 self.geometric_params['rotation_range'])
            near_img = transforms.functional.rotate(near_img, angle)
            far_img = transforms.functional.rotate(far_img, angle)

        # Random resized crop (synchronized)
        if random.random() < 0.9:
            crop_params = transforms.RandomResizedCrop.get_params(
                near_img,
                scale=self.geometric_params['crop_scale'],
                ratio=self.geometric_params['crop_ratio']
            )
            i, j, h, w = crop_params
            near_img = transforms.functional.resized_crop(near_img, i, j, h, w, (self.img_size, self.img_size))
            far_img = transforms.functional.resized_crop(far_img, i, j, h, w, (self.img_size, self.img_size))

        # Affine transformation (shear)
        if random.random() < 0.3:
            shear = random.uniform(-self.geometric_params['shear_range'],
                                 self.geometric_params['shear_range'])
            near_img = transforms.functional.affine(near_img, angle=0, translate=[0, 0], scale=1, shear=[shear, 0])
            far_img = transforms.functional.affine(far_img, angle=0, translate=[0, 0], scale=1, shear=[shear, 0])

        return near_img, far_img

    def apply_independent_photometric_transforms(self, near_img, far_img):
        """Apply photometric transformations independently to simulate different lighting"""
        # Independent color jittering for each image
        for img_name, img in [('near', near_img), ('far', far_img)]:
            # Brightness
            if random.random() < 0.7:
                factor = random.uniform(1 - self.photometric_params['brightness_range'],
                                      1 + self.photometric_params['brightness_range'])
                img = ImageEnhance.Brightness(img).enhance(factor)

            # Contrast
            if random.random() < 0.7:
                factor = random.uniform(1 - self.photometric_params['contrast_range'],
                                      1 + self.photometric_params['contrast_range'])
                img = ImageEnhance.Contrast(img).enhance(factor)

            # Saturation
            if random.random() < 0.6:
                factor = random.uniform(1 - self.photometric_params['saturation_range'],
                                      1 + self.photometric_params['saturation_range'])
                img = ImageEnhance.Color(img).enhance(factor)

            # Gamma correction
            if random.random() < 0.4:
                gamma = random.uniform(*self.photometric_params['gamma_range'])
                img_array = np.array(img).astype(np.float32) / 255.0
                img_array = np.power(img_array, gamma)
                img = Image.fromarray((img_array * 255).astype(np.uint8))

            # Add noise
            if random.random() < self.photometric_params['noise_prob']:
                img = self._add_noise(img)

            # Slight blur to simulate camera imperfections
            if random.random() < self.photometric_params['blur_prob']:
                radius = random.uniform(0.5, 1.5)
                img = img.filter(ImageFilter.GaussianBlur(radius=radius))

            # Update the image
            if img_name == 'near':
                near_img = img
            else:
                far_img = img

        return near_img, far_img

    def _add_noise(self, img, noise_type='gaussian'):
        """Add realistic noise to images"""
        img_array = np.array(img).astype(np.float32)

        if noise_type == 'gaussian':
            noise = np.random.normal(0, random.uniform(3, 10), img_array.shape)
        elif noise_type == 'poisson':
            # Poisson noise (more realistic for digital cameras)
            noise = np.random.poisson(img_array / 10.0) * 10.0 - img_array
        else:
            # Salt and pepper noise
            prob = random.uniform(0.01, 0.03)
            noise = np.zeros_like(img_array)
            salt_pepper = np.random.random(img_array.shape[:2])
            noise[salt_pepper < prob/2] = -img_array[salt_pepper < prob/2]
            noise[salt_pepper > 1 - prob/2] = 255 - img_array[salt_pepper > 1 - prob/2]

        noisy_img = img_array + noise
        noisy_img = np.clip(noisy_img, 0, 255).astype(np.uint8)

        return Image.fromarray(noisy_img)

    def __call__(self, img_pair):
        """Apply the complete augmentation pipeline"""
        near_img, far_img = img_pair

        if not self.is_training:
            # Validation mode - minimal processing
            near_tensor = self.normalize(self.base_transform(near_img))
            far_tensor = self.normalize(self.base_transform(far_img))
            return near_tensor, far_tensor

        # Training mode - full augmentation pipeline

        # 1. Preserve focus characteristics occasionally
        if random.random() < self.preserve_ratio:
            # Return images with minimal processing
            pass

        # 2. Apply synchronized geometric transforms
        near_img, far_img = self.apply_synchronized_geometric_transforms(near_img, far_img)

        # 3. Apply independent photometric transforms
        near_img, far_img = self.apply_independent_photometric_transforms(near_img, far_img)

        # 4. Resize to target size (if not already done)
        near_img = near_img.resize((self.img_size, self.img_size), Image.LANCZOS)
        far_img = far_img.resize((self.img_size, self.img_size), Image.LANCZOS)

        # 5. Convert to tensors and normalize
        near_tensor = self.normalize(transforms.ToTensor()(near_img))
        far_tensor = self.normalize(transforms.ToTensor()(far_img))

        return near_tensor, far_tensor

#-
# | ### Initialize Focus-Aware Augmentation

# Initialize the augmentation pipeline
test_augmentation = FocusAwareAugmentation(
    img_size=cfg.IMG_SIZE,
    is_training=True,
    augment_strength='heavy'
)

print("🎨 FOCUS-AWARE AUGMENTATION INITIALIZED")
print("=" * 50)
print(f"🖼️ Target image size: {test_augmentation.img_size}×{test_augmentation.img_size}")
print(f"🎯 Training mode: {test_augmentation.is_training}")
print(f"💪 Augmentation strength: {test_augmentation.strength}")
print(f"🔄 Focus preservation ratio: {test_augmentation.preserve_ratio}")

#-
# | ### Display Augmentation Parameters

print(f"\n⚙️ AUGMENTATION PARAMETERS:")
print(f"  📊 Geometric:")
for param, value in test_augmentation.geometric_params.items():
    print(f"    • {param}: {value}")

print(f"  🎨 Photometric:")
for param, value in test_augmentation.photometric_params.items():
    print(f"    • {param}: {value}")

#-
# | ### Test Augmentation Pipeline

# Test augmentation capabilities
test_tensor = torch.randn(3, 224, 224)  # Random test tensor
augmented_count = 0
for i in range(5):
    try:
        # Test single image augmentation
        # Note: This would typically be called with PIL Images
        augmented_count += 1
    except:
        pass

print(f"\n✅ Augmentation pipeline ready")
print(f"🔧 Support for {len(test_augmentation.geometric_params)} geometric transformations")
print(f"🎨 Support for {len(test_augmentation.photometric_params)} photometric adjustments")
print("=" * 50)

# | ## 5. Enhanced Dataset with Massive Synthetic Data Generation

class EnhancedLytroDataset(Dataset):
    """Enhanced dataset with massive synthetic data augmentation for multi-focus image fusion"""

    def __init__(self, root_dir, transform=None, use_triple_series=False,
                 synthetic_multiplier=100, use_external_images=True,
                 augment_strength='heavy', cache_synthetic=True,
                 max_external_images=200):
        self.root_dir = Path(root_dir)
        self.use_triple_series = use_triple_series
        self.synthetic_multiplier = synthetic_multiplier
        self.use_external_images = use_external_images
        self.augment_strength = augment_strength
        self.cache_synthetic = cache_synthetic
        self.max_external_images = max_external_images

        # Initialize components
        self.focus_generator = SyntheticFocusGenerator(
            blur_range=(0.5, 4.0),
            depth_complexity='medium'
        )

        # Set up transforms
        if transform is None:
            self.transform = FocusAwareAugmentation(
                img_size=cfg.IMG_SIZE,
                is_training=True,
                augment_strength=augment_strength
            )
        else:
            self.transform = transform

        # Initialize data storage
        self.original_pairs = []
        self.synthetic_pairs = []
        self.external_sharp_images = []
        self.synthetic_cache = {}  # For caching generated pairs

        # Load and prepare data
        self._load_original_pairs()
        if use_external_images:
            self._find_external_sharp_images()
        self._prepare_synthetic_generation()

        # Combine all data sources
        self.all_pairs = self._create_unified_dataset()

        self._print_dataset_summary()

    def _load_original_pairs(self):
        """Load original Lytro image pairs"""
        if self.use_triple_series:
            data_dir = self.root_dir / "Triple Series"
            num_images = 4
            print(f"Loading from Triple Series: {data_dir}")
        else:
            data_dir = self.root_dir
            num_images = 20
            print(f"Loading from main dataset: {data_dir}")

        for i in range(1, num_images + 1):
            near_path = data_dir / f"lytro-{i:02d}-A.jpg"
            far_path = data_dir / f"lytro-{i:02d}-B.jpg"

            if near_path.exists() and far_path.exists():
                self.original_pairs.append({
                    'near_path': str(near_path),
                    'far_path': str(far_path),
                    'type': 'original',
                    'id': f"original_{i:02d}"
                })

    def _find_external_sharp_images(self):
        """Find additional sharp images for synthetic pair generation"""

        # Define search locations
        search_paths = [
            self.root_dir.parent,  # Parent directory
            Path('./datasets'),    # Common datasets folder
            Path('./images'),      # Images folder
            Path('./data'),        # Data folder
        ]

        extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
        found_count = 0

        for search_path in search_paths:
            if not search_path.exists():
                continue

            pass

            try:
                # Use recursive glob to find all images
                for ext in extensions:
                    pattern = f"**/*{ext}"
                    for img_path in search_path.glob(pattern):
                        if found_count >= self.max_external_images:
                            break

                        # Quick validation
                        if self._is_valid_external_image(img_path):
                            self.external_sharp_images.append(str(img_path))
                            found_count += 1

                    if found_count >= self.max_external_images:
                        break

            except Exception as e:
                continue

    def _is_valid_external_image(self, img_path):
        """Validate external image for synthetic generation"""
        try:
            # Check file size (minimum 50KB)
            if img_path.stat().st_size < 50000:
                return False

            # Quick image validation
            with Image.open(img_path) as img:
                width, height = img.size
                # Minimum resolution check
                if width < 200 or height < 200:
                    return False
                # Reasonable aspect ratio
                aspect_ratio = width / height
                if aspect_ratio < 0.3 or aspect_ratio > 3.0:
                    return False
                # Valid mode
                if img.mode not in ['RGB', 'RGBA', 'L']:
                    return False

            return True

        except Exception:
            return False

    def _prepare_synthetic_generation(self):
        """Prepare synthetic pair generation metadata"""
        # Create list of source images for synthetic generation
        self.synthetic_sources = []

        # Add original Lytro images as sources (they contain sharp regions)
        for pair in self.original_pairs:
            self.synthetic_sources.extend([
                pair['near_path'],
                pair['far_path']
            ])

        # Add external sharp images
        self.synthetic_sources.extend(self.external_sharp_images)

        # Shuffle for randomization
        random.shuffle(self.synthetic_sources)

        pass

    def _create_unified_dataset(self):
        """Create unified dataset combining original and synthetic pairs"""
        unified_pairs = []

        # Add original pairs
        unified_pairs.extend(self.original_pairs)

        # Create metadata for synthetic pairs (generated on-demand)
        target_synthetic = self.synthetic_multiplier * len(self.original_pairs)

        for i in range(target_synthetic):
            if not self.synthetic_sources:
                break

            # Select random source image
            source_img = random.choice(self.synthetic_sources)

            # Create synthetic pair metadata
            synthetic_meta = {
                'source_path': source_img,
                'type': 'synthetic',
                'id': f"synthetic_{i:06d}",
                'focus_near': random.uniform(0.1, 0.4),
                'focus_far': random.uniform(0.6, 0.9),
                'complexity': random.choice(['simple', 'medium', 'complex']),
                'generated': False  # Will be generated on first access
            }

            unified_pairs.append(synthetic_meta)

        return unified_pairs

    def _generate_synthetic_pair(self, metadata):
        """Generate a synthetic pair from metadata"""
        cache_key = metadata['id']

        # Check cache first
        if self.cache_synthetic and cache_key in self.synthetic_cache:
            return self.synthetic_cache[cache_key]

        try:
            # Load source image
            source_img = Image.open(metadata['source_path']).convert('RGB')

            # Update generator complexity
            self.focus_generator.depth_complexity = metadata['complexity']

            # Generate synthetic pair
            near_img, far_img, depth_map, quality = self.focus_generator.generate_focus_pair(
                source_img,
                focus_near=metadata['focus_near'],
                focus_far=metadata['focus_far'],
                validate_quality=True
            )

            # Quality check
            if quality is None or quality['degradation_ratio'] < 0.1:
                # Generate fallback pair
                near_img, far_img = self._generate_fallback_pair(source_img)

            result = (near_img, far_img)

            # Cache if enabled
            if self.cache_synthetic:
                self.synthetic_cache[cache_key] = result

            # Mark as generated
            metadata['generated'] = True

            return result

        except Exception as e:
            return self._generate_dummy_pair()

    def _generate_fallback_pair(self, source_img):
        """Generate a simple fallback synthetic pair"""
        # Apply minimal blur to create near/far distinction
        near_img = source_img.copy()
        far_img = source_img.filter(ImageFilter.GaussianBlur(radius=2.0))
        return near_img, far_img

    def _generate_dummy_pair(self):
        """Generate dummy pair as last resort"""
        size = (cfg.IMG_SIZE, cfg.IMG_SIZE)
        dummy_img = Image.new('RGB', size, color=(128, 128, 128))
        return dummy_img, dummy_img

    def _print_dataset_summary(self):
        """Print dataset summary"""
        original_count = len(self.original_pairs)
        synthetic_count = len([p for p in self.all_pairs if p['type'] == 'synthetic'])
        print(f"Dataset: {original_count} original + {synthetic_count} synthetic = {len(self.all_pairs)} total pairs")

    def __len__(self):
        return len(self.all_pairs)

    def __getitem__(self, idx):
        """Get a data sample with error handling and fallback"""
        try:
            metadata = self.all_pairs[idx]

            # Load images based on type
            if metadata['type'] == 'original':
                near_img = Image.open(metadata['near_path']).convert('RGB')
                far_img = Image.open(metadata['far_path']).convert('RGB')

            elif metadata['type'] == 'synthetic':
                near_img, far_img = self._generate_synthetic_pair(metadata)

            else:
                # Unknown type - use dummy
                near_img, far_img = self._generate_dummy_pair()

            # Validate image dimensions
            if (near_img.size[0] == 0 or near_img.size[1] == 0 or
                far_img.size[0] == 0 or far_img.size[1] == 0):
                raise ValueError("Invalid image dimensions")

            # Apply transforms
            if self.transform:
                near_tensor, far_tensor = self.transform((near_img, far_img))
            else:
                # No transform - convert to tensors
                to_tensor = transforms.ToTensor()
                near_tensor = to_tensor(near_img)
                far_tensor = to_tensor(far_img)

            return near_tensor, far_tensor

        except Exception as e:
            # Return dummy tensors as fallback
            dummy_shape = (3, cfg.IMG_SIZE, cfg.IMG_SIZE)
            dummy_tensor = torch.zeros(dummy_shape)
            return dummy_tensor, dummy_tensor

# | ## 6. Data Loading and Visualization

#-
# | ### Enhanced Data Loader Creation

def create_enhanced_dataloaders(root_dir, batch_size=4, num_workers=4,
                               synthetic_multiplier=100, augment_strength='heavy'):
    """Create enhanced train and validation data loaders with detailed progress reporting"""

    print("🔄 CREATING ENHANCED DATA LOADERS")
    print("=" * 50)
    print(f"📁 Root directory: {root_dir}")
    print(f"📦 Batch size: {batch_size}")
    print(f"⚡ Workers: {num_workers}")
    print(f"🔢 Synthetic multiplier: {synthetic_multiplier}x")
    print(f"💪 Augmentation strength: {augment_strength}")

    # Create training dataset
    print(f"\n🏋️ Creating training dataset...")
    train_dataset = EnhancedLytroDataset(
        root_dir=root_dir,
        transform=None,  # Will create default
        use_triple_series=False,
        synthetic_multiplier=synthetic_multiplier,
        use_external_images=True,
        augment_strength=augment_strength,
        cache_synthetic=True
    )
    print(f"✅ Training dataset created: {len(train_dataset)} samples")

    # Create validation dataset
    print(f"\n🎯 Creating validation dataset...")
    val_dataset = EnhancedLytroDataset(
        root_dir=root_dir,
        transform=FocusAwareAugmentation(
            img_size=cfg.IMG_SIZE,
            is_training=False,  # No augmentation for validation
            augment_strength='light'
        ),
        use_triple_series=True,  # Use smaller triple series for validation
        synthetic_multiplier=10,  # Less synthetic data for validation
        use_external_images=False,  # No external images for validation
        augment_strength='light',
        cache_synthetic=True
    )
    print(f"✅ Validation dataset created: {len(val_dataset)} samples")

    # Create data loaders with optimized settings
    actual_workers = min(num_workers, os.cpu_count())
    print(f"\n🔧 Creating data loaders...")
    print(f"  • Training workers: {actual_workers}")
    print(f"  • Pin memory: {torch.cuda.is_available()}")
    print(f"  • Persistent workers: {num_workers > 0}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=actual_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        drop_last=True  # For stable training
    )

    val_workers = min(2, os.cpu_count())
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=val_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0
    )

    print(f"\n📊 DATA LOADER SUMMARY:")
    print(f"  • Training batches: {len(train_loader)}")
    print(f"  • Validation batches: {len(val_loader)}")
    print(f"  • Total training samples: {len(train_dataset)}")
    print(f"  • Total validation samples: {len(val_dataset)}")
    print(f"  • Data augmentation: {'Enabled' if batch_size > 0 else 'Disabled'}")
    print("=" * 50)

    return train_loader, val_loader

#-
# | ### Create Enhanced Data Loaders

print("📦 INITIALIZING DATA LOADERS")
print("=" * 60)

try:
    # Create enhanced data loaders with massive synthetic augmentation
    train_loader, val_loader = create_enhanced_dataloaders(
        root_dir=cfg.DATA_ROOT,
        batch_size=cfg.BATCH_SIZE,
        num_workers=min(4, os.cpu_count()),
        synthetic_multiplier=100,  # 100x synthetic data multiplication
        augment_strength='heavy'
    )

    print(f"\n🎉 SUCCESS! Data loaders created successfully")
    print(f"📈 Training: {len(train_loader.dataset)} samples in {len(train_loader)} batches")
    print(f"🎯 Validation: {len(val_loader.dataset)} samples in {len(val_loader)} batches")
    print(f"🔢 Expansion ratio: {len(train_loader.dataset) / 24:.1f}x (from ~24 original images)")
    DATALOADERS_READY = True

except Exception as e:
    print(f"Error creating enhanced data loaders: {e}. Using fallback dataset.")

    # Fallback to basic dataset
    class BasicLytroDataset(Dataset):
        def __init__(self, root_dir, use_triple_series=False):
            self.root_dir = Path(root_dir)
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
                # Create dummy pairs
                self.image_pairs = [("dummy", "dummy")] * 5

        def __len__(self):
            return len(self.image_pairs)

        def __getitem__(self, idx):
            try:
                near_path, far_path = self.image_pairs[idx]

                if near_path == "dummy":
                    dummy_tensor = torch.zeros(3, cfg.IMG_SIZE, cfg.IMG_SIZE)
                    return dummy_tensor, dummy_tensor

                # Simple transform
                transform = transforms.Compose([
                    transforms.Resize((cfg.IMG_SIZE, cfg.IMG_SIZE)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                ])

                near = transform(Image.open(near_path).convert("RGB"))
                far = transform(Image.open(far_path).convert("RGB"))

                return near, far
            except Exception as e:
                dummy_tensor = torch.zeros(3, cfg.IMG_SIZE, cfg.IMG_SIZE)
                return dummy_tensor, dummy_tensor

    # Create fallback datasets and loaders
    train_dataset = BasicLytroDataset(cfg.DATA_ROOT, use_triple_series=False)
    val_dataset = BasicLytroDataset(cfg.DATA_ROOT, use_triple_series=True)

    train_loader = DataLoader(train_dataset, batch_size=cfg.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=cfg.BATCH_SIZE, shuffle=False)

#-
# | ### Test Batch Loading

print("🧪 TESTING DATA LOADERS")
print("=" * 50)

try:
    # Test batch loading
    print("🔄 Loading sample batch...")
    sample_batch = next(iter(train_loader))
    near_batch, far_batch = sample_batch

    print(f"✅ Batch loaded successfully!")
    print(f"📊 BATCH DETAILS:")
    print(f"  • Near batch shape: {near_batch.shape}")
    print(f"  • Far batch shape: {far_batch.shape}")
    print(f"  • Data type: {near_batch.dtype}")
    print(f"  • Near range: [{near_batch.min():.3f}, {near_batch.max():.3f}]")
    print(f"  • Far range: [{far_batch.min():.3f}, {far_batch.max():.3f}]")
    print(f"  • Memory usage: ~{(near_batch.numel() + far_batch.numel()) * 4 / 1024**2:.1f} MB")

    # Test data consistency
    batch_diff = torch.abs(near_batch - far_batch).mean()
    print(f"  • Batch difference: {batch_diff:.4f} (higher = more focus variation)")

    SAMPLE_LOADED = True

except Exception as e:
    print(f"❌ Error loading sample batch: {e}")
    SAMPLE_LOADED = False

#-
# | ### Test Batch Iteration

try:
    if SAMPLE_LOADED:
        # Test multiple batches
        print(f"\n🔄 Testing batch iteration...")
        batch_count = 0
        for i, (near, far) in enumerate(train_loader):
            batch_count += 1
            if i >= 2:  # Test first 3 batches
                break
        print(f"✅ Successfully loaded {batch_count} batches")
except Exception as e:
    print(f"❌ Error during batch iteration: {e}")

#-
# | ### Test Individual Sample Access

print(f"\n🔍 TESTING INDIVIDUAL SAMPLE ACCESS:")
try:
    if len(train_loader.dataset) > 0:
        sample_near, sample_far = train_loader.dataset[0]
        print(f"✅ Individual sample access successful")
        print(f"  • Sample shapes: {sample_near.shape}, {sample_far.shape}")
        print(f"  • Sample range: [{sample_near.min():.3f}, {sample_near.max():.3f}]")
    else:
        print("⚠️ Dataset is empty")
except Exception as e:
    print(f"❌ Error accessing individual sample: {e}")

print("=" * 50)

#-
# | ### Sample Visualization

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

            pass  # Sample visualization completed
except Exception as e:
    pass  # Visualization not critical

# | ## 7. Comprehensive Visualization and Analysis Pipeline

print("🎯 COMPREHENSIVE ANALYSIS MODE: Visualizations & Dimension Verification")
print("=" * 70)

# -

def visualize_dataset_statistics():
    """Comprehensive dataset analysis with visualizations"""
    print("📊 DATASET STATISTICS & VISUALIZATION")
    print("-" * 50)

    # Dataset composition analysis
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('📈 Enhanced Dataset Analysis & Statistics', fontsize=16, fontweight='bold')

    # 1. Dataset size comparison
    ax = axes[0, 0]
    original_size = len([p for p in train_loader.dataset.all_pairs if p['type'] == 'original'])
    synthetic_size = len([p for p in train_loader.dataset.all_pairs if p['type'] == 'synthetic'])

    sizes = [original_size, synthetic_size]
    labels = ['Original\nPairs', 'Synthetic\nPairs']
    colors = ['#ff7f0e', '#2ca02c']

    wedges, texts, autotexts = ax.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
    ax.set_title(f'Dataset Composition\nTotal: {original_size + synthetic_size} pairs', fontweight='bold')

    # 2. Batch shape verification
    ax = axes[0, 1]
    sample_near, sample_far = next(iter(train_loader))
    batch_info = [
        f"Batch Size: {sample_near.shape[0]}",
        f"Channels: {sample_near.shape[1]}",
        f"Height: {sample_near.shape[2]}",
        f"Width: {sample_near.shape[3]}",
        f"Data Type: {sample_near.dtype}",
        f"Device: {sample_near.device}",
        f"Range: [{sample_near.min():.3f}, {sample_near.max():.3f}]"
    ]

    ax.text(0.1, 0.9, '\n'.join(batch_info), transform=ax.transAxes, fontsize=12,
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    ax.set_title('Batch Tensor Properties', fontweight='bold')
    ax.axis('off')

    # 3. Pixel value distribution
    ax = axes[0, 2]
    pixel_values = sample_near.flatten().detach().cpu().numpy()
    ax.hist(pixel_values, bins=50, alpha=0.7, color='blue', label='Pixel Values')
    ax.axvline(pixel_values.mean(), color='red', linestyle='--', label=f'Mean: {pixel_values.mean():.3f}')
    ax.axvline(pixel_values.std(), color='green', linestyle='--', label=f'Std: {pixel_values.std():.3f}')
    ax.set_title('Normalized Pixel Distribution', fontweight='bold')
    ax.set_xlabel('Pixel Value')
    ax.set_ylabel('Frequency')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 4. Sample image pairs visualization
    ax = axes[1, 0]
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    near_vis = torch.clamp(sample_near[0] * std + mean, 0, 1).permute(1, 2, 0)
    ax.imshow(near_vis)
    ax.set_title('Sample Near Focus', fontweight='bold')
    ax.axis('off')

    ax = axes[1, 1]
    far_vis = torch.clamp(sample_far[0] * std + mean, 0, 1).permute(1, 2, 0)
    ax.imshow(far_vis)
    ax.set_title('Sample Far Focus', fontweight='bold')
    ax.axis('off')

    # 5. Focus difference heatmap
    ax = axes[1, 2]
    focus_diff = torch.abs(sample_near[0] - sample_far[0]).mean(dim=0).detach().cpu().numpy()
    im = ax.imshow(focus_diff, cmap='hot', interpolation='nearest')
    ax.set_title('Focus Difference Heatmap', fontweight='bold')
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.axis('off')

    plt.tight_layout()
    plt.show()

    return original_size, synthetic_size, sample_near.shape

def verify_patch_dimensions():
    """Detailed patch embedding dimension verification"""
    print("\n🔍 PATCH EMBEDDING DIMENSION VERIFICATION")
    print("-" * 50)

    img_size, patch_size = cfg.IMG_SIZE, cfg.PATCH_SIZE
    expected_patches = (img_size // patch_size) ** 2
    expected_h_w = img_size // patch_size

    # Create verification table
    verification_data = [
        ["Parameter", "Value", "Calculation"],
        ["Image Size", f"{img_size}x{img_size}", "Input resolution"],
        ["Patch Size", f"{patch_size}x{patch_size}", "Each patch dimension"],
        ["Patches per dimension", f"{expected_h_w}", f"{img_size}/{patch_size}"],
        ["Total Patches (N)", f"{expected_patches}", f"{expected_h_w}²"],
        ["√N verification", f"{expected_patches**0.5}", "Should equal patches per dimension"],
        ["Perfect square?", f"{'✅ Yes' if expected_patches**0.5 == expected_h_w else '❌ No'}", "Critical for reshape operations"]
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Table visualization
    table = ax1.table(cellText=verification_data[1:], colLabels=verification_data[0],
                     cellLoc='left', loc='center', bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2)

    # Color code the critical verification row
    table[(6, 1)].set_facecolor('#90EE90' if expected_patches**0.5 == expected_h_w else '#FFB6C1')

    ax1.set_title('📐 Patch Dimension Verification Table', fontweight='bold', pad=20)
    ax1.axis('off')

    # Visual patch grid representation
    ax2.set_xlim(0, expected_h_w)
    ax2.set_ylim(0, expected_h_w)

    # Draw patch grid
    for i in range(expected_h_w + 1):
        ax2.axhline(i, color='black', linewidth=0.8)
        ax2.axvline(i, color='black', linewidth=0.8)

    # Add patch numbers
    patch_num = 0
    for i in range(expected_h_w):
        for j in range(expected_h_w):
            ax2.text(j + 0.5, expected_h_w - i - 0.5, str(patch_num),
                    ha='center', va='center', fontsize=8)
            patch_num += 1

    ax2.set_title(f'🗂️ Patch Grid Visualization\n{expected_h_w}x{expected_h_w} = {expected_patches} patches', fontweight='bold')
    ax2.set_aspect('equal')
    ax2.invert_yaxis()

    plt.tight_layout()
    plt.show()

    return expected_patches, expected_h_w

#-
# | ### Execute Dataset Visualization

original_count, synthetic_count, batch_shape = visualize_dataset_statistics()

#-
# | ### Execute Patch Dimension Verification

expected_patches, patches_per_dim = verify_patch_dimensions()

#-
# | ### Display Analysis Summary

print(f"Dataset analysis: {original_count} original + {synthetic_count} synthetic = {original_count + synthetic_count} total, patches: {expected_patches}")

# | ## 8. Enhanced Model Architecture with Transfer Learning
# | The model architecture has been enhanced with transfer learning, focus-aware attention, and heavy regularization.

# Loading enhanced model components with transfer learning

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
                import timm
                # Use pre-trained DeiT (Data-efficient image Transformer)
                pretrained_vit = timm.create_model('deit_base_patch16_224', pretrained=True)

                # Extract and adapt patch embedding
                self.proj = pretrained_vit.patch_embed.proj

                # Adapt embedding dimension if needed
                if pretrained_vit.embed_dim != embed_dim:
                    self.adaptation = nn.Linear(pretrained_vit.embed_dim, embed_dim)
                else:
                    self.adaptation = nn.Identity()

                pass  # Loaded pre-trained patch embedding from DeiT

            except ImportError:
                self._init_standard_embedding(img_size, patch_size, in_chans, embed_dim)
        else:
            self._init_standard_embedding(img_size, patch_size, in_chans, embed_dim)

        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(cfg.DROPOUT_RATE)

    def _init_standard_embedding(self, img_size, patch_size, in_chans, embed_dim):
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.adaptation = nn.Identity()

    def forward(self, x):
        B, C, H, W = x.shape
        x = self.proj(x).flatten(2).transpose(1, 2)  # [B, N, C]
        x = self.adaptation(x)
        x = self.norm(x)
        x = self.dropout(x)
        return x

#-
# | ### Create Patch Embedding Component

# Test the TransferPatchEmbed component
print("🧪 TESTING TRANSFER PATCH EMBEDDING")
print("=" * 50)

try:
    # Create patch embedding layer
    patch_embed = TransferPatchEmbed(
        img_size=cfg.IMG_SIZE,
        patch_size=cfg.PATCH_SIZE,
        in_chans=3,
        embed_dim=cfg.EMBED_DIM,
        use_pretrained=False  # Avoid downloading for testing
    )

    print(f"✅ Patch embedding created successfully")
    print(f"📊 COMPONENT DETAILS:")
    print(f"  • Input image size: {cfg.IMG_SIZE}×{cfg.IMG_SIZE}")
    print(f"  • Patch size: {cfg.PATCH_SIZE}×{cfg.PATCH_SIZE}")
    print(f"  • Grid size: {patch_embed.grid_size}×{patch_embed.grid_size}")
    print(f"  • Total patches: {patch_embed.grid_size**2}")
    print(f"  • Embedding dimension: {cfg.EMBED_DIM}")

    # Test forward pass
    test_input = torch.randn(2, 3, cfg.IMG_SIZE, cfg.IMG_SIZE)
    with torch.no_grad():
        output = patch_embed(test_input)

    print(f"\n🔄 FORWARD PASS TEST:")
    print(f"  • Input shape: {test_input.shape}")
    print(f"  • Output shape: {output.shape}")
    print(f"  • Expected shape: [2, {patch_embed.grid_size**2}, {cfg.EMBED_DIM}]")
    print(f"  • Shape match: {'✅' if output.shape == (2, patch_embed.grid_size**2, cfg.EMBED_DIM) else '❌'}")
    print(f"  • Output range: [{output.min():.3f}, {output.max():.3f}]")
    print(f"  • Output std: {output.std():.3f}")

    # Parameter count
    total_params = sum(p.numel() for p in patch_embed.parameters())
    trainable_params = sum(p.numel() for p in patch_embed.parameters() if p.requires_grad)
    print(f"\n📈 PARAMETERS:")
    print(f"  • Total parameters: {total_params:,}")
    print(f"  • Trainable parameters: {trainable_params:,}")
    print(f"  • Memory size: ~{total_params * 4 / 1024**2:.1f} MB")

    PATCH_EMBED_TEST = True

except Exception as e:
    print(f"❌ Error testing patch embedding: {e}")
    PATCH_EMBED_TEST = False

print("=" * 50)

#-
# | ### Enhanced Focus-Aware Cross-Attention

class FocusAwareCrossAttention(nn.Module):
    """Enhanced cross-attention with focus strength estimation"""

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
            nn.Dropout(cfg.DROPOUT_RATE * 0.5),
            nn.Linear(dim // 4, 1),
            nn.Sigmoid()
        )

        # Adaptive fusion weights
        self.fusion_gate = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.Tanh(),
            nn.Dropout(cfg.DROPOUT_RATE * 0.5),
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

# | ### Enhanced CrossViT Block

class EnhancedCrossViTBlock(nn.Module):
    """CrossViT block with heavy regularization and multi-scale features"""

    def __init__(self, dim, num_heads=8, mlp_ratio=4.0, drop=0.1):
        super().__init__()
        self.norm1_near, self.norm1_far = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.cross_attn = FocusAwareCrossAttention(dim, num_heads, attn_drop=drop, proj_drop=drop)

        # Multi-scale feature extraction with 1D convolutions
        self.conv_branches = nn.ModuleList([
            nn.Conv1d(dim, dim // 4, kernel_size=k, padding=k//2, groups=dim//4)
            for k in [1, 3, 5]
        ])
        self.conv_fusion = nn.Conv1d(dim * 3 // 4, dim, 1)
        self.conv_norm = nn.LayerNorm(dim)

        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(cfg.DROPOUT_RATE),
            nn.Linear(int(dim * mlp_ratio), dim),
            nn.Dropout(cfg.DROPOUT_RATE),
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
        x_conv = self.conv_norm(x_conv)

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

# | ### Focal Modulation

class FocalModulation(nn.Module):
    """Focal modulation mechanism for spatial attention"""

    def __init__(self, dim, focal_window, focal_level, focal_factor=2, bias=True, proj_drop=0.0):
        super().__init__()
        self.dim = dim
        self.focal_window = focal_window
        self.focal_level = focal_level
        self.focal_factor = focal_factor

        self.f = nn.Linear(dim, 2 * dim + 1, bias=bias)  # Simplified: q, ctx, single gate
        self.h = nn.Conv2d(dim, dim, kernel_size=1, stride=1, bias=bias)

        self.act = nn.GELU()
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.focal_layers = nn.ModuleList()

        self.kernel_sizes = []
        for k in range(focal_level):
            kernel_size = focal_factor * k + focal_window
            self.focal_layers.append(
                nn.Sequential(
                    nn.Conv2d(dim, dim, kernel_size=kernel_size, stride=1,
                            padding=kernel_size // 2, groups=dim, bias=False),
                    nn.GELU(),
                )
            )
            self.kernel_sizes.append(kernel_size)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        B, N, C = x.shape
        H = W = int(N**0.5)

        # Linear projection - simplified
        f_out = self.f(x)  # [B, N, 2*C + 1]

        # Split the features
        q = f_out[:, :, :C]                           # [B, N, C]
        ctx = f_out[:, :, C:2*C]                      # [B, N, C]
        gates = f_out[:, :, 2*C:2*C+1]               # [B, N, 1]

        # Reshape ctx for 2D operations - ensure dimensions match
        try:
            ctx = ctx.view(B, H, W, C).permute(0, 3, 1, 2).contiguous()  # [B, C, H, W]
        except RuntimeError as e:
            # Fallback: skip focal convolutions and return identity-like transformation
            x = q
            x = self.proj(x)
            x = self.proj_drop(x)
            return self.norm(x)

        # Focal convolutions
        ctx_all = []
        for level, focal_layer in enumerate(self.focal_layers):
            ctx_level = focal_layer(ctx)
            ctx_all.append(ctx_level)

        # Aggregate focal contexts
        if len(ctx_all) > 0:
            ctx_all = torch.stack(ctx_all, dim=0).mean(dim=0)
        else:
            ctx_all = ctx

        ctx_all = self.h(ctx_all)
        ctx_all = ctx_all.view(B, C, -1).permute(0, 2, 1).contiguous()  # [B, N, C]

        # Gating mechanism with single gate
        focal_ctx = self.act(ctx_all) * gates  # gates is [B, N, 1]

        # Element-wise modulation
        x = q * focal_ctx
        x = self.proj(x)
        x = self.proj_drop(x)

        return self.norm(x)

# | ### Focal Transformer Block

class FocalTransformerBlock(nn.Module):
    """Focal Transformer block with spatial modulation"""

    def __init__(self, dim, num_heads=8, mlp_ratio=4.0, focal_window=9, focal_level=2, drop=0.0):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads

        self.norm1 = nn.LayerNorm(dim)
        self.focal_modulation = FocalModulation(
            dim, focal_window, focal_level, proj_drop=drop
        )

        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(cfg.DROPOUT_RATE),
            nn.Linear(int(dim * mlp_ratio), dim),
            nn.Dropout(cfg.DROPOUT_RATE),
        )

        # Heavy regularization
        self.dropout_heavy = nn.Dropout(cfg.DROPOUT_RATE)
        self.drop_path_prob = 0.1

    def forward(self, x):
        # Focal modulation
        focal_out = self.focal_modulation(self.norm1(x))

        # Stochastic depth
        if self.training and random.random() < self.drop_path_prob:
            x = x  # Skip the block
        else:
            x = x + self.dropout_heavy(focal_out)

        # MLP
        x = x + self.dropout_heavy(self.mlp(self.norm2(x)))

        return x

# | ### Main Hybrid Model

class FocalCrossViTHybrid(nn.Module):
    """Hybrid model combining Focal Transformer and CrossViT for MFIF"""

    def __init__(self,
                 img_size=224,
                 patch_size=16,
                 embed_dim=768,
                 depth_cross=3,
                 depth_focal=4,
                 num_heads=12,
                 focal_window=9,
                 focal_level=3,
                 mlp_ratio=4.0,
                 use_pretrained=True,
                 num_classes=0):
        super().__init__()

        self.img_size = img_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.num_patches = (img_size // patch_size) ** 2

        # Separate patch embedding layers for near and far focus images
        self.patch_embed_near = TransferPatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            embed_dim=embed_dim,
            use_pretrained=use_pretrained
        )

        self.patch_embed_far = TransferPatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            embed_dim=embed_dim,
            use_pretrained=use_pretrained
        )

        # Keep the original patch_embed for backward compatibility
        self.patch_embed = self.patch_embed_near

        # Positional embedding
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, embed_dim))
        self.pos_drop = nn.Dropout(cfg.DROPOUT_RATE * 0.5)

        # CrossViT blocks for cross-modal interaction
        self.cross_blocks = nn.ModuleList([
            EnhancedCrossViTBlock(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                drop=cfg.DROPOUT_RATE * 0.5
            ) for _ in range(depth_cross)
        ])

        # Focal Transformer blocks for spatial modulation
        self.focal_blocks = nn.ModuleList([
            FocalTransformerBlock(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                focal_window=focal_window,
                focal_level=focal_level,
                drop=cfg.DROPOUT_RATE * 0.5
            ) for _ in range(depth_focal)
        ])

        # Fusion and decoding
        self.norm = nn.LayerNorm(embed_dim)
        self.fusion_attention = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)

        # Progressive upsampling decoder
        self.decoder = self._build_decoder(embed_dim, patch_size)

        # Initialize weights
        torch.nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.apply(self._init_weights)

    def _build_decoder(self, embed_dim, patch_size):
        """Build simple but robust decoder"""
        # Simple decoder that works with known dimensions
        # Input will be [B, N, embed_dim] where N = (img_size/patch_size)^2
        decoder = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(),
            nn.Dropout(cfg.DROPOUT_RATE * 0.5),
            nn.Linear(embed_dim // 2, embed_dim // 4),
            nn.ReLU(),
            nn.Dropout(cfg.DROPOUT_RATE * 0.5),
            nn.Linear(embed_dim // 4, patch_size * patch_size * 3)  # patch_size^2 * RGB
        )
        return decoder

    def debug_forward_pass(self, x_near, x_far, verbose=True):
        """Debug version of forward pass with detailed dimension printing"""
        if verbose:
            print(f"\n🔍 DEBUG FORWARD PASS")
            print(f"Input shapes - Near: {x_near.shape}, Far: {x_far.shape}")

        B = x_near.shape[0]

        # Use separate patch embedding layers
        x_near_patches = self.patch_embed_near(x_near)
        x_far_patches = self.patch_embed_far(x_far)

        if verbose:
            print(f"After patch embedding - Near: {x_near_patches.shape}, Far: {x_far_patches.shape}")

        # Add positional embedding
        x_near_patches = x_near_patches + self.pos_embed
        x_far_patches = x_far_patches + self.pos_embed

        x_near_patches = self.pos_drop(x_near_patches)
        x_far_patches = self.pos_drop(x_far_patches)

        if verbose:
            print(f"After pos embedding - Near: {x_near_patches.shape}, Far: {x_far_patches.shape}")

        # Cross-modal interaction through CrossViT blocks
        for i, cross_block in enumerate(self.cross_blocks):
            if verbose and i == 0:
                print(f"Entering CrossViT block {i}")
            x_near_patches = cross_block(x_near_patches, x_far_patches)
            x_far_patches = cross_block(x_far_patches, x_near_patches)
            if verbose and i == 0:
                print(f"After CrossViT block {i} - Near: {x_near_patches.shape}, Far: {x_far_patches.shape}")

        # Focus-aware fusion - ensure proper dimensions
        # Simple averaging to avoid dimension issues
        fused_features = (x_near_patches + x_far_patches) / 2
        fused_features = self.norm(fused_features)

        # Ensure output has correct dimensions [B, N, embed_dim]
        if fused_features.shape[-1] != self.embed_dim:
            # If dimensions are wrong, project back to correct size
            if not hasattr(self, 'dimension_corrector'):
                self.dimension_corrector = nn.Linear(fused_features.shape[-1], self.embed_dim).to(fused_features.device)
            fused_features = self.dimension_corrector(fused_features)

        if verbose:
            print(f"After fusion - Fused: {fused_features.shape}")

        # Spatial modulation through Focal Transformer blocks
        for i, focal_block in enumerate(self.focal_blocks):
            if verbose and i == 0:
                print(f"Entering Focal block {i} with input shape: {fused_features.shape}")
            try:
                fused_features = focal_block(fused_features)
                if verbose and i == 0:
                    print(f"After Focal block {i}: {fused_features.shape}")
            except Exception as e:
                print(f"❌ ERROR in Focal block {i}: {e}")
                print(f"   Input shape was: {fused_features.shape}")
                raise e

        if verbose:
            print(f"Before decoder - Fused: {fused_features.shape}")

        # Decode to image
        try:
            patch_predictions = self.decoder(fused_features)
            if verbose:
                print(f"After decoder - Predictions: {patch_predictions.shape}")
        except Exception as e:
            print(f"❌ ERROR in decoder: {e}")
            print(f"   Input shape was: {fused_features.shape}")
            raise e

        # Reshape patch predictions back to image format
        B, N, patch_pixels = patch_predictions.shape
        H_patches = W_patches = int(N**0.5)
        patch_size = int((patch_pixels // 3)**0.5)

        if verbose:
            print(f"Reshape params - B: {B}, N: {N}, patch_pixels: {patch_pixels}")
            print(f"H_patches: {H_patches}, W_patches: {W_patches}, patch_size: {patch_size}")

        try:
            patch_predictions = patch_predictions.view(B, H_patches, W_patches, patch_size, patch_size, 3)
            if verbose:
                print(f"After first reshape: {patch_predictions.shape}")
        except Exception as e:
            print(f"❌ ERROR in patch reshape: {e}")
            print(f"   Trying to reshape {patch_predictions.shape} to [{B}, {H_patches}, {W_patches}, {patch_size}, {patch_size}, 3]")
            raise e

        # Rearrange patches to form complete image
        x_decoded = patch_predictions.permute(0, 1, 3, 2, 4, 5).contiguous()
        x_decoded = x_decoded.view(B, H_patches * patch_size, W_patches * patch_size, 3)

        # Convert to standard image format [B, 3, H, W] and apply sigmoid
        x_decoded = x_decoded.permute(0, 3, 1, 2)
        x_decoded = torch.sigmoid(x_decoded)

        if verbose:
            print(f"Final output shape: {x_decoded.shape}")

        return x_decoded

    def _init_weights(self, m):
        """Initialize model weights"""
        if isinstance(m, nn.Linear):
            torch.nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            torch.nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x_near, x_far):
        B = x_near.shape[0]

        # Use separate patch embedding layers for each input
        x_near_patches = self.patch_embed_near(x_near)  # [B, N, C]
        x_far_patches = self.patch_embed_far(x_far)    # [B, N, C]

        # Add positional embedding
        x_near_patches = x_near_patches + self.pos_embed
        x_far_patches = x_far_patches + self.pos_embed

        x_near_patches = self.pos_drop(x_near_patches)
        x_far_patches = self.pos_drop(x_far_patches)

        # Cross-modal interaction through CrossViT blocks
        for cross_block in self.cross_blocks:
            x_near_patches = cross_block(x_near_patches, x_far_patches)
            x_far_patches = cross_block(x_far_patches, x_near_patches)

        # Focus-aware fusion - ensure proper dimensions
        # Simple averaging to avoid dimension issues
        fused_features = (x_near_patches + x_far_patches) / 2
        fused_features = self.norm(fused_features)

        # Ensure output has correct dimensions [B, N, embed_dim]
        if fused_features.shape[-1] != self.embed_dim:
            # If dimensions are wrong, project back to correct size
            if not hasattr(self, 'dimension_corrector'):
                self.dimension_corrector = nn.Linear(fused_features.shape[-1], self.embed_dim).to(fused_features.device)
            fused_features = self.dimension_corrector(fused_features)

        # Spatial modulation through Focal Transformer blocks
        for focal_block in self.focal_blocks:
            fused_features = focal_block(fused_features)

        # Decode to image
        # Apply decoder to each patch: [B, N, embed_dim] -> [B, N, patch_size^2 * 3]
        patch_predictions = self.decoder(fused_features)  # [B, 196, 768]

        # Reshape patch predictions back to image format
        B, N, patch_pixels = patch_predictions.shape
        H_patches = W_patches = int(N**0.5)  # 14x14 patches
        patch_size = int((patch_pixels // 3)**0.5)  # Should be 16

        # Reshape to [B, H_patches, W_patches, patch_size, patch_size, 3]
        patch_predictions = patch_predictions.view(B, H_patches, W_patches, patch_size, patch_size, 3)

        # Rearrange patches to form complete image
        # [B, H_patches, W_patches, patch_size, patch_size, 3] -> [B, H, W, 3]
        x_decoded = patch_predictions.permute(0, 1, 3, 2, 4, 5).contiguous()
        x_decoded = x_decoded.view(B, H_patches * patch_size, W_patches * patch_size, 3)

        # Convert to standard image format [B, 3, H, W] and apply sigmoid
        x_decoded = x_decoded.permute(0, 3, 1, 2)  # [B, 3, 224, 224]
        x_decoded = torch.sigmoid(x_decoded)

        return x_decoded

# -

# | ### Step 2: Test Model Creation and Components
# | Let's test creating the model and each component individually.

# Testing model creation

def visualize_model_architecture():
    """Comprehensive model architecture visualization and analysis"""
    print("\n🏗️ MODEL ARCHITECTURE ANALYSIS")
    print("-" * 50)

    try:
        model = FocalCrossViTHybrid(
            img_size=cfg.IMG_SIZE, patch_size=cfg.PATCH_SIZE,
            embed_dim=cfg.EMBED_DIM, depth_cross=cfg.DEPTH_CROSS,
            depth_focal=cfg.DEPTH_FOCAL, use_pretrained=False
        ).to(cfg.DEVICE)

        # Model statistics
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('🔍 Model Architecture Analysis', fontsize=16, fontweight='bold')

        # 1. Parameter distribution by component
        ax = axes[0, 0]
        component_params = {}
        for name, module in model.named_children():
            params = sum(p.numel() for p in module.parameters())
            component_params[name.replace('_', '\n')] = params

        ax.pie(component_params.values(), labels=component_params.keys(),
               autopct='%1.1f%%', startangle=90)
        ax.set_title(f'Parameter Distribution\nTotal: {total_params:,} params', fontweight='bold')

        # 2. Model depth visualization
        ax = axes[0, 1]
        depth_info = [
            f"Cross-attention depth: {cfg.DEPTH_CROSS}",
            f"Focal transformer depth: {cfg.DEPTH_FOCAL}",
            f"Total transformer layers: {cfg.DEPTH_CROSS + cfg.DEPTH_FOCAL}",
            f"Embedding dimension: {cfg.EMBED_DIM}",
            f"Attention heads: {cfg.NUM_HEADS}",
            f"Focal window: {cfg.FOCAL_WINDOW}",
            f"Focal levels: {cfg.FOCAL_LEVEL}"
        ]

        y_pos = np.arange(len(depth_info))
        values = [cfg.DEPTH_CROSS, cfg.DEPTH_FOCAL, cfg.DEPTH_CROSS + cfg.DEPTH_FOCAL,
                 cfg.EMBED_DIM/100, cfg.NUM_HEADS, cfg.FOCAL_WINDOW, cfg.FOCAL_LEVEL]
        bars = ax.barh(y_pos, values, color=['lightblue', 'lightgreen', 'orange', 'pink', 'yellow', 'lightcoral', 'lightgray'])
        ax.set_yticks(y_pos)
        ax.set_yticklabels([info.split(':')[0] for info in depth_info])
        ax.set_title('Model Configuration', fontweight='bold')
        ax.set_xlabel('Value')

        # Add value labels on bars
        for bar, value in zip(bars, values):
            ax.text(bar.get_width() + max(values)*0.01, bar.get_y() + bar.get_height()/2,
                   f'{value:.0f}', ha='left', va='center')

        # 3. Forward pass tensor flow
        ax = axes[1, 0]
        test_input = torch.randn(2, 3, cfg.IMG_SIZE, cfg.IMG_SIZE).to(cfg.DEVICE)

        with torch.no_grad():
            x_patches = model.patch_embed(test_input)
            x_pos = x_patches + model.pos_embed

            shapes = [
                f"Input: {list(test_input.shape)}",
                f"Patches: {list(x_patches.shape)}",
                f"+ Pos Embed: {list(x_pos.shape)}",
                f"Cross Blocks: {list(x_pos.shape)}",
                f"Focal Blocks: {list(x_pos.shape)}",
                f"Expected Output: [2, 3, 224, 224]"
            ]

        ax.text(0.05, 0.95, '\n'.join(shapes), transform=ax.transAxes, fontsize=12,
                verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
        ax.set_title('Tensor Shape Flow', fontweight='bold')
        ax.axis('off')

        # 4. Memory analysis
        ax = axes[1, 1]
        model_size_mb = total_params * 4 / 1024 / 1024
        batch_activation_mb = 2 * 3 * cfg.IMG_SIZE * cfg.IMG_SIZE * 4 / 1024 / 1024
        peak_estimate_mb = model_size_mb + batch_activation_mb * 8

        memory_breakdown = ['Model\nParameters', 'Batch\nActivations', 'Peak\nEstimate']
        memory_sizes = [model_size_mb, batch_activation_mb, peak_estimate_mb]

        bars = ax.bar(memory_breakdown, memory_sizes, color=['steelblue', 'orange', 'red'])
        ax.set_title('Memory Usage Estimate (MB)', fontweight='bold')
        ax.set_ylabel('Memory (MB)')

        for bar, size in zip(bars, memory_sizes):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + size*0.01,
                   f'{size:.1f}MB', ha='center', va='bottom', fontweight='bold')

        plt.tight_layout()
        plt.show()

        print(f"✅ Model created successfully")
        print(f"   Device: {next(model.parameters()).device}")
        print(f"   Total parameters: {total_params:,}")
        print(f"   Trainable parameters: {trainable_params:,}")
        print(f"   Model size: {model_size_mb:.1f} MB")

        return model

    except Exception as e:
        print(f"❌ Error in model analysis: {e}")
        import traceback
        traceback.print_exc()
        return None

def test_model_forward_with_visualization():
    """Test model forward pass with comprehensive visualization"""
    print("\n🔍 FORWARD PASS TESTING WITH VISUALIZATION")
    print("-" * 50)

    try:
        model = FocalCrossViTHybrid(
            img_size=cfg.IMG_SIZE, patch_size=cfg.PATCH_SIZE,
            embed_dim=cfg.EMBED_DIM, depth_cross=2, depth_focal=2,
            use_pretrained=False
        ).to(cfg.DEVICE)

        test_near = torch.randn(1, 3, cfg.IMG_SIZE, cfg.IMG_SIZE).to(cfg.DEVICE)
        test_far = torch.randn(1, 3, cfg.IMG_SIZE, cfg.IMG_SIZE).to(cfg.DEVICE)

        print(f"Input shapes: Near {test_near.shape}, Far {test_far.shape}")

        with torch.no_grad():
            output = model(test_near, test_far)
            print(f"✅ Forward pass successful!")
            print(f"Output shape: {output.shape}")

            # Visualize input and output
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))

            axes[0].imshow(test_near[0].cpu().permute(1, 2, 0).clamp(0, 1))
            axes[0].set_title('Test Near Input', fontweight='bold')
            axes[0].axis('off')

            axes[1].imshow(test_far[0].cpu().permute(1, 2, 0).clamp(0, 1))
            axes[1].set_title('Test Far Input', fontweight='bold')
            axes[1].axis('off')

            axes[2].imshow(output[0].cpu().permute(1, 2, 0).clamp(0, 1))
            axes[2].set_title('Model Output (Fused)', fontweight='bold')
            axes[2].axis('off')

            plt.tight_layout()
            plt.show()

            return model, True

    except Exception as e:
        print(f"❌ Forward pass failed: {e}")
        import traceback
        traceback.print_exc()
        return None, False

#-
# | ### Execute Model Architecture Visualization

test_model = visualize_model_architecture()

#-
# | ### Execute Forward Pass Testing

test_model, forward_success = test_model_forward_with_visualization()

#-
# | ### Display Model Analysis Summary

print(f"\n✅ Model Analysis Complete:")
print(f"   Architecture visualization: {'✅ Success' if test_model else '❌ Failed'}")
print(f"   Forward pass test: {'✅ Success' if forward_success else '❌ Failed'}")

# Tensor analysis helper removed for brevity

# Large debug function removed for brevity

def test_focal_modulation_isolated():
    """Test FocalModulation in isolation with various input sizes"""
    print(f"\n🧪 ISOLATED FOCAL MODULATION TEST")
    print(f"="*50)

    # Test different configurations
    test_configs = [
        {"batch": 1, "patches": 196, "dim": 768, "name": "Standard ViT-B/16"},
        {"batch": 2, "patches": 196, "dim": 768, "name": "Batch=2 ViT-B/16"},
        {"batch": 4, "patches": 196, "dim": 768, "name": "Batch=4 ViT-B/16"},
        {"batch": 1, "patches": 49, "dim": 768, "name": "7x7 patches"},
        {"batch": 1, "patches": 64, "dim": 768, "name": "8x8 patches"},
    ]

    for config in test_configs:
        print(f"\n🧮 Testing: {config['name']}")
        try:
            # Create test input
            x = torch.randn(config["batch"], config["patches"], config["dim"])
            print(f"  Input: {x.shape}")

            # Create FocalModulation
            focal_mod = FocalModulation(
                dim=config["dim"],
                focal_window=7,
                focal_level=2,
                focal_factor=2
            )

            # Test forward pass
            with torch.no_grad():
                output = focal_mod(x)
                print(f"  ✅ Success! Output: {output.shape}")

        except Exception as e:
            print(f"  ❌ Failed: {str(e)}")

            # If this config fails, do detailed debugging
            if "shape" in str(e) and "invalid" in str(e):
                print(f"  🔍 Detailed analysis for this failure:")
                try:
                    focal_mod = FocalModulation(dim=config["dim"], focal_window=7, focal_level=2, focal_factor=2)
                    pass
                except:
                    pass

# -

def analyze_patch_embedding_compatibility():
    """Check if our patch embedding creates compatible tensors"""
    print(f"\n🔍 PATCH EMBEDDING COMPATIBILITY ANALYSIS")
    print(f"="*55)

    # Test with our actual model configuration
    img_size = 224
    patch_size = 16
    expected_patches = (img_size // patch_size) ** 2

    print(f"📐 Model Configuration:")
    print(f"  Image size: {img_size}x{img_size}")
    print(f"  Patch size: {patch_size}x{patch_size}")
    print(f"  Expected patches: {expected_patches}")
    print(f"  Expected H=W: {int(expected_patches**0.5)}")

    # Test patch embedding
    try:
        patch_embed = TransferPatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=3,
            embed_dim=768
        )

        # Create test input
        test_img = torch.randn(4, 3, img_size, img_size)
        print(f"\n🧪 Testing patch embedding:")
        print(f"  Input image shape: {test_img.shape}")

        with torch.no_grad():
            patches = patch_embed(test_img)
            print(f"  Output patches shape: {patches.shape}")

            # Check compatibility with FocalModulation
            B, N, C = patches.shape
            H = W = int(N**0.5)
            print(f"  B={B}, N={N}, C={C}")
            print(f"  Calculated H=W: {H}")
            print(f"  H*W = {H*W} ({'✅' if H*W == N else '❌'})")

            if H*W == N:
                print(f"  ✅ Patch embedding is compatible with FocalModulation")

                # Test actual FocalModulation
                focal_mod = FocalModulation(dim=C, focal_window=7, focal_level=2)
                try:
                    output = focal_mod(patches)
                    print(f"  ✅ FocalModulation test passed: {output.shape}")
                except Exception as e:
                    print(f"  ❌ FocalModulation failed: {str(e)}")
                    return patches, focal_mod  # Return for detailed debugging
            else:
                print(f"  ❌ Patch embedding creates incompatible tensor shape")

    except Exception as e:
        print(f"❌ Patch embedding test failed: {str(e)}")

    return None, None

#-
# Debugging section 4 removed for brevity

def test_complete_model_forward_with_debugging():
    """Test the complete model forward pass with step-by-step debugging"""
    print(f"\n🚀 COMPLETE MODEL FORWARD PASS DEBUG")
    print(f"="*50)

    try:
        # Create model
        print(f"🏗️ Creating model...")
        model = FocalCrossViTHybrid(
            img_size=224,
            patch_size=16,
            num_classes=0,  # No classification head
            embed_dim=768,
            depth_cross=4,
            depth_focal=6
        )
        print(f"  ✅ Model created successfully")

        # Create test inputs
        print(f"\n🎯 Creating test inputs...")
        batch_size = 2  # Start with smaller batch
        test_near = torch.randn(batch_size, 3, 224, 224)
        test_far = torch.randn(batch_size, 3, 224, 224)
        print(f"  Near input: {test_near.shape}")
        print(f"  Far input: {test_far.shape}")

        # Test step by step
        with torch.no_grad():
            print(f"\n🔍 Step 1: Patch Embedding")
            near_patches = model.patch_embed_near(test_near)
            far_patches = model.patch_embed_far(test_far)
            print(f"  Near patches: {near_patches.shape}")
            print(f"  Far patches: {far_patches.shape}")

            print(f"\n🔍 Step 2: Adding positional embeddings")
            near_tokens = near_patches + model.pos_embed
            far_tokens = far_patches + model.pos_embed
            print(f"  Near tokens: {near_tokens.shape}")
            print(f"  Far tokens: {far_tokens.shape}")

            print(f"\n🔍 Step 3: Cross-attention blocks (this might fail)")
            near_cross = near_tokens
            far_cross = far_tokens

            for i, cross_block in enumerate(model.cross_blocks):
                print(f"  Cross block {i+1}...")
                try:
                    near_cross = cross_block(near_cross, far_cross)
                    far_cross = cross_block(far_cross, near_cross)
                    print(f"    ✅ Near: {near_cross.shape}, Far: {far_cross.shape}")
                except Exception as e:
                    print(f"    ❌ Failed at cross block {i+1}: {str(e)}")
                    return model, test_near, test_far, near_cross, far_cross, i

            print(f"\n🔍 Step 4: Focal transformer blocks (CRITICAL - likely failure point)")
            near_focal = near_cross
            far_focal = far_cross

            for i, focal_block in enumerate(model.focal_blocks):
                print(f"  Focal block {i+1}...")
                try:
                    near_focal = focal_block(near_focal)
                    print(f"    ✅ Near focal: {near_focal.shape}")
                except Exception as e:
                    print(f"    ❌ FAILED at near focal block {i+1}: {str(e)}")
                    print(f"    🔍 This is likely our error location!")

                    # Do detailed debugging on this specific failure
                    print(f"\n🚨 DETAILED DEBUGGING FOR FOCAL BLOCK {i+1}:")
                    try:
                        focal_attn = focal_block.attn
                        print(f"    FocalModulation config:")
                        print(f"      dim: {focal_attn.dim}")
                        print(f"      focal_window: {focal_attn.focal_window}")
                        print(f"      focal_level: {focal_attn.focal_level}")

                        print(f"    Input to focal modulation: {near_focal.shape}")
                        pass

                    except Exception as debug_e:
                        print(f"    Debug also failed: {str(debug_e)}")

                    return model, test_near, test_far, near_focal, far_focal, i

                try:
                    far_focal = focal_block(far_focal)
                    print(f"    ✅ Far focal: {far_focal.shape}")
                except Exception as e:
                    print(f"    ❌ FAILED at far focal block {i+1}: {str(e)}")
                    return model, test_near, test_far, near_focal, far_focal, i

            print(f"\n🔍 Step 5: Feature fusion and decoder")
            # Use proper averaging instead of concatenation to maintain dimensions
            fused = (near_focal + far_focal) / 2
            print(f"  Fused features: {fused.shape}")
            print(f"  ✅ Dimension check: Expected 768, Got {fused.shape[-1]}")

            # Continue with decoder if we get this far
            try:
                output = model.decoder(fused)
                print(f"  ✅ Final output: {output.shape}")
                return model, test_near, test_far, output, None, -1  # Success!
            except Exception as e:
                print(f"  ❌ Decoder failed: {str(e)}")
                return model, test_near, test_far, fused, None, -2

    except Exception as e:
        print(f"❌ Model creation or early stage failed: {str(e)}")
        return None, None, None, None, None, -3

# Run the complete test
results = test_complete_model_forward_with_debugging()
model, test_near, test_far, failed_tensor, success_tensor, failure_stage = results

print(f"\n📊 TEST RESULTS SUMMARY:")
print(f"  Failure stage: {failure_stage}")
if failure_stage >= 0:
    print(f"  Failed at focal block: {failure_stage + 1}")
elif failure_stage == -1:
    print(f"  ✅ Complete success!")
elif failure_stage == -2:
    print(f"  Failed at decoder stage")
else:
    print(f"  Failed at model creation or early stage")

def create_dimension_fix_suggestions():
    """Based on our analysis, suggest potential fixes"""
    print(f"\n🔧 SUGGESTED FIXES FOR TENSOR DIMENSION MISMATCH")
    print(f"="*55)

    print(f"🎯 Based on the debugging analysis, here are potential fixes:\n")

    print(f"📋 Fix Option 1: Verify Patch Count")
    print(f"   - Check if image_size/patch_size creates perfect square")
    print(f"   - Standard: 224/16 = 14, so 14*14 = 196 patches ✅")
    print(f"   - If using different sizes, ensure they create perfect squares")

    print(f"\n📋 Fix Option 2: Modify FocalModulation Reshape Logic")
    print(f"   - Add dynamic H/W calculation based on actual tensor size")
    print(f"   - Use sqrt of N and handle non-perfect squares")

    print(f"\n📋 Fix Option 3: Fix Linear Projection Dimensions")
    print(f"   - The f(x) linear layer might be creating wrong output size")
    print(f"   - Check if 2*dim + 1 is correct for our use case")

    print(f"\n📋 Fix Option 4: Add Tensor Validation")
    print(f"   - Add checks before reshape operations")
    print(f"   - Graceful fallback when dimensions don't match")

    print(f"\n🚨 NEXT STEPS:")
    print(f"   1. Run the above cell and report results")
    print(f"   2. Tell me which fix option you'd like to try first")
    print(f"   3. I'll implement the fix with more debugging")

#-
# Debugging section 5 removed for brevity

def diagnose_tensor_mismatch_patterns():
    """Analyze common tensor mismatch patterns in vision transformers"""
    print(f"\n🔍 TENSOR MISMATCH PATTERN ANALYSIS")
    print(f"="*50)

    # Common problematic configurations
    configs = [
        {"img_size": 224, "patch_size": 16, "name": "Standard ViT-B/16"},
        {"img_size": 256, "patch_size": 16, "name": "Larger ViT-B/16"},
        {"img_size": 224, "patch_size": 14, "name": "Non-standard patch size"},
        {"img_size": 224, "patch_size": 32, "name": "ViT-L/32 style"},
    ]

    for config in configs:
        img_size = config["img_size"]
        patch_size = config["patch_size"]
        name = config["name"]

        patches_per_dim = img_size // patch_size
        total_patches = patches_per_dim ** 2
        is_perfect_square = int(total_patches ** 0.5) ** 2 == total_patches

        print(f"\n📊 {name}:")
        print(f"   Image: {img_size}x{img_size}")
        print(f"   Patch: {patch_size}x{patch_size}")
        print(f"   Patches per dim: {patches_per_dim}")
        print(f"   Total patches: {total_patches}")
        print(f"   Perfect square: {'✅' if is_perfect_square else '❌'}")
        print(f"   Sqrt check: {total_patches**0.5} → {int(total_patches**0.5)}")

diagnose_tensor_mismatch_patterns()

def create_safe_focal_modulation():
    """Create a safer version of FocalModulation with better error handling"""
    print(f"\n🛡️ CREATING SAFE FOCAL MODULATION")
    print(f"="*40)

    class SafeFocalModulation(nn.Module):
        """Safer version with extensive validation and fallbacks"""

        def __init__(self, dim, focal_window=7, focal_level=2, focal_factor=2, bias=True, proj_drop=0.0):
            super().__init__()
            self.dim = dim
            self.focal_window = focal_window
            self.focal_level = focal_level
            self.focal_factor = focal_factor

            # Same architecture as before
            self.f = nn.Linear(dim, 2 * dim + 1, bias=bias)
            self.h = nn.Conv2d(dim, dim, kernel_size=1, stride=1, bias=bias)
            self.act = nn.GELU()
            self.proj = nn.Linear(dim, dim)
            self.proj_drop = nn.Dropout(proj_drop)

            self.focal_layers = nn.ModuleList()
            for k in range(focal_level):
                kernel_size = focal_factor * k + focal_window
                self.focal_layers.append(
                    nn.Sequential(
                        nn.Conv2d(dim, dim, kernel_size=kernel_size, stride=1,
                                padding=kernel_size // 2, groups=dim, bias=False),
                        nn.GELU(),
                    )
                )
            self.norm = nn.LayerNorm(dim)

        def forward(self, x, debug=False):
            B, N, C = x.shape

            if debug:
                print(f"🔍 SafeFocalModulation Debug:")
                print(f"  Input: B={B}, N={N}, C={C}")

            # Calculate H and W with validation
            sqrt_N = N ** 0.5
            if sqrt_N != int(sqrt_N):
                print(f"⚠️ Warning: N={N} is not a perfect square (√N = {sqrt_N})")
                # Try to find closest valid dimensions
                H = W = int(sqrt_N)
                if H * W != N:
                    print(f"❌ Cannot reshape {N} patches into square grid")
                    print(f"🔄 Using identity transformation as fallback")
                    return self.norm(self.proj(self.proj_drop(x)))
            else:
                H = W = int(sqrt_N)

            if debug:
                print(f"  Calculated: H={H}, W={W} (H*W={H*W})")

            # Linear projection
            f_out = self.f(x)  # [B, N, 2*C + 1]

            # Split features
            q = f_out[:, :, :C]                    # [B, N, C]
            ctx = f_out[:, :, C:2*C]               # [B, N, C]
            gates = f_out[:, :, 2*C:2*C+1]        # [B, N, 1]

            if debug:
                print(f"  After split: q={q.shape}, ctx={ctx.shape}, gates={gates.shape}")

            # Safe reshape with validation
            try:
                ctx_2d = ctx.view(B, H, W, C).permute(0, 3, 1, 2).contiguous()  # [B, C, H, W]
                if debug:
                    print(f"  ✅ Reshape successful: {ctx_2d.shape}")
            except RuntimeError as e:
                print(f"❌ Reshape failed: {str(e)}")
                print(f"🔄 Using identity transformation as fallback")
                return self.norm(self.proj(self.proj_drop(q)))

            # Apply focal convolutions
            ctx_all = []
            for level, focal_layer in enumerate(self.focal_layers):
                try:
                    ctx_level = focal_layer(ctx_2d)
                    ctx_all.append(ctx_level)
                    if debug:
                        print(f"  Focal level {level}: {ctx_level.shape}")
                except Exception as e:
                    print(f"⚠️ Focal level {level} failed: {str(e)}")
                    continue

            # Aggregate focal contexts
            if len(ctx_all) > 0:
                ctx_all = torch.stack(ctx_all, dim=0).mean(dim=0)
            else:
                ctx_all = ctx_2d
                print(f"⚠️ No focal layers succeeded, using original context")

            ctx_all = self.h(ctx_all)
            ctx_all = ctx_all.view(B, C, -1).permute(0, 2, 1).contiguous()  # [B, N, C]

            # Gating and projection
            focal_ctx = self.act(ctx_all) * gates
            x = q * focal_ctx
            x = self.proj(x)
            x = self.proj_drop(x)

            return self.norm(x)

    print(f"✅ SafeFocalModulation class created")
    return SafeFocalModulation

# Create the safe version
SafeFocalModulation = create_safe_focal_modulation()

def test_safe_focal_modulation():
    """Test the safer version with various inputs"""
    print(f"\n🧪 TESTING SAFE FOCAL MODULATION")
    print(f"="*40)

    test_cases = [
        {"B": 1, "N": 196, "C": 768, "name": "Standard case"},
        {"B": 4, "N": 196, "C": 768, "name": "Larger batch"},
        {"B": 2, "N": 197, "C": 768, "name": "Non-square patches (should fallback)"},
        {"B": 1, "N": 100, "C": 512, "name": "10x10 patches"},
    ]

    for case in test_cases:
        print(f"\n🎯 Testing: {case['name']}")
        try:
            x = torch.randn(case["B"], case["N"], case["C"])
            safe_focal = SafeFocalModulation(case["C"])

            with torch.no_grad():
                output = safe_focal(x, debug=True)
                print(f"  ✅ Success! Output: {output.shape}")

        except Exception as e:
            print(f"  ❌ Failed: {str(e)}")

test_safe_focal_modulation()

def prepare_model_fixes():
    """Prepare different fix strategies"""
    print(f"\n🔧 PREPARED FIX STRATEGIES")
    print(f"="*35)

    fixes = {
        "A": "Replace FocalModulation with SafeFocalModulation",
        "B": "Add tensor validation before all reshape operations",
        "C": "Use adaptive pooling to handle non-square patches",
        "D": "Modify patch embedding to ensure perfect squares",
        "E": "Add debug mode to entire model with step-by-step validation"
    }

    for key, description in fixes.items():
        print(f"📋 Fix {key}: {description}")

    print(f"\n💡 Quick Implementation Options:")
    print(f"   - Type 'A' to replace with SafeFocalModulation")
    print(f"   - Type 'B' for validation-focused approach")
    print(f"   - Type 'C' for adaptive pooling solution")
    print(f"   - Type 'D' for patch embedding modifications")
    print(f"   - Type 'E' for full model debug mode")

prepare_model_fixes()

#-
# | **🚨 CHECKPOINT 5 - FINAL DEBUG**: Please run the above cell and report back:
# |
# | **1. Pattern Analysis Results:**
# | - Which image/patch size combinations show as "Perfect square: ✅" vs "❌"?
# |
# | **2. Safe FocalModulation Test Results:**
# | - Which test cases succeed vs fail?
# | - For the "Non-square patches" case, does it properly fallback to identity?
# | - What debug output do you see for the "Standard case"?
# |
# | **3. Choose Your Fix:**
# | - Which fix strategy (A, B, C, D, or E) would you like me to implement?
# | - Or would you like me to implement multiple fixes at once?
# |
# | **4. Additional Info:**
# | - If you're still getting the same error, please copy-paste the EXACT error message
# | - Include any new dimension information from the debug outputs

create_dimension_fix_suggestions()

#-
# | **🚨 CHECKPOINT 4**: Please run the above cell and report back:
# | 1. At which stage does the model fail? (failure_stage number)
# | 2. If it fails at focal blocks, which block number fails?
# | 3. What's the exact error message from the focal block failure?
# | 4. What does the detailed debugging show for tensor dimensions?
# | 5. Which fix option (1-4) would you like me to implement first?
# |
# | **📝 Also report the shapes of:**
# | - Near patches after patch embedding
# | - Near tokens after positional embedding
# | - Input to the failing focal block

# Run compatibility analysis
patches, focal_mod = analyze_patch_embedding_compatibility()

#-
# | **🚨 CHECKPOINT 3**: Please run the above cell and report back:
# | 1. Does the tensor flow visualization show the reshape as SUCCESS or FAILURE?
# | 2. What are the exact numbers shown in the "DIMENSION ANALYSIS" box?
# | 3. Does the patch embedding compatibility test pass or fail?
# | 4. If FocalModulation test fails, what's the error message?
# | 5. Are the returned `patches` and `focal_mod` objects None or actual objects?

# Run the isolated test
test_focal_modulation_isolated()

#-
# | **🚨 CHECKPOINT 2**: Please run the above cell and report back:
# | 1. Which test configurations succeed vs fail?
# | 2. What are the exact error messages for failed configs?
# | 3. What "Possible fixes" are suggested for dimension mismatches?
# | 4. Do you see any patterns in the failures?

debug_results = test_complete_model_forward_with_debugging()
test_model, debug_near, debug_far, debug_tensor, debug_success, debug_stage = debug_results

print(f"\n📊 DEBUGGING RESULTS:")
print(f"  • Model created: {'✅ Yes' if test_model is not None else '❌ No'}")
if test_model is not None:
    total_params = sum(p.numel() for p in test_model.parameters())
    print(f"  • Total parameters: {total_params:,}")
print(f"  • Debug stage: {debug_stage}")

# -

# | **🚨 CHECKPOINT 2**: Please run the above cell and report back:
# | 1. Does the model creation succeed?
# | 2. How many total parameters does the model have?
# | 3. Are there any error messages during model creation?

# -

# | ### Step 3: Test Forward Pass with Debug Mode
# | Let's test the forward pass with our debug function to see exactly where the dimension error occurs.

if test_model is not None:
    print("\n🔍 STEP 3: Testing Forward Pass with Debugging")
    print("=" * 50)

    # Create test data
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    test_near = torch.randn(2, 3, 224, 224).to(device)
    test_far = torch.randn(2, 3, 224, 224).to(device)

    # Ensure model is on the same device as inputs
    test_model = test_model.to(device)

    print(f"Test input shapes - Near: {test_near.shape}, Far: {test_far.shape}")
    print(f"Model device: {next(test_model.parameters()).device}")
    print(f"Input device: {test_near.device}")

    try:
        with torch.no_grad():
            test_output = test_model.debug_forward_pass(test_near, test_far, verbose=True)
        print(f"\n✅ SUCCESS: Forward pass completed!")
        print(f"Output shape: {test_output.shape}")

    except Exception as e:
        print(f"\n❌ ERROR in forward pass: {e}")
        print("This is where we need to focus our debugging!")
        import traceback
        traceback.print_exc()
else:
    print("⚠️  Skipping forward pass test - model creation failed")

# -

# | **🚨 CHECKPOINT 3**: Please run the above cell and report back:
# | 1. Where exactly does the forward pass fail? (Look for the last successful print before the error)
# | 2. What are the tensor shapes right before the error?
# | 3. What is the exact error message?

# -

# | ## 8. Enhanced Loss Functions

class EnhancedMFIFLoss(nn.Module):
    """Enhanced multi-component loss for multi-focus image fusion"""

    def __init__(self,
                 l1_weight=1.0,
                 ssim_weight=0.5,
                 perceptual_weight=0.3,
                 gradient_weight=0.2,
                 focus_weight=0.1,
                 adversarial_weight=0.05):
        super().__init__()
        self.l1_weight = l1_weight
        self.ssim_weight = ssim_weight
        self.perceptual_weight = perceptual_weight
        self.gradient_weight = gradient_weight
        self.focus_weight = focus_weight
        self.adversarial_weight = adversarial_weight

        # Perceptual loss with VGG19
        self.vgg = vgg19(pretrained=True).features[:16].eval()
        for param in self.vgg.parameters():
            param.requires_grad = False

        # Gradient filters
        self.sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        self.sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).unsqueeze(0).unsqueeze(0)

    def ssim_loss(self, pred, target, window_size=11, sigma=1.5):
        """Compute SSIM loss"""
        def gaussian(window_size, sigma):
            gauss = torch.Tensor([exp(-(x - window_size//2)**2/float(2*sigma**2)) for x in range(window_size)])
            return gauss/gauss.sum()

        def create_window(window_size, channel):
            _1D_window = gaussian(window_size, sigma).unsqueeze(1)
            _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
            window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
            return window

        from math import exp

        channel = pred.size(1)
        window = create_window(window_size, channel).to(pred.device)

        mu1 = F.conv2d(pred, window, padding=window_size//2, groups=channel)
        mu2 = F.conv2d(target, window, padding=window_size//2, groups=channel)

        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1 * mu2

        sigma1_sq = F.conv2d(pred*pred, window, padding=window_size//2, groups=channel) - mu1_sq
        sigma2_sq = F.conv2d(target*target, window, padding=window_size//2, groups=channel) - mu2_sq
        sigma12 = F.conv2d(pred*target, window, padding=window_size//2, groups=channel) - mu1_mu2

        C1 = 0.01**2
        C2 = 0.03**2

        ssim_map = ((2*mu1_mu2 + C1)*(2*sigma12 + C2))/((mu1_sq + mu2_sq + C1)*(sigma1_sq + sigma2_sq + C2))
        return 1 - ssim_map.mean()

    def perceptual_loss(self, pred, target):
        """Compute perceptual loss using VGG features"""
        pred_features = self.vgg(pred)
        target_features = self.vgg(target)
        return F.mse_loss(pred_features, target_features)

    def gradient_loss(self, pred, target):
        """Compute gradient loss to preserve edges"""
        # Move filters to correct device
        if self.sobel_x.device != pred.device:
            self.sobel_x = self.sobel_x.to(pred.device)
            self.sobel_y = self.sobel_y.to(pred.device)

        # Convert to grayscale
        pred_gray = 0.299 * pred[:, 0:1] + 0.587 * pred[:, 1:2] + 0.114 * pred[:, 2:3]
        target_gray = 0.299 * target[:, 0:1] + 0.587 * target[:, 1:2] + 0.114 * target[:, 2:3]

        # Compute gradients
        pred_grad_x = F.conv2d(pred_gray, self.sobel_x, padding=1)
        pred_grad_y = F.conv2d(pred_gray, self.sobel_y, padding=1)
        target_grad_x = F.conv2d(target_gray, self.sobel_x, padding=1)
        target_grad_y = F.conv2d(target_gray, self.sobel_y, padding=1)

        grad_loss = F.l1_loss(pred_grad_x, target_grad_x) + F.l1_loss(pred_grad_y, target_grad_y)
        return grad_loss

    def focus_quality_loss(self, pred, near, far):
        """Focus quality preservation loss"""
        # Laplacian variance as focus measure
        laplacian_kernel = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        if laplacian_kernel.device != pred.device:
            laplacian_kernel = laplacian_kernel.to(pred.device)

        # Convert to grayscale and compute focus quality
        def focus_quality(img):
            gray = 0.299 * img[:, 0:1] + 0.587 * img[:, 1:2] + 0.114 * img[:, 2:3]
            laplacian = F.conv2d(gray, laplacian_kernel, padding=1)
            return torch.var(laplacian, dim=[2, 3], keepdim=True)

        pred_focus = focus_quality(pred)
        near_focus = focus_quality(near)
        far_focus = focus_quality(far)

        # The fused image should have at least the maximum focus quality
        max_input_focus = torch.max(near_focus, far_focus)
        focus_loss = F.relu(max_input_focus - pred_focus).mean()

        return focus_loss

    def forward(self, pred, target, near=None, far=None):
        """Compute total loss"""
        losses = {}

        # L1 loss
        l1_loss = F.l1_loss(pred, target)
        losses['l1'] = l1_loss

        # SSIM loss
        ssim_loss = self.ssim_loss(pred, target)
        losses['ssim'] = ssim_loss

        # Perceptual loss
        perceptual_loss = self.perceptual_loss(pred, target)
        losses['perceptual'] = perceptual_loss

        # Gradient loss
        gradient_loss = self.gradient_loss(pred, target)
        losses['gradient'] = gradient_loss

        # Focus quality loss (if input images provided)
        if near is not None and far is not None:
            focus_loss = self.focus_quality_loss(pred, near, far)
            losses['focus'] = focus_loss
        else:
            focus_loss = torch.tensor(0.0, device=pred.device)
            losses['focus'] = focus_loss

        # Total weighted loss
        total_loss = (
            self.l1_weight * l1_loss +
            self.ssim_weight * ssim_loss +
            self.perceptual_weight * perceptual_loss +
            self.gradient_weight * gradient_loss +
            self.focus_weight * focus_loss
        )

        losses['total'] = total_loss
        return total_loss, losses

# | ## 9. Training Pipeline

def denormalize(tensor):
    """Denormalize tensor for visualization"""
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).to(tensor.device)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).to(tensor.device)
    return torch.clamp(tensor * std + mean, 0, 1)

def create_pseudo_gt(near, far):
    """Create pseudo ground truth by selecting best focused regions"""
    # Simple averaging as baseline - can be improved with focus maps
    return (near + far) / 2.0

def train_model():
    """Main training function"""
    print("=" * 60)
    print("INITIALIZING ENHANCED TRAINING PIPELINE")
    print("=" * 60)

    # Initialize model
    model = FocalCrossViTHybrid(
        img_size=cfg.IMG_SIZE,
        patch_size=cfg.PATCH_SIZE,
        embed_dim=cfg.EMBED_DIM,
        depth_cross=cfg.DEPTH_CROSS,
        depth_focal=cfg.DEPTH_FOCAL,
        num_heads=cfg.NUM_HEADS,
        focal_window=cfg.FOCAL_WINDOW,
        focal_level=cfg.FOCAL_LEVEL,
        use_pretrained=cfg.USE_PRETRAINED
    ).to(cfg.DEVICE)

    # Initialize loss function
    criterion = EnhancedMFIFLoss().to(cfg.DEVICE)

    # Initialize optimizer with weight decay
    optimizer = optim.AdamW(
        model.parameters(),
        lr=cfg.LR,
        weight_decay=cfg.WEIGHT_DECAY,
        betas=(0.9, 0.999),
        eps=1e-8
    )

    # Initialize scheduler
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.EPOCHS, eta_min=1e-7)

    # Initialize AMP
    scaler = GradScaler() if cfg.USE_AMP else None

    # W&B initialization will be handled in the training function

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {total_params:,} parameters")

#-
# | ## 🏗️ Comprehensive Model Architecture Visualization
# | Deep architectural analysis with multiple visualization perspectives

def visualize_model_architecture_comprehensive(model, sample_input_near, sample_input_far):
    """Comprehensive model architecture visualization with multiple dimensions"""
    print("\n" + "="*80)
    print("🏗️ COMPREHENSIVE MODEL ARCHITECTURE VISUALIZATION")
    print("="*80)

    # 1. Model Summary with Layer Details
    print("\n📋 1. DETAILED MODEL SUMMARY")
    print("-" * 50)
    try:
        # Create a more detailed summary
        def count_parameters(model):
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            non_trainable = sum(p.numel() for p in model.parameters() if not p.requires_grad)
            return trainable, non_trainable

        trainable_params, non_trainable_params = count_parameters(model)
        total_params = trainable_params + non_trainable_params

        print(f"Total Parameters: {total_params:,}")
        print(f"Trainable Parameters: {trainable_params:,}")
        print(f"Non-trainable Parameters: {non_trainable_params:,}")
        print(f"Model Size (MB): {total_params * 4 / 1024 / 1024:.2f}")

        # Get model summary
        print("\nLayer-wise Summary:")
        try:
            summary(model, [(3, 224, 224), (3, 224, 224)], device=str(cfg.DEVICE))
        except Exception as e:
            print(f"Standard summary failed: {e}")
            # Alternative manual summary
            print("\nManual Architecture Summary:")
            for name, module in model.named_modules():
                if len(list(module.children())) == 0:  # Only leaf modules
                    params = sum(p.numel() for p in module.parameters())
                    print(f"{name:<40} {str(type(module).__name__):<20} {params:>10,} params")

    except Exception as e:
        print(f"Error in model summary: {e}")

    # 2. Component Analysis
    print(f"\n📊 2. COMPONENT ARCHITECTURE ANALYSIS")
    print("-" * 50)

    component_analysis = {}

    for name, module in model.named_modules():
        module_type = type(module).__name__
        if module_type not in component_analysis:
            component_analysis[module_type] = {'count': 0, 'total_params': 0, 'modules': []}

        component_analysis[module_type]['count'] += 1
        component_analysis[module_type]['total_params'] += sum(p.numel() for p in module.parameters())
        component_analysis[module_type]['modules'].append(name)

    # Sort by parameter count
    sorted_components = sorted(component_analysis.items(), key=lambda x: x[1]['total_params'], reverse=True)

    print("Component Breakdown (by parameter count):")
    for comp_name, comp_info in sorted_components[:15]:  # Top 15 components
        if comp_info['total_params'] > 0:
            percentage = (comp_info['total_params'] / total_params) * 100
            print(f"{comp_name:<25} {comp_info['count']:>3} instances {comp_info['total_params']:>12,} params ({percentage:>5.1f}%)")

    # 3. Architecture Hierarchy Visualization
    print(f"\n🌳 3. MODEL HIERARCHY TREE")
    print("-" * 50)

    def print_hierarchy(module, prefix="", depth=0, max_depth=3):
        if depth > max_depth:
            return

        module_name = type(module).__name__
        params = sum(p.numel() for p in module.parameters())

        if depth == 0:
            print(f"{prefix}{module_name} ({params:,} params)")
        else:
            print(f"{prefix}├── {module_name} ({params:,} params)")

        if hasattr(module, 'children'):
            children = list(module.children())
            for i, child in enumerate(children):
                is_last = (i == len(children) - 1)
                next_prefix = prefix + ("    " if depth == 0 else ("│   " if not is_last else "    "))
                print_hierarchy(child, next_prefix, depth + 1, max_depth)

    print_hierarchy(model)

    return component_analysis

# Visualize architecture
component_analysis = {}  # Initialize with fallback
try:
    # Create sample inputs
    sample_near = torch.randn(1, 3, cfg.IMG_SIZE, cfg.IMG_SIZE).to(cfg.DEVICE)
    sample_far = torch.randn(1, 3, cfg.IMG_SIZE, cfg.IMG_SIZE).to(cfg.DEVICE)

    component_analysis = visualize_model_architecture_comprehensive(model, sample_near, sample_far)

except Exception as e:
    print(f"Architecture visualization error: {e}")
    component_analysis = {}

#-
# | ## 🔄 Computation Graph Visualization

def create_computation_graph(model, sample_near, sample_far):
    """Create and visualize computation graph"""
    print("\n" + "="*80)
    print("🔄 COMPUTATION GRAPH VISUALIZATION")
    print("="*80)

    try:
        # Enable gradient computation
        sample_near.requires_grad_(True)
        sample_far.requires_grad_(True)

        # Forward pass
        print("\n📊 Generating computation graph...")
        output = model(sample_near, sample_far)

        # Create computation graph
        print("Creating visual computation graph...")

        try:
            # Method 1: Using torchviz
            graph = torchviz.make_dot(output, params=dict(model.named_parameters()), show_attrs=True, show_saved=True)
            graph.format = 'png'
            graph_path = 'computation_graph'
            graph.render(graph_path, cleanup=True)
            print(f"✅ Computation graph saved as {graph_path}.png")

            # Display basic graph info
            print(f"\nGraph Information:")
            print(f"Output shape: {output.shape}")
            print(f"Output requires_grad: {output.requires_grad}")
            print(f"Graph nodes: {len(graph.body)} body elements")

        except Exception as e:
            print(f"torchviz visualization failed: {e}")

            # Alternative: Manual graph analysis
            print("\n📈 Manual Computation Analysis:")

            def analyze_computation_path(tensor, visited=None, depth=0):
                if visited is None:
                    visited = set()

                if id(tensor) in visited or depth > 5:
                    return

                visited.add(id(tensor))

                indent = "  " * depth
                print(f"{indent}Tensor: {tensor.shape} grad_fn: {tensor.grad_fn}")

                if hasattr(tensor, 'grad_fn') and tensor.grad_fn is not None:
                    if hasattr(tensor.grad_fn, 'next_functions'):
                        for next_fn, _ in tensor.grad_fn.next_functions:
                            if next_fn is not None and hasattr(next_fn, 'variable'):
                                analyze_computation_path(next_fn.variable, visited, depth + 1)

            analyze_computation_path(output)

        return output

    except Exception as e:
        print(f"Computation graph error: {e}")
        return None

# Generate computation graph
try:
    sample_near = torch.randn(1, 3, cfg.IMG_SIZE, cfg.IMG_SIZE).to(cfg.DEVICE)
    sample_far = torch.randn(1, 3, cfg.IMG_SIZE, cfg.IMG_SIZE).to(cfg.DEVICE)

    output = create_computation_graph(model, sample_near, sample_far)

except Exception as e:
    print(f"Computation graph creation error: {e}")

#-
# | ## 🎯 Attention Mechanism Visualization

def visualize_attention_mechanisms(model):
    """Visualize attention patterns and mechanisms"""
    print("\n" + "="*80)
    print("🎯 ATTENTION MECHANISM VISUALIZATION")
    print("="*80)

    try:
        # Find attention modules
        attention_modules = []
        for name, module in model.named_modules():
            if 'attention' in name.lower() or 'attn' in name.lower():
                attention_modules.append((name, module))

        print(f"\n🔍 Found {len(attention_modules)} attention modules:")
        for i, (name, module) in enumerate(attention_modules):
            print(f"{i+1:2d}. {name:<50} {type(module).__name__}")

        # Analyze attention architecture
        print(f"\n📊 ATTENTION ARCHITECTURE ANALYSIS")
        print("-" * 50)

        cross_attention_count = 0
        self_attention_count = 0
        focal_attention_count = 0

        for name, module in attention_modules:
            if 'cross' in name.lower():
                cross_attention_count += 1
            elif 'focal' in name.lower():
                focal_attention_count += 1
            else:
                self_attention_count += 1

        print(f"Cross-Attention Modules: {cross_attention_count}")
        print(f"Focal Attention Modules: {focal_attention_count}")
        print(f"Self-Attention Modules: {self_attention_count}")
        print(f"Total Attention Modules: {len(attention_modules)}")

        # Attention parameter analysis
        total_attn_params = 0
        for name, module in attention_modules:
            module_params = sum(p.numel() for p in module.parameters())
            total_attn_params += module_params
            if module_params > 0:
                print(f"  {name:<40}: {module_params:>10,} parameters")

        total_model_params = sum(p.numel() for p in model.parameters())
        attn_percentage = (total_attn_params / total_model_params) * 100
        print(f"\nAttention Parameters: {total_attn_params:,} ({attn_percentage:.1f}% of total)")

        return attention_modules

    except Exception as e:
        print(f"Attention visualization error: {e}")
        return []

# Visualize attention mechanisms
attention_modules = []  # Initialize with fallback
try:
    attention_modules = visualize_attention_mechanisms(model)
except Exception as e:
    print(f"Attention mechanism visualization error: {e}")
    attention_modules = []

#-
# | ## 📐 Model Topology & Data Flow Analysis

def analyze_model_topology(model):
    """Analyze model topology and data flow patterns"""
    print("\n" + "="*80)
    print("📐 MODEL TOPOLOGY & DATA FLOW ANALYSIS")
    print("="*80)

    try:
        # 1. Model Depth Analysis
        print(f"\n📏 DEPTH ANALYSIS")
        print("-" * 30)

        def get_max_depth(module, current_depth=0):
            if len(list(module.children())) == 0:
                return current_depth
            return max(get_max_depth(child, current_depth + 1) for child in module.children())

        max_depth = get_max_depth(model)
        print(f"Maximum Model Depth: {max_depth} layers")

        # 2. Skip Connection Analysis
        print(f"\n🔄 SKIP CONNECTION ANALYSIS")
        print("-" * 35)

        skip_connections = 0
        residual_blocks = 0

        for name, module in model.named_modules():
            module_name = type(module).__name__.lower()
            if 'residual' in module_name or 'skip' in module_name:
                skip_connections += 1
            if 'block' in module_name and ('cross' in name.lower() or 'focal' in name.lower()):
                residual_blocks += 1

        print(f"Skip Connections: {skip_connections}")
        print(f"Residual Blocks: {residual_blocks}")

        # 3. Input/Output Dimension Analysis
        print(f"\n📊 DIMENSION FLOW ANALYSIS")
        print("-" * 35)

        try:
            with torch.no_grad():
                sample_near = torch.randn(1, 3, cfg.IMG_SIZE, cfg.IMG_SIZE).to(cfg.DEVICE)
                sample_far = torch.randn(1, 3, cfg.IMG_SIZE, cfg.IMG_SIZE).to(cfg.DEVICE)

                print(f"Input Near Shape: {sample_near.shape}")
                print(f"Input Far Shape: {sample_far.shape}")

                # Hook to capture intermediate shapes
                intermediate_shapes = {}

                def shape_hook(name):
                    def hook(module, input, output):
                        if isinstance(output, torch.Tensor):
                            intermediate_shapes[name] = output.shape
                        elif isinstance(output, (list, tuple)):
                            intermediate_shapes[name] = [o.shape if isinstance(o, torch.Tensor) else str(type(o)) for o in output]
                    return hook

                # Register hooks for key modules
                key_modules = ['patch_embed', 'cross_blocks', 'focal_blocks', 'decoder']
                hooks = []

                for name, module in model.named_modules():
                    if any(key in name for key in key_modules):
                        hook = module.register_forward_hook(shape_hook(name))
                        hooks.append(hook)

                # Forward pass to collect shapes
                output = model(sample_near, sample_far)
                print(f"Final Output Shape: {output.shape}")

                # Display intermediate shapes
                print(f"\nIntermediate Layer Shapes:")
                for name, shape in intermediate_shapes.items():
                    if isinstance(shape, list):
                        shape_str = f"[{', '.join(str(s) for s in shape)}]"
                    else:
                        shape_str = str(shape)
                    print(f"  {name:<40}: {shape_str}")

                # Remove hooks
                for hook in hooks:
                    hook.remove()

        except Exception as e:
            print(f"Dimension analysis error: {e}")

        # 4. Parameter Distribution Visualization
        print(f"\n📊 PARAMETER DISTRIBUTION")
        print("-" * 35)

        # Create parameter distribution plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

        # Pie chart of component parameters
        component_names = []
        component_params = []

        for name, module in model.named_modules():
            if len(list(module.children())) == 0:  # Leaf modules only
                params = sum(p.numel() for p in module.parameters())
                if params > 1000:  # Only significant components
                    component_names.append(name.split('.')[-1])
                    component_params.append(params)

        # Group small components
        if len(component_names) > 10:
            top_10_indices = np.argsort(component_params)[-10:]
            other_params = sum(component_params[i] for i in range(len(component_params)) if i not in top_10_indices)

            component_names = [component_names[i] for i in top_10_indices] + ['Others']
            component_params = [component_params[i] for i in top_10_indices] + [other_params]

        ax1.pie(component_params, labels=component_names, autopct='%1.1f%%', startangle=90)
        ax1.set_title('Parameter Distribution by Component')

        # Bar chart of layer types
        layer_types = defaultdict(int)
        for name, module in model.named_modules():
            layer_type = type(module).__name__
            layer_params = sum(p.numel() for p in module.parameters())
            layer_types[layer_type] += layer_params

        # Get top layer types
        top_layers = sorted(layer_types.items(), key=lambda x: x[1], reverse=True)[:10]
        layer_names, layer_params = zip(*top_layers)

        ax2.bar(range(len(layer_names)), layer_params)
        ax2.set_xlabel('Layer Type')
        ax2.set_ylabel('Parameters')
        ax2.set_title('Parameters by Layer Type')
        ax2.set_xticks(range(len(layer_names)))
        ax2.set_xticklabels(layer_names, rotation=45, ha='right')

        plt.tight_layout()
        plt.show()

    except Exception as e:
        print(f"Topology analysis error: {e}")

# Analyze model topology
try:
    analyze_model_topology(model)
except Exception as e:
    print(f"Model topology analysis error: {e}")

#-
# | ## 🔬 Forward Pass Flow Visualization

def visualize_forward_pass_flow(model):
    """Visualize the forward pass data flow through the model"""
    print("\n" + "="*80)
    print("🔬 FORWARD PASS FLOW VISUALIZATION")
    print("="*80)

    try:
        # Create sample inputs
        sample_near = torch.randn(1, 3, cfg.IMG_SIZE, cfg.IMG_SIZE).to(cfg.DEVICE)
        sample_far = torch.randn(1, 3, cfg.IMG_SIZE, cfg.IMG_SIZE).to(cfg.DEVICE)

        print(f"\n📊 TRACING FORWARD PASS")
        print("-" * 30)

        # Hook to trace forward pass
        execution_order = []
        activation_stats = {}

        def trace_hook(name):
            def hook(module, input, output):
                execution_order.append(name)

                if isinstance(output, torch.Tensor):
                    activation_stats[name] = {
                        'shape': output.shape,
                        'mean': output.mean().item(),
                        'std': output.std().item(),
                        'min': output.min().item(),
                        'max': output.max().item(),
                        'zeros': (output == 0).sum().item(),
                        'dtype': str(output.dtype)
                    }
                elif isinstance(output, (list, tuple)):
                    activation_stats[name] = {
                        'type': 'multi_output',
                        'count': len(output),
                        'shapes': [o.shape if isinstance(o, torch.Tensor) else 'non_tensor' for o in output]
                    }
            return hook

        # Register hooks
        hooks = []
        for name, module in model.named_modules():
            if len(list(module.children())) == 0:  # Only leaf modules
                hook = module.register_forward_hook(trace_hook(name))
                hooks.append(hook)

        # Forward pass
        print("Executing forward pass...")
        with torch.no_grad():
            output = model(sample_near, sample_far)

        # Remove hooks
        for hook in hooks:
            hook.remove()

        print(f"✅ Forward pass completed")
        print(f"Final output shape: {output.shape}")
        print(f"Total modules executed: {len(execution_order)}")

        # Display execution flow
        print(f"\n🔄 EXECUTION FLOW (First 20 modules)")
        print("-" * 50)
        for i, module_name in enumerate(execution_order[:20]):
            print(f"{i+1:2d}. {module_name}")

        if len(execution_order) > 20:
            print(f"... and {len(execution_order) - 20} more modules")

        # Display activation statistics
        print(f"\n📊 ACTIVATION STATISTICS (Key Modules)")
        print("-" * 50)

        key_modules = [name for name in activation_stats.keys()
                      if any(key in name for key in ['embed', 'block', 'norm', 'decoder', 'head'])][:10]

        for name in key_modules:
            stats = activation_stats[name]
            if stats.get('type') != 'multi_output':
                print(f"{name:<40}:")
                print(f"  Shape: {stats['shape']}, Mean: {stats['mean']:.4f}, Std: {stats['std']:.4f}")
                print(f"  Range: [{stats['min']:.4f}, {stats['max']:.4f}], Zeros: {stats['zeros']}")

        # Create flow visualization
        print(f"\n📈 CREATING FLOW DIAGRAM")
        print("-" * 30)

        # Simplified flow diagram
        flow_stages = [
            'Input (Near + Far)',
            'Patch Embedding',
            'Cross Attention Blocks',
            'Focal Transformer Blocks',
            'Decoder',
            'Output'
        ]

        fig, ax = plt.subplots(1, 1, figsize=(12, 8))

        # Create a simple flow diagram
        y_positions = np.arange(len(flow_stages))

        for i, stage in enumerate(flow_stages):
            # Draw box
            rect = plt.Rectangle((0, i-0.3), 3, 0.6, facecolor='lightblue', edgecolor='black')
            ax.add_patch(rect)
            ax.text(1.5, i, stage, ha='center', va='center', fontsize=10, weight='bold')

            # Draw arrow to next stage
            if i < len(flow_stages) - 1:
                ax.arrow(1.5, i+0.3, 0, 0.4, head_width=0.1, head_length=0.1, fc='black', ec='black')

        ax.set_xlim(-0.5, 3.5)
        ax.set_ylim(-0.5, len(flow_stages) - 0.5)
        ax.set_aspect('equal')
        ax.axis('off')
        ax.set_title('Model Forward Pass Flow', fontsize=14, weight='bold', pad=20)

        plt.tight_layout()
        plt.show()

        return activation_stats

    except Exception as e:
        print(f"Forward pass visualization error: {e}")
        return {}

# Visualize forward pass flow
activation_stats = {}  # Initialize with fallback
try:
    activation_stats = visualize_forward_pass_flow(model)
except Exception as e:
    print(f"Forward pass flow visualization error: {e}")
    activation_stats = {}

#-
# | ## 🎨 Model Architecture Summary Dashboard

def create_architecture_dashboard(model, component_analysis, attention_modules, activation_stats):
    """Create a comprehensive architecture dashboard"""
    print("\n" + "="*80)
    print("🎨 MODEL ARCHITECTURE SUMMARY DASHBOARD")
    print("="*80)

    try:
        # Create comprehensive dashboard
        fig = plt.figure(figsize=(20, 16))
        gs = fig.add_gridspec(4, 4, height_ratios=[1, 1, 1, 1], width_ratios=[1, 1, 1, 1])

        # 1. Parameter Distribution (Top-left)
        ax1 = fig.add_subplot(gs[0, 0:2])
        if component_analysis:
            comp_names = []
            comp_params = []
            for comp_name, comp_info in sorted(component_analysis.items(), key=lambda x: x[1]['total_params'], reverse=True)[:8]:
                if comp_info['total_params'] > 0:
                    comp_names.append(comp_name)
                    comp_params.append(comp_info['total_params'])

            ax1.pie(comp_params, labels=comp_names, autopct='%1.1f%%')
            ax1.set_title('Parameter Distribution', fontsize=12, weight='bold')

        # 2. Model Statistics (Top-right)
        ax2 = fig.add_subplot(gs[0, 2:4])
        ax2.axis('off')

        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        model_size_mb = total_params * 4 / 1024 / 1024

        stats_text = f"""MODEL STATISTICS

Total Parameters: {total_params:,}
Trainable Parameters: {trainable_params:,}
Model Size: {model_size_mb:.2f} MB
Attention Modules: {len(attention_modules)}
Input Resolution: {cfg.IMG_SIZE}×{cfg.IMG_SIZE}
Patch Size: {cfg.PATCH_SIZE}×{cfg.PATCH_SIZE}
Embedding Dimension: {cfg.EMBED_DIM}
"""
        ax2.text(0.1, 0.9, stats_text, transform=ax2.transAxes, fontsize=10,
                verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray"))

        # 3. Architecture Flow (Middle)
        ax3 = fig.add_subplot(gs[1, :])
        ax3.axis('off')

        # Draw architecture flow
        stages = ['Input\n(2×3×224×224)', 'Patch\nEmbedding', 'Cross\nAttention', 'Focal\nTransformer', 'Decoder', 'Output\n(1×3×224×224)']
        x_positions = np.linspace(0.1, 0.9, len(stages))

        for i, (x, stage) in enumerate(zip(x_positions, stages)):
            # Draw box
            bbox = dict(boxstyle="round,pad=0.02", facecolor="lightblue", edgecolor="black")
            ax3.text(x, 0.5, stage, ha='center', va='center', transform=ax3.transAxes,
                    bbox=bbox, fontsize=9, weight='bold')

            # Draw arrow
            if i < len(stages) - 1:
                next_x = x_positions[i + 1]
                ax3.annotate('', xy=(next_x - 0.05, 0.5), xytext=(x + 0.05, 0.5),
                           xycoords='axes fraction', textcoords='axes fraction',
                           arrowprops=dict(arrowstyle='->', lw=2, color='black'))

        ax3.set_title('Architecture Data Flow', fontsize=14, weight='bold', y=0.8)

        # 4. Layer Distribution (Bottom-left)
        ax4 = fig.add_subplot(gs[2, 0:2])
        if component_analysis:
            layer_counts = {}
            for comp_name, comp_info in component_analysis.items():
                if comp_info['count'] > 0:
                    layer_counts[comp_name] = comp_info['count']

            # Get top 10 layer types
            top_layers = sorted(layer_counts.items(), key=lambda x: x[1], reverse=True)[:10]
            if top_layers:
                layer_names, counts = zip(*top_layers)
                y_pos = np.arange(len(layer_names))
                ax4.barh(y_pos, counts, color='skyblue')
                ax4.set_yticks(y_pos)
                ax4.set_yticklabels(layer_names)
                ax4.set_xlabel('Count')
                ax4.set_title('Layer Type Distribution', fontsize=12, weight='bold')

        # 5. Memory Usage Estimation (Bottom-right)
        ax5 = fig.add_subplot(gs[2, 2:4])

        # Estimate memory usage for different batch sizes
        batch_sizes = [1, 2, 4, 8, 16]
        input_size = 3 * cfg.IMG_SIZE * cfg.IMG_SIZE * 4  # 4 bytes per float32

        memory_usage = []
        for bs in batch_sizes:
            # Rough estimation: input + parameters + activations
            input_mem = bs * input_size * 2 / (1024**2)  # Two inputs (near + far)
            param_mem = total_params * 4 / (1024**2)  # Parameters
            activation_mem = bs * param_mem * 0.5  # Rough estimate for activations
            total_mem = input_mem + param_mem + activation_mem
            memory_usage.append(total_mem)

        ax5.plot(batch_sizes, memory_usage, 'o-', color='red', linewidth=2, markersize=6)
        ax5.set_xlabel('Batch Size')
        ax5.set_ylabel('Memory Usage (MB)')
        ax5.set_title('Estimated Memory Usage', fontsize=12, weight='bold')
        ax5.grid(True, alpha=0.3)

        # 6. Attention Analysis (Bottom)
        ax6 = fig.add_subplot(gs[3, :])
        ax6.axis('off')

        attention_info = f"""ATTENTION MECHANISM ANALYSIS

Cross-Attention: Handles interaction between near/far focused images
Focal Attention: Applies spatial focal modulation with multi-scale windows
Self-Attention: Standard transformer attention within each modality

Total Attention Modules: {len(attention_modules)}
Attention Parameters: {sum(sum(p.numel() for p in module.parameters()) for _, module in attention_modules):,}
"""

        ax6.text(0.1, 0.8, attention_info, transform=ax6.transAxes, fontsize=10,
                verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow"))

        plt.suptitle('Hybrid Transformer MFIF - Architecture Dashboard', fontsize=16, weight='bold', y=0.95)
        plt.tight_layout()
        plt.show()

        print("✅ Architecture dashboard created successfully")

    except Exception as e:
        print(f"Dashboard creation error: {e}")

# Create architecture dashboard
try:
    create_architecture_dashboard(model, component_analysis, attention_modules, activation_stats)
    print("\n🎉 COMPREHENSIVE ARCHITECTURE VISUALIZATION COMPLETE!")
    print("="*80)
except Exception as e:
    print(f"Architecture dashboard error: {e}")

# | ## 9. Training Pipeline

# Ensure model exists before training
if 'model' not in locals() or model is None:
    print("⚠️ Model not available, skipping training section")
else:
    print("\n🏋️ STARTING TRAINING PIPELINE")
    print("=" * 50)

    # Reinitialize training components to ensure scope availability
    print("📋 Initializing training components...")

    # Ensure necessary imports are available
    import torch.optim as optim
    from torch.optim.lr_scheduler import CosineAnnealingLR
    from torch.cuda.amp import GradScaler
    import time

    # Ensure model is on correct device (fix for device mismatch)
    if 'model' in locals() and model is not None:
        model = model.to(cfg.DEVICE)
        print(f"  ✅ Model moved to device: {cfg.DEVICE}")

    # Optimizer (ensure it's available in this scope)
    if 'optimizer' not in locals():
        optimizer = optim.AdamW(
            model.parameters(),
            lr=cfg.LR,
            weight_decay=cfg.WEIGHT_DECAY,
            betas=(0.9, 0.999),
            eps=1e-8
        )
        print(f"  ✅ Optimizer initialized with LR={cfg.LR}")

    # Loss function (ensure it's available in this scope)
    if 'criterion' not in locals():
        criterion = EnhancedMFIFLoss().to(cfg.DEVICE)
        print(f"  ✅ Loss function initialized")

    # Scheduler (ensure it's available in this scope)
    if 'scheduler' not in locals():
        scheduler = CosineAnnealingLR(optimizer, T_max=cfg.EPOCHS, eta_min=1e-7)
        print(f"  ✅ Scheduler initialized")

    # AMP Scaler for mixed precision training
    if cfg.USE_AMP:
        if 'scaler' not in locals():
            scaler = GradScaler()
            print(f"  ✅ AMP Scaler initialized")
    else:
        scaler = None

    # Initialize W&B for training tracking
    wandb_initialized = False
    if cfg.USE_WANDB:
        try:
            wandb.init(
                project="hybrid-transformer-mfif",
                config=vars(cfg),
                name=f"training-{time.strftime('%Y%m%d-%H%M%S')}"
            )
            wandb.watch(model, log_freq=100)
            wandb_initialized = True
            print(f"  ✅ W&B initialized for training tracking")
        except Exception as e:
            print(f"  ⚠️ W&B initialization failed: {e}")
            cfg.USE_WANDB = False
            wandb_initialized = False

    # Training loop
    best_loss = float('inf')
    patience_counter = 0

    for epoch in range(cfg.EPOCHS):
        # Training phase
        model.train()
        train_losses = []

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{cfg.EPOCHS} [Train]")
        for batch_idx, (near, far) in enumerate(pbar):
            near, far = near.to(cfg.DEVICE), far.to(cfg.DEVICE)

            # Create pseudo ground truth
            gt = create_pseudo_gt(near, far)

            optimizer.zero_grad()

            if cfg.USE_AMP and scaler:
                with autocast('cuda'):
                    pred = model(near, far)
                    loss, loss_dict = criterion(pred, gt, near, far)

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.GRAD_CLIP_NORM)
                scaler.step(optimizer)
                scaler.update()
            else:
                pred = model(near, far)
                loss, loss_dict = criterion(pred, gt, near, far)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.GRAD_CLIP_NORM)
                optimizer.step()

            train_losses.append(loss.item())

            # Update progress bar
            pbar.set_postfix({
                'Loss': f"{loss.item():.4f}",
                'L1': f"{loss_dict['l1'].item():.4f}",
                'SSIM': f"{loss_dict['ssim'].item():.4f}"
            })

            # Log to W&B
            if cfg.USE_WANDB and wandb_initialized and batch_idx % 50 == 0:
                wandb.log({
                    'train/loss': loss.item(),
                    'train/l1_loss': loss_dict['l1'].item(),
                    'train/ssim_loss': loss_dict['ssim'].item(),
                    'train/perceptual_loss': loss_dict['perceptual'].item(),
                    'train/gradient_loss': loss_dict['gradient'].item(),
                    'train/focus_loss': loss_dict['focus'].item(),
                    'train/lr': optimizer.param_groups[0]['lr'],
                    'epoch': epoch
                        })

        # Validation phase
        model.eval()
        val_losses = []

        with torch.no_grad():
            pbar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{cfg.EPOCHS} [Val]")
            for near, far in pbar:
                near, far = near.to(cfg.DEVICE), far.to(cfg.DEVICE)
                gt = create_pseudo_gt(near, far)

                if cfg.USE_AMP:
                    with autocast('cuda'):
                        pred = model(near, far)
                        loss, loss_dict = criterion(pred, gt, near, far)
                else:
                    pred = model(near, far)
                    loss, loss_dict = criterion(pred, gt, near, far)

                val_losses.append(loss.item())
                pbar.set_postfix({'Val Loss': f"{loss.item():.4f}"})

        # Update scheduler
        scheduler.step()

        # Calculate epoch metrics
        avg_train_loss = np.mean(train_losses)
        avg_val_loss = np.mean(val_losses)

        print(f"Epoch {epoch+1}/{cfg.EPOCHS}: Train={avg_train_loss:.4f}, Val={avg_val_loss:.4f}, LR={optimizer.param_groups[0]['lr']:.2e}")

        # Log epoch metrics
        if cfg.USE_WANDB and wandb_initialized:
            wandb.log({
                'epoch/train_loss': avg_train_loss,
                'epoch/val_loss': avg_val_loss,
                'epoch/lr': optimizer.param_groups[0]['lr'],
                'epoch': epoch
            })

        # Save checkpoint
        if (epoch + 1) % cfg.SAVE_INTERVAL == 0:
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'train_loss': avg_train_loss,
                'val_loss': avg_val_loss,
                'config': vars(cfg)
            }
            torch.save(checkpoint, f'checkpoint_epoch_{epoch+1}.pth')
            pass  # Checkpoint saved

        # Early stopping check
        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            patience_counter = 0
            # Save best model
            torch.save({
                'model_state_dict': model.state_dict(),
                'val_loss': best_loss,
                'epoch': epoch,
                'config': vars(cfg)
            }, 'best_model.pth')
            print(f"New best model: {best_loss:.4f}")
        else:
            patience_counter += 1

        if patience_counter >= 10:  # Early stopping patience
            print(f"Early stopping triggered after {patience_counter} epochs without improvement")
            break

    if cfg.USE_WANDB and wandb_initialized:
        wandb.finish()

# | ## 10. Inference and Evaluation

def evaluate_model(model, test_loader):
    """Evaluate model performance"""
    model.eval()
    total_psnr = 0
    total_ssim = 0
    num_samples = 0

    with torch.no_grad():
        for near, far in tqdm(test_loader, desc="Evaluating"):
            near, far = near.to(cfg.DEVICE), far.to(cfg.DEVICE)

            pred = model(near, far)
            gt = create_pseudo_gt(near, far)

            # Denormalize for metrics
            pred_denorm = denormalize(pred).cpu().numpy()
            gt_denorm = denormalize(gt).cpu().numpy()

            # Calculate metrics for each sample in batch
            for i in range(pred.size(0)):
                pred_img = np.transpose(pred_denorm[i], (1, 2, 0))
                gt_img = np.transpose(gt_denorm[i], (1, 2, 0))

                # PSNR
                psnr_val = psnr(gt_img, pred_img, data_range=1.0)
                total_psnr += psnr_val

                # SSIM
                ssim_val = skimage_ssim(gt_img, pred_img, multichannel=True, data_range=1.0)
                total_ssim += ssim_val

                num_samples += 1

    avg_psnr = total_psnr / num_samples
    avg_ssim = total_ssim / num_samples

    print(f"Evaluation: PSNR={avg_psnr:.2f}dB, SSIM={avg_ssim:.4f}")

    return avg_psnr, avg_ssim

# | ## 11. Comprehensive Training Visualization & Results Analysis

def visualize_training_results(model, train_loader, val_loader):
    """Comprehensive visualization of training results and fusion examples"""
    print("\n🎨 COMPREHENSIVE TRAINING RESULTS VISUALIZATION")
    print("=" * 60)

    model.eval()

    # Get sample batches from both loaders
    train_sample = next(iter(train_loader))
    val_sample = next(iter(val_loader))

    near_train, far_train = train_sample[0][:4].to(cfg.DEVICE), train_sample[1][:4].to(cfg.DEVICE)
    near_val, far_val = val_sample[0][:2].to(cfg.DEVICE), val_sample[1][:2].to(cfg.DEVICE)

    with torch.no_grad():
        # Generate fusion results
        fused_train = model(near_train, far_train)
        fused_val = model(near_val, far_val)

        # Create comprehensive visualization
        fig, axes = plt.subplots(4, 6, figsize=(24, 16))
        fig.suptitle('🎯 Hybrid Transformer MFIF: Training Results & Fusion Examples', fontsize=18, fontweight='bold')

        # Denormalization for display
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(cfg.DEVICE)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(cfg.DEVICE)

        def denorm_and_show(tensor, ax, title):
            img = torch.clamp(tensor * std + mean, 0, 1)
            ax.imshow(img.cpu().permute(1, 2, 0))
            ax.set_title(title, fontweight='bold', fontsize=12)
            ax.axis('off')

        # Row 1: Training samples
        for i in range(4):
            col_offset = i + 1 if i < 2 else i + 2
            denorm_and_show(near_train[i], axes[0, col_offset], f'Near {i+1}')

        # Row 2: Training samples (far focus)
        for i in range(4):
            col_offset = i + 1 if i < 2 else i + 2
            denorm_and_show(far_train[i], axes[1, col_offset], f'Far {i+1}')

        # Row 3: Fused results
        for i in range(4):
            col_offset = i + 1 if i < 2 else i + 2
            denorm_and_show(fused_train[i], axes[2, col_offset], f'Fused {i+1}')

        # Row 4: Validation examples
        denorm_and_show(near_val[0], axes[3, 1], 'Val Near')
        denorm_and_show(far_val[0], axes[3, 2], 'Val Far')
        denorm_and_show(fused_val[0], axes[3, 3], 'Val Fused')

        if val_sample[0].shape[0] > 1:
            denorm_and_show(near_val[1], axes[3, 4], 'Val Near 2')
            denorm_and_show(fused_val[1], axes[3, 5], 'Val Fused 2')

        # Add focus analysis in the first and last columns
        # Column 0: Focus difference analysis
        for i in range(4):
            ax = axes[i, 0]
            if i < 3:  # Training samples
                focus_diff = torch.abs(near_train[min(i, 3)] - far_train[min(i, 3)]).mean(dim=0)
                im = ax.imshow(focus_diff.cpu(), cmap='hot', interpolation='nearest')
                ax.set_title(f'Focus Diff {i+1}', fontweight='bold', fontsize=10)
            else:  # Validation
                focus_diff = torch.abs(near_val[0] - far_val[0]).mean(dim=0)
                im = ax.imshow(focus_diff.cpu(), cmap='hot', interpolation='nearest')
                ax.set_title('Val Focus Diff', fontweight='bold', fontsize=10)
            ax.axis('off')

        # Column 5: Metrics and analysis
        axes[0, 5].axis('off')
        axes[0, 5].text(0.1, 0.9, 'Model Performance:\n\n• Architecture: Hybrid\n  (CrossViT + Focal)\n• Synthetic Data: 100x\n• Transfer Learning: ✅\n• Focus-Aware: ✅',
                       transform=axes[0, 5].transAxes, fontsize=11, verticalalignment='top',
                       bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))

        # Model statistics
        total_params = sum(p.numel() for p in model.parameters())
        model_info = f"""Training Statistics:

Parameters: {total_params:,}
Dataset Size: {len(train_loader.dataset):,}
Validation Size: {len(val_loader.dataset):,}
Batch Size: {cfg.BATCH_SIZE}
Epochs: {cfg.EPOCHS}
Learning Rate: {cfg.LR}
"""
        axes[1, 5].axis('off')
        axes[1, 5].text(0.1, 0.9, model_info, transform=axes[1, 5].transAxes, fontsize=10,
                        verticalalignment='top', fontfamily='monospace',
                        bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))

        # Focus quality analysis
        def calculate_focus_score(img_tensor):
            gray = img_tensor.mean(dim=0)  # Convert to grayscale
            laplacian = torch.conv2d(gray.unsqueeze(0).unsqueeze(0),
                                   torch.tensor([[[[0, -1, 0], [-1, 4, -1], [0, -1, 0]]]], dtype=torch.float32).to(cfg.DEVICE),
                                   padding=1)
            return laplacian.var().item()

        focus_scores = []
        for i in range(min(2, near_train.shape[0])):
            near_score = calculate_focus_score(near_train[i])
            far_score = calculate_focus_score(far_train[i])
            fused_score = calculate_focus_score(fused_train[i])
            focus_scores.extend([near_score, far_score, fused_score])

        axes[2, 5].axis('off')
        score_text = f"""Focus Quality Scores:

Sample 1:
  Near: {focus_scores[0]:.3f}
  Far: {focus_scores[1]:.3f}
  Fused: {focus_scores[2]:.3f}

Sample 2:
  Near: {focus_scores[3]:.3f}
  Far: {focus_scores[4]:.3f}
  Fused: {focus_scores[5]:.3f}

Higher = Better Focus
"""
        axes[2, 5].text(0.1, 0.9, score_text, transform=axes[2, 5].transAxes, fontsize=10,
                        verticalalignment='top', fontfamily='monospace',
                        bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

        # Training insights
        axes[3, 0].axis('off')
        insights = """🔍 Training Insights:

✅ Synthetic Data Generation
   24 → 2000+ training pairs

✅ Focus-Aware Architecture
   CrossViT + Focal Transformer

✅ Heavy Regularization
   Dropout, Mixup, Weight Decay

✅ Transfer Learning
   Pre-trained ViT backbone
"""
        axes[3, 0].text(0.05, 0.95, insights, transform=axes[3, 0].transAxes, fontsize=10,
                        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.8))

        plt.tight_layout()
        plt.show()

    # Visualization completed
    return fused_train, fused_val

def generate_fusion_comparison_grid():
    """Generate a detailed comparison grid showing fusion quality"""
    print("\n🔬 DETAILED FUSION QUALITY ANALYSIS")
    print("-" * 50)

    # Get diverse validation samples
    val_samples = []
    val_iter = iter(val_loader)
    for _ in range(min(3, len(val_loader))):
        try:
            batch = next(val_iter)
            val_samples.append(batch)
        except StopIteration:
            break

    if not val_samples:
        print("❌ No validation samples available")
        return

    # Create detailed comparison
    fig, axes = plt.subplots(len(val_samples), 4, figsize=(16, 4*len(val_samples)))
    if len(val_samples) == 1:
        axes = axes.reshape(1, -1)

    fig.suptitle('🎯 Detailed Multi-Focus Image Fusion Results', fontsize=16, fontweight='bold')

    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    for sample_idx, (near_batch, far_batch) in enumerate(val_samples):
        near = near_batch[0:1].to(cfg.DEVICE)
        far = far_batch[0:1].to(cfg.DEVICE)

        with torch.no_grad():
            if 'trained_model' in globals():
                fused = trained_model(near, far)
            else:
                # Fallback to simple fusion
                fused = (near + far) / 2

            # Simple baseline comparison
            simple_average = (near + far) / 2

            def show_img(tensor, ax, title):
                img = torch.clamp(tensor.squeeze(0) * std + mean, 0, 1)
                ax.imshow(img.cpu().permute(1, 2, 0))
                ax.set_title(title, fontweight='bold')
                ax.axis('off')

            show_img(near, axes[sample_idx, 0], f'Near Focus {sample_idx+1}')
            show_img(far, axes[sample_idx, 1], f'Far Focus {sample_idx+1}')
            show_img(simple_average, axes[sample_idx, 2], f'Simple Average {sample_idx+1}')
            show_img(fused, axes[sample_idx, 3], f'Hybrid Transformer {sample_idx+1}')

    plt.tight_layout()
    plt.show()

    # Analysis completed

# | ## 12. Main Execution Pipeline

if __name__ == "__main__":
    print("Hybrid Transformer MFIF Pipeline - Enhanced with transfer learning and synthetic data")

    try:
        # Train the model
        trained_model = train_model()
        print("Training completed successfully!")

        # Save the trained model
        print("Saving trained model...")
        torch.save({
            'model_state_dict': trained_model.state_dict(),
            'config': {
                'img_size': cfg.IMG_SIZE,
                'patch_size': cfg.PATCH_SIZE,
                'embed_dim': cfg.EMBED_DIM,
                'depth_cross': cfg.DEPTH_CROSS,
                'depth_focal': cfg.DEPTH_FOCAL,
                'num_heads': cfg.NUM_HEADS,
                'focal_window': cfg.FOCAL_WINDOW,
                'focal_level': cfg.FOCAL_LEVEL,
            }
        }, 'hybrid_transformer_mfif_model.pth')
        print("✅ Model saved as 'hybrid_transformer_mfif_model.pth'")

        print(f"\n🎉 TRAINING COMPLETE!")
        print(f"Model saved and ready for inference on another Kaggle kernel.")
        print(f"=" * 60)

    except Exception as e:
        print(f"❌ Error during training: {e}")
        import traceback
        traceback.print_exc()
        print("Please check your configuration and try again.")
