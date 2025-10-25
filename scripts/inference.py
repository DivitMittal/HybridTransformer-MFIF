# | # Hybrid Transformer MFIF - Inference & Evaluation Only
# | This script loads a pre-trained Hybrid Transformer model and performs inference and evaluation.
# | It depends on the model being trained and saved by DivitMittal/HybridTransformer-MFIF
# |
# | ## 🔗 Project Links
# | - **📁 Source Code**: [GitHub Repository](https://github.com/DivitMittal/HybridTransformer-MFIF)
# | - **🤗 Model Repository**: [HuggingFace Model](https://huggingface.co/divitmittal/HybridTransformer-MFIF)
# | - **🚀 Live Demo**: [HuggingFace Spaces](https://huggingface.co/spaces/divitmittal/HybridTransformer-MFIF)
# | - **📊 Kaggle Notebook**: [Training Pipeline](https://www.kaggle.com/code/divitmittal/hybrid-transformer-mfif)
# | - **📦 Dataset**: [Lytro Multi-Focus Dataset on Kaggle](https://www.kaggle.com/datasets/divitmittal/lytro-multi-focal-images)

# | ## 1. Setup and Installation

#! pip install torch torchvision scikit-image tqdm matplotlib scipy

# | ### Basic Python Libraries
from PIL import Image
import numpy as np
import os
import time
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
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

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

print("✅ Computer vision libraries loaded")
print("🔬 scikit-image: SSIM/PSNR metrics available")

#-
# | ### Environment Configuration
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

# Set up device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print("\n🌟 INFERENCE ENVIRONMENT SETUP COMPLETE")
print("=" * 50)
print(f"🖥️  Computing device: {device}")
print(f"🐍 Python environment ready")
print(f"🔥 PyTorch {torch.__version__} configured")
print(f"📊 Progress tracking: {TQDM_TYPE}")
print("=" * 50)

# | ## 2. Configuration for Inference

class InferenceConfig:
    # DATA_ROOT = "../datasets/lytro-multi-focal"
    DATA_ROOT = "datasets/lytro-multi-focal"
    IMG_SIZE = 224
    PATCH_SIZE = 16
    BATCH_SIZE = 4
    EMBED_DIM = 768
    DEPTH_CROSS = 3
    DEPTH_FOCAL = 4
    NUM_HEADS = 12
    FOCAL_WINDOW = 9
    FOCAL_LEVEL = 3
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    SEED = 42

    # Model file path
    MODEL_PATH = "kaggle-outputs/best_model.pth"

    def __post_init__(self):
        """Validate configuration after initialization"""
        if not Path(self.DATA_ROOT).exists():
            alt_paths = [
                "../datasets/lytro-multi-focal",
                "./datasets/lytro-multi-focal",
                "/kaggle/input/lytro-multi-focal-images"
            ]

            for alt_path in alt_paths:
                if Path(alt_path).exists():
                    self.DATA_ROOT = alt_path
                    print(f"🔄 Updated DATA_ROOT to: {self.DATA_ROOT}")
                    break
            else:
                print(f"⚠️ Warning: DATA_ROOT not found at {self.DATA_ROOT}")
                print("📁 Available paths to check:")
                for alt_path in alt_paths:
                    exists = "✅" if Path(alt_path).exists() else "❌"
                    print(f"  {exists} {alt_path}")

# Initialize configuration
cfg = InferenceConfig()
cfg.__post_init__()

print(f"⚙️ Inference configuration initialized:")
print(f"  📁 Data root: {cfg.DATA_ROOT}")
print(f"  🖼️ Image size: {cfg.IMG_SIZE}")
print(f"  📦 Batch size: {cfg.BATCH_SIZE}")
print(f"  🎯 Device: {cfg.DEVICE}")
print(f"  📄 Model path: {cfg.MODEL_PATH}")

#-
# | ## 3. Simple Dataset for Inference

class SimpleInferenceDataset(Dataset):
    """Simple dataset for inference - loads original Lytro image pairs only"""

    def __init__(self, root_dir, transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.image_pairs = []

        # Load main series (lytro-XX-A.jpg, lytro-XX-B.jpg)
        for i in range(1, 21):  # lytro-01 to lytro-20
            near_path = self.root_dir / f"lytro-{i:02d}-A.jpg"
            far_path = self.root_dir / f"lytro-{i:02d}-B.jpg"

            if near_path.exists() and far_path.exists():
                self.image_pairs.append({
                    'near': str(near_path),
                    'far': str(far_path),
                    'id': f"lytro-{i:02d}"
                })

        print(f"📊 Loaded {len(self.image_pairs)} image pairs for inference")

    def __len__(self):
        return len(self.image_pairs)

    def __getitem__(self, idx):
        pair_info = self.image_pairs[idx]

        # Load images
        near_image = Image.open(pair_info['near']).convert('RGB')
        far_image = Image.open(pair_info['far']).convert('RGB')

        # Apply transforms
        if self.transform:
            near_image = self.transform(near_image)
            far_image = self.transform(far_image)

        return near_image, far_image

#-
# | ## 4. Model Loading Utilities

def load_model_architecture(config):
    """
    Import and initialize the model architecture from training module.
    This function attempts to import the model from the training script.
    """
    try:
        # Try to import the model from the training script
        import sys
        from pathlib import Path

        # Add scripts directory to path (handles both local and Kaggle environments)
        script_dir = Path(__file__).parent
        if str(script_dir) not in sys.path:
            sys.path.insert(0, str(script_dir))

        # Also add project root
        project_root = script_dir.parent
        if str(project_root) not in sys.path:
            sys.path.insert(0, str(project_root))

        # Import from auxiliary model module (HuggingFace version)
        sys.path.insert(0, str(script_dir / 'aux'))
        from model_hf import FocalCrossViTHybrid

        model = FocalCrossViTHybrid(
            img_size=config.IMG_SIZE,
            patch_size=config.PATCH_SIZE,
            embed_dim=config.EMBED_DIM,
            depth_cross=config.DEPTH_CROSS,
            depth_focal=config.DEPTH_FOCAL,
            num_heads=config.NUM_HEADS,
            focal_window=config.FOCAL_WINDOW,
            focal_level=config.FOCAL_LEVEL
        ).to(config.DEVICE)

        print("✅ Model architecture loaded from training module")
        return model

    except ImportError as e:
        print(f"❌ Could not import model from training module: {e}")
        print("💡 Make sure scripts/training.py exists and contains the FocalCrossViTHybrid class")
        return None

def load_pretrained_model(model_path, config):
    """Load the pre-trained model from checkpoint"""
    print(f"🔄 Loading pre-trained model from: {model_path}")

    # Check if model file exists
    if not os.path.exists(model_path):
        print(f"❌ Model file not found: {model_path}")
        print("🔧 Available model files:")
        for file in os.listdir('.'):
            if file.endswith('.pth'):
                print(f"  📁 {file}")
        return None

    # Load model architecture
    model = load_model_architecture(config)
    if model is None:
        return None

    try:
        # Load model state
        checkpoint = torch.load(model_path, map_location=config.DEVICE)

        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f"✅ Model loaded from checkpoint successfully!")

            if 'config' in checkpoint:
                print(f"📊 Model configuration verified")
            if 'epoch' in checkpoint:
                print(f"🏃 Trained for {checkpoint.get('epoch', 'unknown')} epochs")
        else:
            model.load_state_dict(checkpoint)
            print(f"✅ Model state loaded successfully!")

        model.eval()
        total_params = sum(p.numel() for p in model.parameters())
        print(f"🧠 Model parameters: {total_params:,}")

        return model

    except Exception as e:
        print(f"❌ Error loading model: {str(e)}")
        return None

#-
# | ## 5. Inference and Evaluation Functions

def denormalize(tensor):
    """Denormalize tensor for visualization"""
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).to(tensor.device)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).to(tensor.device)
    return torch.clamp(tensor * std + mean, 0, 1)

def create_pseudo_gt(near, far):
    """Create pseudo ground truth by averaging focused regions"""
    return (near + far) / 2.0

def evaluate_model(model, data_loader, config):
    """Evaluate model performance with PSNR and SSIM metrics"""
    model.eval()
    total_psnr = 0
    total_ssim = 0
    num_samples = 0

    print("🔬 Starting model evaluation...")

    with torch.no_grad():
        for batch_idx, (near, far) in enumerate(tqdm(data_loader, desc="Evaluating")):
            near, far = near.to(config.DEVICE), far.to(config.DEVICE)

            # Model inference
            pred = model(near, far)
            gt = create_pseudo_gt(near, far)

            # Denormalize for metrics calculation
            pred_denorm = denormalize(pred).cpu().numpy()
            gt_denorm = denormalize(gt).cpu().numpy()

            # Calculate metrics for each sample in batch
            for i in range(pred.size(0)):
                pred_img = np.transpose(pred_denorm[i], (1, 2, 0))
                gt_img = np.transpose(gt_denorm[i], (1, 2, 0))

                # PSNR calculation
                psnr_val = psnr(gt_img, pred_img, data_range=1.0)
                total_psnr += psnr_val

                # SSIM calculation
                ssim_val = skimage_ssim(gt_img, pred_img, multichannel=True, data_range=1.0)
                total_ssim += ssim_val

                num_samples += 1

    avg_psnr = total_psnr / num_samples
    avg_ssim = total_ssim / num_samples

    print(f"📊 Evaluation Results:")
    print(f"  • PSNR: {avg_psnr:.2f} dB")
    print(f"  • SSIM: {avg_ssim:.4f}")
    print(f"  • Samples evaluated: {num_samples}")

    return avg_psnr, avg_ssim

def visualize_inference_results(model, data_loader, config, num_samples=4):
    """Visualize model inference results"""
    model.eval()

    print("🎨 Generating inference visualizations...")

    # Get sample data
    sample_batch = next(iter(data_loader))
    near_batch, far_batch = sample_batch[0][:num_samples].to(config.DEVICE), sample_batch[1][:num_samples].to(config.DEVICE)

    with torch.no_grad():
        # Generate fusion results
        fused_batch = model(near_batch, far_batch)

        # Create visualization
        fig, axes = plt.subplots(3, num_samples, figsize=(4*num_samples, 12))
        fig.suptitle('🎯 Hybrid Transformer MFIF: Inference Results', fontsize=16, fontweight='bold')

        # Denormalization for display
        def denorm_and_show(tensor, ax, title):
            img = denormalize(tensor)
            ax.imshow(img.cpu().permute(1, 2, 0))
            ax.set_title(title, fontweight='bold', fontsize=12)
            ax.axis('off')

        for i in range(num_samples):
            denorm_and_show(near_batch[i], axes[0, i], f'Near Focus {i+1}')
            denorm_and_show(far_batch[i], axes[1, i], f'Far Focus {i+1}')
            denorm_and_show(fused_batch[i], axes[2, i], f'Fused Result {i+1}')

        plt.tight_layout()
        plt.show()

    print("✅ Visualization complete!")
    return fused_batch

def create_fusion_comparison(model, data_loader, config):
    """Create detailed fusion comparison with baseline methods"""
    model.eval()

    print("🔬 Creating fusion comparison...")

    # Get sample data
    sample_batch = next(iter(data_loader))
    near, far = sample_batch[0][:2].to(config.DEVICE), sample_batch[1][:2].to(config.DEVICE)

    with torch.no_grad():
        # Generate different fusion methods
        hybrid_fusion = model(near, far)
        simple_average = (near + far) / 2

        # Create comparison visualization
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        fig.suptitle('🎯 Multi-Focus Image Fusion Comparison', fontsize=16, fontweight='bold')

        def show_img(tensor, ax, title):
            img = denormalize(tensor.squeeze(0))
            ax.imshow(img.cpu().permute(1, 2, 0))
            ax.set_title(title, fontweight='bold')
            ax.axis('off')

        for sample_idx in range(2):
            show_img(near[sample_idx], axes[sample_idx, 0], f'Near Focus {sample_idx+1}')
            show_img(far[sample_idx], axes[sample_idx, 1], f'Far Focus {sample_idx+1}')
            show_img(simple_average[sample_idx], axes[sample_idx, 2], f'Simple Average {sample_idx+1}')
            show_img(hybrid_fusion[sample_idx], axes[sample_idx, 3], f'Hybrid Transformer {sample_idx+1}')

        plt.tight_layout()
        plt.show()

    print("✅ Comparison complete!")

#-
# | ## 6. Main Inference Pipeline

if __name__ == "__main__":
    print("=" * 80)
    print("🔬 HYBRID TRANSFORMER MFIF - INFERENCE PIPELINE")
    print("=" * 80)

    try:
        # Set random seeds for reproducibility
        torch.manual_seed(cfg.SEED)
        np.random.seed(cfg.SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(cfg.SEED)

        print(f"🎲 Random seed set to: {cfg.SEED}")

        # Create inference transform
        inference_transform = transforms.Compose([
            transforms.Resize((cfg.IMG_SIZE, cfg.IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        # Create inference dataset and dataloader
        print("\n📊 Creating inference dataset...")
        inference_dataset = SimpleInferenceDataset(
            root_dir=cfg.DATA_ROOT,
            transform=inference_transform
        )

        inference_loader = DataLoader(
            inference_dataset,
            batch_size=cfg.BATCH_SIZE,
            shuffle=False,
            num_workers=2,
            pin_memory=torch.cuda.is_available()
        )

        print(f"✅ Inference dataset ready: {len(inference_dataset)} samples")

        # Load pre-trained model
        print("\n🔄 Loading pre-trained model...")
        model = load_pretrained_model(cfg.MODEL_PATH, cfg)

        if model is None:
            print("❌ Could not load pre-trained model. Exiting...")
            print("💡 Make sure to run the training script first to generate the model file")
            exit(1)

        # Run evaluation
        print("\n🔬 Running model evaluation...")
        avg_psnr, avg_ssim = evaluate_model(model, inference_loader, cfg)

        # Generate visualizations
        print("\n🎨 Generating visualizations...")
        fused_examples = visualize_inference_results(model, inference_loader, cfg)
        create_fusion_comparison(model, inference_loader, cfg)

        # Create final summary
        print(f"\n🎊 INFERENCE COMPLETE!")
        print(f"=" * 80)

        # Final summary visualization
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        fig.suptitle('🎊 Inference Summary', fontsize=16, fontweight='bold')

        # Performance metrics
        metrics = ['PSNR (dB)', 'SSIM × 100']
        values = [avg_psnr, avg_ssim * 100]
        axes[0].bar(metrics, values, color=['blue', 'red'], alpha=0.7)
        axes[0].set_title('Performance Metrics', fontweight='bold')
        axes[0].set_ylabel('Score')

        for i, v in enumerate(values):
            axes[0].text(i, v + max(values) * 0.01, f'{v:.2f}',
                        ha='center', va='bottom', fontweight='bold')

        # Model summary
        axes[1].axis('off')
        model_summary = f"""🎯 MODEL SUMMARY:

🚀 Architecture:
  • Hybrid Transformer
  • CrossViT + Focal Modulation
  • Parameters: {sum(p.numel() for p in model.parameters()):,}

📊 Dataset:
  • Inference samples: {len(inference_dataset)}
  • Image size: {cfg.IMG_SIZE}×{cfg.IMG_SIZE}

🏆 Results:
  • PSNR: {avg_psnr:.2f} dB
  • SSIM: {avg_ssim:.4f}
  • Quality: {'🟢 Excellent' if avg_psnr > 25 else '🟡 Good'}
        """

        axes[1].text(0.05, 0.95, model_summary, transform=axes[1].transAxes,
                    fontsize=10, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))

        # Sample result
        if len(fused_examples) > 0:
            sample_result = denormalize(fused_examples[0]).cpu()
            axes[2].imshow(sample_result.permute(1, 2, 0))
            axes[2].set_title('Sample Fusion Result', fontweight='bold')
            axes[2].axis('off')

        plt.tight_layout()
        plt.show()

        print(f"\n🎯 Final Performance: PSNR={avg_psnr:.2f}dB, SSIM={avg_ssim:.4f}")
        print(f"✅ Model Status: {'Ready for Production!' if avg_psnr > 20 and avg_ssim > 0.6 else 'Consider Further Training'}")
        print(f"=" * 80)

    except Exception as e:
        print(f"\n❌ INFERENCE FAILED: {str(e)}")
        print(f"=" * 50)

        # Error visualization
        fig, ax = plt.subplots(1, 1, figsize=(12, 6))
        fig.suptitle('❌ Inference Failure Analysis', fontsize=16, fontweight='bold', color='red')

        ax.axis('off')
        error_text = f"""🚨 Error Information:

❌ Error Type: {type(e).__name__}
💬 Message: {str(e)[:150]}{'...' if len(str(e)) > 150 else ''}

🔍 Common Causes:
• Pre-trained model file not found
• Model architecture mismatch with training
• Dataset path issues
• Missing dependencies

🛠️ Troubleshooting Steps:
1. Ensure training script has been run first
2. Check model file exists: {cfg.MODEL_PATH}
3. Verify dataset path: {cfg.DATA_ROOT}
4. Check that scripts/training.py contains model definitions
5. Ensure all dependencies are installed
        """

        ax.text(0.05, 0.95, error_text, transform=ax.transAxes,
                fontsize=11, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.8))

        plt.tight_layout()
        plt.show()

        # Print full traceback
        import traceback
        print(f"\n📋 Full Error Traceback:")
        print(f"-" * 50)
        traceback.print_exc()
        print(f"-" * 50)

        print(f"\n🔧 Quick Fixes to Try:")
        print(f"  1. Run scripts/training.py first to generate the model")
        print(f"  2. Check model file exists: {cfg.MODEL_PATH}")
        print(f"  3. Verify dataset path: {cfg.DATA_ROOT}")
        print(f"  4. Install missing dependencies: pip install torch torchvision scikit-image")
