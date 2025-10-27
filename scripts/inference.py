# | # HybridTransformer Multi-Focus Image Fusion - Inference & Evaluation
# | This notebook loads a pre-trained HybridTransformer model and performs inference and evaluation.
# |
# | ## 🔗 Project Links
# | - **📁 Source Code**: [GitHub Repository](https://github.com/DivitMittal/HybridTransformer-MFIF)
# | - **🚀 Live Demo**: [HuggingFace Spaces](https://huggingface.co/spaces/divitmittal/HybridTransformer-MFIF)
# | - **🤗 Model Repository**: [HuggingFace Model](https://huggingface.co/divitmittal/HybridTransformer-MFIF)
# | - **📊 Kaggle Model**: [Kaggle Model Page](https://www.kaggle.com/models/divitmittal/hybridtransformer-model)
# | - **📊 Kaggle Notebook**: [Training Pipeline](https://www.kaggle.com/code/divitmittal/hybrid-transformer-mfif)
# | - **📊 Kaggle Inference/Evaluation Notebook**: [Inference & Evaluation](https://www.kaggle.com/code/divitmittal/hybridtransformer-mfif-inference-evaluation)
# | - **📦 Dataset**: [Lytro Multi-Focus Dataset on Kaggle](https://www.kaggle.com/datasets/divitmittal/lytro-multi-focal-images)

# | ## 1. Setup and Installation

#! pip install torch torchvision scikit-image tqdm matplotlib scipy opencv-python

# | ### Basic Python Libraries
from PIL import Image
import numpy as np
import os
import math
from pathlib import Path
import matplotlib.pyplot as plt

print("✅ Basic Python libraries imported successfully")
print(f"📦 NumPy version: {np.__version__}")
print(f"🖼️  Matplotlib backend: {plt.get_backend()}")

# -
# | ### Progress Bar Setup
try:
    from tqdm.notebook import tqdm

    print("✅ Using Jupyter notebook tqdm for enhanced progress bars")
    TQDM_TYPE = "notebook"
except ImportError:
    from tqdm import tqdm

    print("✅ Using standard tqdm for progress bars")
    TQDM_TYPE = "standard"

# -
# | ### PyTorch Deep Learning Framework
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torchvision.models as models

print("✅ PyTorch framework imported successfully")
print(f"🔥 PyTorch version: {torch.__version__}")
print(f"🎯 CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"🚀 GPU device: {torch.cuda.get_device_name(0)}")
    print(
        f"💾 GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB"
    )
else:
    print("💻 Running on CPU")

# -
# | ### Computer Vision Libraries
from skimage.metrics import structural_similarity as skimage_ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
import cv2

print("✅ Computer vision libraries loaded")
print("🔬 scikit-image: SSIM/PSNR metrics available")
print("🔬 OpenCV: Additional metrics support enabled")

# -
# | ### Environment Configuration
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

# Set up device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("\n🌟 INFERENCE ENVIRONMENT SETUP COMPLETE")
print("=" * 50)
print(f"🖥️  Computing device: {device}")
print(f"🐍 Python environment ready")
print(f"🔥 PyTorch {torch.__version__} configured")
print(f"📊 Progress tracking: {TQDM_TYPE}")
print("=" * 50)

# | ## 2. HybridTransformer Model Architecture


class ConvBlock(nn.Module):
    """Convolution block with batch normalization and ReLU."""

    def __init__(self, inplane, outplane):
        super(ConvBlock, self).__init__()
        self.padding = (1, 1, 1, 1)
        self.conv = nn.Conv2d(
            inplane, outplane, kernel_size=3, padding=0, stride=1, bias=False
        )
        self.bn = nn.BatchNorm2d(outplane)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        out = F.pad(x, self.padding, "replicate")
        out = self.conv(out)
        out = self.bn(out)
        out = self.relu(out)
        return out


class HybridTransformer(nn.Module):
    """
    Image Fusion CNN with pretrained ResNet-101 feature extractor.

    Supports three fusion schemes:
    - 0: MAX (for multi-focus, infrared-visual, medical images)
    - 1: SUM
    - 2: MEAN (for multi-exposure images)
    """

    def __init__(self, resnet, fuse_scheme=0):
        super(HybridTransformer, self).__init__()
        self.fuse_scheme = fuse_scheme
        self.conv2 = ConvBlock(64, 64)
        self.conv3 = ConvBlock(64, 64)
        self.conv4 = nn.Conv2d(64, 3, kernel_size=1, padding=0, stride=1, bias=True)

        # Initialize parameters
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2.0 / n))

        # Initialize conv1 with pretrained resnet101 and freeze
        for p in resnet.parameters():
            p.requires_grad = False
        self.conv1 = resnet.conv1
        self.conv1.stride = 1
        self.conv1.padding = (0, 0)

    def tensor_max(self, tensors):
        """Element-wise maximum across tensors."""
        max_tensor = None
        for i, tensor in enumerate(tensors):
            if i == 0:
                max_tensor = tensor
            else:
                max_tensor = torch.max(max_tensor, tensor)
        return max_tensor

    def tensor_sum(self, tensors):
        """Element-wise sum across tensors."""
        sum_tensor = None
        for i, tensor in enumerate(tensors):
            if i == 0:
                sum_tensor = tensor
            else:
                sum_tensor = sum_tensor + tensor
        return sum_tensor

    def tensor_mean(self, tensors):
        """Element-wise mean across tensors."""
        sum_tensor = None
        for i, tensor in enumerate(tensors):
            if i == 0:
                sum_tensor = tensor
            else:
                sum_tensor = sum_tensor + tensor
        return sum_tensor / len(tensors)

    def operate(self, operator, tensors):
        """Apply operator to each tensor."""
        return [operator(tensor) for tensor in tensors]

    def tensor_padding(self, tensors, padding=(1, 1, 1, 1), mode="constant", value=0):
        """Apply padding to each tensor."""
        return [F.pad(tensor, padding, mode=mode, value=value) for tensor in tensors]

    def forward(self, *tensors):
        """
        Forward pass through HybridTransformer.

        Args:
            *tensors: Variable number of input images (B, C, H, W)

        Returns:
            Fused image (B, C, H, W)
        """
        # Feature extraction
        outs = self.tensor_padding(
            tensors=tensors, padding=(3, 3, 3, 3), mode="replicate"
        )
        outs = self.operate(self.conv1, outs)
        outs = self.operate(self.conv2, outs)

        # Feature fusion
        if self.fuse_scheme == 0:  # MAX
            out = self.tensor_max(outs)
        elif self.fuse_scheme == 1:  # SUM
            out = self.tensor_sum(outs)
        elif self.fuse_scheme == 2:  # MEAN
            out = self.tensor_mean(outs)
        else:
            out = self.tensor_max(outs)

        # Feature reconstruction
        out = self.conv3(out)
        out = self.conv4(out)
        return out


print("✅ HybridTransformer model architecture defined")

# -
# | ## 3. Configuration for Inference


class InferenceConfig:
    """Configuration class for inference settings"""

    # Dataset and model paths
    DATA_ROOT = "datasets/lytro-multi-focal"
    MODEL_PATH = "models/model_max.pth"

    # Inference parameters
    BATCH_SIZE = 4
    FUSE_SCHEME = 0  # 0=MAX (multi-focus), 1=SUM, 2=MEAN (multi-exposure)

    # Normalization (ImageNet standard)
    MEAN = [0.485, 0.456, 0.406]
    STD = [0.229, 0.224, 0.225]

    # Device configuration
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    SEED = 42

    def __post_init__(self):
        """Validate configuration after initialization"""
        # Check for dataset path
        if not Path(self.DATA_ROOT).exists():
            alt_paths = [
                "../datasets/lytro-multi-focal",
                "./datasets/lytro-multi-focal",
                "datasets/lytro-multi-focal",
                "/kaggle/input/lytro-multi-focal-images",
            ]

            for alt_path in alt_paths:
                if Path(alt_path).exists():
                    self.DATA_ROOT = alt_path
                    print(f"🔄 Updated DATA_ROOT to: {self.DATA_ROOT}")
                    break
            else:
                print(f"⚠️  Warning: DATA_ROOT not found at {self.DATA_ROOT}")

        # Check for model path
        if not Path(self.MODEL_PATH).exists():
            alt_model_paths = [
                "models/model_max.pth",
                "kaggle-outputs/model_max.pth",
                "/kaggle/input/HybridTransformer-model/model_max.pth",
            ]

            for alt_path in alt_model_paths:
                if Path(alt_path).exists():
                    self.MODEL_PATH = alt_path
                    print(f"🔄 Updated MODEL_PATH to: {self.MODEL_PATH}")
                    break
            else:
                print(f"⚠️  Warning: MODEL_PATH not found at {self.MODEL_PATH}")


# Initialize configuration
cfg = InferenceConfig()
cfg.__post_init__()

print(f"\n⚙️  Inference configuration initialized:")
print(f"   📁 Data root: {cfg.DATA_ROOT}")
print(f"   📄 Model path: {cfg.MODEL_PATH}")
print(f"   📦 Batch size: {cfg.BATCH_SIZE}")
print(f"   🎯 Device: {cfg.DEVICE}")
print(f"   🔀 Fusion scheme: {['MAX', 'SUM', 'MEAN'][cfg.FUSE_SCHEME]}")

# -
# | ## 4. Dataset for Inference


class LytroInferenceDataset(Dataset):
    """Dataset for loading Lytro multi-focus image pairs"""

    def __init__(self, root_dir, transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.image_pairs = []

        # Load main series (lytro-XX-A.jpg, lytro-XX-B.jpg)
        for i in range(1, 21):  # lytro-01 to lytro-20
            near_path = self.root_dir / f"lytro-{i:02d}-A.jpg"
            far_path = self.root_dir / f"lytro-{i:02d}-B.jpg"

            if near_path.exists() and far_path.exists():
                self.image_pairs.append(
                    {
                        "near": str(near_path),
                        "far": str(far_path),
                        "id": f"lytro-{i:02d}",
                    }
                )

        print(f"📊 Loaded {len(self.image_pairs)} image pairs for inference")

    def __len__(self):
        return len(self.image_pairs)

    def __getitem__(self, idx):
        pair_info = self.image_pairs[idx]

        # Load images
        near_image = Image.open(pair_info["near"]).convert("RGB")
        far_image = Image.open(pair_info["far"]).convert("RGB")

        # Apply transforms
        if self.transform:
            near_image = self.transform(near_image)
            far_image = self.transform(far_image)

        return near_image, far_image


# -
# | ## 5. Model Loading


def load_HybridTransformer_model(model_path, config):
    """Load HybridTransformer model from checkpoint"""
    print(f"🔄 Loading HybridTransformer model from: {model_path}")

    # Check if model file exists
    if not os.path.exists(model_path):
        print(f"❌ Model file not found: {model_path}")
        return None

    try:
        # Create HybridTransformer model with pretrained ResNet-101
        print("📥 Loading pretrained ResNet-101...")
        resnet = models.resnet101(weights=models.ResNet101_Weights.IMAGENET1K_V1)

        print(
            f"🏗️  Creating HybridTransformer model (fusion scheme: {['MAX', 'SUM', 'MEAN'][config.FUSE_SCHEME]})..."
        )
        model = HybridTransformer(resnet, fuse_scheme=config.FUSE_SCHEME)

        # Load checkpoint
        print("📂 Loading model weights...")
        state_dict = torch.load(model_path, map_location=config.DEVICE)
        model.load_state_dict(state_dict)

        model.to(config.DEVICE)
        model.eval()

        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        print(f"✅ HybridTransformer model loaded successfully!")
        print(f"🧠 Total parameters: {total_params:,}")
        print(f"🎯 Trainable parameters: {trainable_params:,}")

        return model

    except Exception as e:
        print(f"❌ Error loading model: {str(e)}")
        import traceback

        traceback.print_exc()
        return None


# -
# | ## 6. Helper Functions


def denormalize(tensor, mean, std):
    """Denormalize tensor for visualization"""
    mean_t = torch.tensor(mean).view(3, 1, 1).to(tensor.device)
    std_t = torch.tensor(std).view(3, 1, 1).to(tensor.device)
    return torch.clamp(tensor * std_t + mean_t, 0, 1)


def create_pseudo_gt(near, far):
    """Create pseudo ground truth by averaging focused regions"""
    return (near + far) / 2.0


# -
# | ## 7. Comprehensive MFIF Metrics


class MFIFMetrics:
    """Comprehensive metrics for Multi-Focus Image Fusion evaluation"""

    def __init__(self):
        self.reset()

    def reset(self):
        """Reset all metric accumulations"""
        self.psnr_scores = []
        self.ssim_scores = []
        self.vif_scores = []
        self.qabf_scores = []
        self.spatial_freq_scores = []
        self.edge_intensity_scores = []
        self.mutual_info_scores = []

    def compute_psnr(self, pred, target):
        """Compute Peak Signal-to-Noise Ratio"""
        pred_np = pred.detach().cpu().numpy().transpose(1, 2, 0)
        target_np = target.detach().cpu().numpy().transpose(1, 2, 0)
        pred_np = np.clip(pred_np, 0, 1)
        target_np = np.clip(target_np, 0, 1)
        return psnr(target_np, pred_np, data_range=1.0)

    def compute_ssim(self, pred, target):
        """Compute Structural Similarity Index"""
        pred_np = pred.detach().cpu().numpy().transpose(1, 2, 0)
        target_np = target.detach().cpu().numpy().transpose(1, 2, 0)
        pred_np = np.clip(pred_np, 0, 1)
        target_np = np.clip(target_np, 0, 1)
        return skimage_ssim(target_np, pred_np, channel_axis=2, data_range=1.0)

    def compute_vif(self, pred, target):
        """Compute Visual Information Fidelity"""
        pred_gray = torch.mean(pred, dim=0).detach().cpu().numpy()
        target_gray = torch.mean(target, dim=0).detach().cpu().numpy()
        pred_gray = np.clip(pred_gray, 0, 1)
        target_gray = np.clip(target_gray, 0, 1)

        mu1 = cv2.GaussianBlur(pred_gray, (11, 11), 1.5)
        mu2 = cv2.GaussianBlur(target_gray, (11, 11), 1.5)
        mu1_sq = mu1 * mu1
        mu2_sq = mu2 * mu2
        mu1_mu2 = mu1 * mu2

        sigma1_sq = cv2.GaussianBlur(pred_gray * pred_gray, (11, 11), 1.5) - mu1_sq
        sigma2_sq = cv2.GaussianBlur(target_gray * target_gray, (11, 11), 1.5) - mu2_sq
        sigma12 = cv2.GaussianBlur(pred_gray * target_gray, (11, 11), 1.5) - mu1_mu2

        numerator = 4 * sigma12 * mu1_mu2
        denominator = (sigma1_sq + sigma2_sq) * (mu1_sq + mu2_sq)
        vif_map = numerator / (denominator + 1e-8)
        return np.mean(vif_map)

    def compute_qabf(self, fused, imageA, imageB):
        """Compute Quality Assessment Based on Fusion (gradient-based quality)"""
        fused_gray = torch.mean(fused, dim=0).detach().cpu().numpy()
        imageA_gray = torch.mean(imageA, dim=0).detach().cpu().numpy()
        imageB_gray = torch.mean(imageB, dim=0).detach().cpu().numpy()

        sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
        sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])

        def gradient_strength(img):
            gx = cv2.filter2D(img, -1, sobel_x)
            gy = cv2.filter2D(img, -1, sobel_y)
            return np.sqrt(gx**2 + gy**2)

        GA = gradient_strength(imageA_gray)
        GB = gradient_strength(imageB_gray)
        GF = gradient_strength(fused_gray)

        QAF = np.zeros_like(GA)
        QBF = np.zeros_like(GB)

        mask_A = GA >= GB
        mask_B = GB > GA

        QAF[mask_A] = GF[mask_A] / (GA[mask_A] + 1e-8)
        QBF[mask_B] = GF[mask_B] / (GB[mask_B] + 1e-8)

        LAF = np.where(mask_A, GA / (GA + GB + 1e-8), 0)
        LBF = np.where(mask_B, GB / (GA + GB + 1e-8), 0)

        QABF = np.sum(QAF * LAF + QBF * LBF) / np.sum(LAF + LBF + 1e-8)
        return QABF

    def compute_spatial_frequency(self, img):
        """Compute Spatial Frequency (measures image activity)"""
        img_gray = torch.mean(img, dim=0).detach().cpu().numpy()
        RF = np.mean(np.diff(img_gray, axis=1) ** 2)
        CF = np.mean(np.diff(img_gray, axis=0) ** 2)
        return np.sqrt(RF + CF)

    def compute_edge_intensity(self, img):
        """Compute Edge Intensity (measures sharpness)"""
        img_gray = torch.mean(img, dim=0).detach().cpu().numpy()
        sobel_x = cv2.Sobel(img_gray, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(img_gray, cv2.CV_64F, 0, 1, ksize=3)
        edge_intensity = np.sqrt(sobel_x**2 + sobel_y**2)
        return np.mean(edge_intensity)

    def compute_mutual_information(self, img1, img2):
        """Compute Mutual Information (measures information transfer)"""
        img1_gray = torch.mean(img1, dim=0).detach().cpu().numpy()
        img2_gray = torch.mean(img2, dim=0).detach().cpu().numpy()

        img1_int = (img1_gray * 255).astype(np.uint8)
        img2_int = (img2_gray * 255).astype(np.uint8)

        hist_2d, _, _ = np.histogram2d(img1_int.ravel(), img2_int.ravel(), bins=256)
        pxy = hist_2d / float(np.sum(hist_2d))
        px = np.sum(pxy, axis=1)
        py = np.sum(pxy, axis=0)
        px_py = px[:, None] * py[None, :]
        nzs = pxy > 0

        return np.sum(pxy[nzs] * np.log(pxy[nzs] / px_py[nzs]))

    def update(self, fused_batch, near_batch, far_batch, target_batch=None):
        """Update metrics with a batch of fused images"""
        batch_size = fused_batch.size(0)

        for i in range(batch_size):
            fused = fused_batch[i]
            near = near_batch[i]
            far = far_batch[i]

            if target_batch is not None:
                target = target_batch[i]
            else:
                target = (near + far) / 2

            self.psnr_scores.append(self.compute_psnr(fused, target))
            self.ssim_scores.append(self.compute_ssim(fused, target))
            self.vif_scores.append(self.compute_vif(fused, target))
            self.qabf_scores.append(self.compute_qabf(fused, near, far))
            self.spatial_freq_scores.append(self.compute_spatial_frequency(fused))
            self.edge_intensity_scores.append(self.compute_edge_intensity(fused))

            mi_near = self.compute_mutual_information(fused, near)
            mi_far = self.compute_mutual_information(fused, far)
            self.mutual_info_scores.append((mi_near + mi_far) / 2)

    def compute(self):
        """Compute final aggregated metrics"""
        metrics = {
            "PSNR": np.mean(self.psnr_scores),
            "SSIM": np.mean(self.ssim_scores),
            "VIF": np.mean(self.vif_scores),
            "QABF": np.mean(self.qabf_scores),
            "SF": np.mean(self.spatial_freq_scores),
            "EI": np.mean(self.edge_intensity_scores),
            "MI": np.mean(self.mutual_info_scores),
            "PSNR_std": np.std(self.psnr_scores),
            "SSIM_std": np.std(self.ssim_scores),
        }
        return metrics


print("✅ Metrics class defined")

# -
# | ## 8. Evaluation Functions


def evaluate_model(model, data_loader, config):
    """Evaluate model performance with comprehensive MFIF metrics"""
    model.eval()
    metrics_tracker = MFIFMetrics()

    print("🔬 Starting comprehensive model evaluation...")
    print("   📊 Computing: PSNR, SSIM, VIF, QABF, SF, EI, MI")

    with torch.no_grad():
        for batch_idx, (near, far) in enumerate(tqdm(data_loader, desc="Evaluating")):
            near, far = near.to(config.DEVICE), far.to(config.DEVICE)

            # Model inference - HybridTransformer takes two inputs
            fused = model(near, far)

            # Denormalize for metrics calculation
            fused_denorm = denormalize(fused, config.MEAN, config.STD)
            near_denorm = denormalize(near, config.MEAN, config.STD)
            far_denorm = denormalize(far, config.MEAN, config.STD)

            # Update metrics
            metrics_tracker.update(fused_denorm, near_denorm, far_denorm)

    # Compute final metrics
    final_metrics = metrics_tracker.compute()

    print(f"\n📊 Comprehensive Evaluation Results:")
    print(f"   ┌─ Fidelity Metrics ─────────────")
    print(
        f"   │ • PSNR: {final_metrics['PSNR']:.2f} ± {final_metrics['PSNR_std']:.2f} dB"
    )
    print(f"   │ • SSIM: {final_metrics['SSIM']:.4f} ± {final_metrics['SSIM_std']:.4f}")
    print(f"   │ • VIF:  {final_metrics['VIF']:.4f}")
    print(f"   ├─ Fusion Quality Metrics ──────")
    print(f"   │ • QABF: {final_metrics['QABF']:.4f} (gradient preservation)")
    print(f"   │ • MI:   {final_metrics['MI']:.4f} (information transfer)")
    print(f"   ├─ Image Quality Metrics ───────")
    print(f"   │ • SF:   {final_metrics['SF']:.4f} (spatial frequency)")
    print(f"   │ • EI:   {final_metrics['EI']:.4f} (edge intensity)")
    print(f"   └────────────────────────────────")

    return final_metrics


def visualize_inference_results(model, data_loader, config, num_samples=4):
    """Visualize model inference results"""
    model.eval()

    print("🎨 Generating inference visualizations...")

    # Get sample data
    sample_batch = next(iter(data_loader))
    near_batch, far_batch = sample_batch[0][:num_samples].to(
        config.DEVICE
    ), sample_batch[1][:num_samples].to(config.DEVICE)

    with torch.no_grad():
        # Generate fusion results
        fused_batch = model(near_batch, far_batch)

        # Create visualization
        fig, axes = plt.subplots(3, num_samples, figsize=(4 * num_samples, 12))
        fig.suptitle(
            "🎯 HybridTransformer Multi-Focus Image Fusion: Inference Results",
            fontsize=16,
            fontweight="bold",
        )

        # Denormalization for display
        def denorm_and_show(tensor, ax, title):
            img = denormalize(tensor, config.MEAN, config.STD)
            ax.imshow(img.cpu().permute(1, 2, 0))
            ax.set_title(title, fontweight="bold", fontsize=12)
            ax.axis("off")

        for i in range(num_samples):
            denorm_and_show(near_batch[i], axes[0, i], f"Near Focus {i+1}")
            denorm_and_show(far_batch[i], axes[1, i], f"Far Focus {i+1}")
            denorm_and_show(fused_batch[i], axes[2, i], f"Fused Result {i+1}")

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
    near, far = sample_batch[0][:2].to(config.DEVICE), sample_batch[1][:2].to(
        config.DEVICE
    )

    with torch.no_grad():
        # Generate different fusion methods
        HybridTransformer_fusion = model(near, far)
        simple_average = (near + far) / 2

        # Create comparison visualization
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        fig.suptitle(
            "🎯 Multi-Focus Image Fusion Comparison", fontsize=16, fontweight="bold"
        )

        def show_img(tensor, ax, title):
            img = denormalize(tensor.squeeze(0), config.MEAN, config.STD)
            ax.imshow(img.cpu().permute(1, 2, 0))
            ax.set_title(title, fontweight="bold")
            ax.axis("off")

        for sample_idx in range(2):
            show_img(
                near[sample_idx], axes[sample_idx, 0], f"Near Focus {sample_idx+1}"
            )
            show_img(far[sample_idx], axes[sample_idx, 1], f"Far Focus {sample_idx+1}")
            show_img(
                simple_average[sample_idx],
                axes[sample_idx, 2],
                f"Simple Average {sample_idx+1}",
            )
            show_img(
                HybridTransformer_fusion[sample_idx],
                axes[sample_idx, 3],
                f"HybridTransformer-MAX {sample_idx+1}",
            )

        plt.tight_layout()
        plt.show()

    print("✅ Comparison complete!")


# -
# | ## 9. Main Inference Pipeline

if __name__ == "__main__":
    print("=" * 80)
    print("🔬 HybridTransformer MULTI-FOCUS IMAGE FUSION - INFERENCE PIPELINE")
    print("=" * 80)

    try:
        # Set random seeds for reproducibility
        torch.manual_seed(cfg.SEED)
        np.random.seed(cfg.SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(cfg.SEED)

        print(f"🎲 Random seed set to: {cfg.SEED}")

        # Create inference transform
        inference_transform = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize(mean=cfg.MEAN, std=cfg.STD)]
        )

        # Create inference dataset and dataloader
        print("\n📊 Creating inference dataset...")
        inference_dataset = LytroInferenceDataset(
            root_dir=cfg.DATA_ROOT, transform=inference_transform
        )

        inference_loader = DataLoader(
            inference_dataset,
            batch_size=cfg.BATCH_SIZE,
            shuffle=False,
            num_workers=0,  # Disabled to avoid NumPy compatibility issues
            pin_memory=torch.cuda.is_available(),
        )

        print(f"✅ Inference dataset ready: {len(inference_dataset)} samples")

        # Load HybridTransformer model
        print("\n🔄 Loading HybridTransformer model...")
        model = load_HybridTransformer_model(cfg.MODEL_PATH, cfg)

        if model is None:
            print("❌ Could not load HybridTransformer model. Exiting...")
            exit(1)

        # Run evaluation
        print("\n🔬 Running model evaluation...")
        metrics_results = evaluate_model(model, inference_loader, cfg)

        # Generate visualizations
        print("\n🎨 Generating visualizations...")
        fused_examples = visualize_inference_results(model, inference_loader, cfg)
        create_fusion_comparison(model, inference_loader, cfg)

        # Create final summary
        print(f"\n🎊 INFERENCE COMPLETE!")
        print(f"=" * 80)

        # Final summary visualization
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle(
            "🎊 HybridTransformer Inference Summary", fontsize=18, fontweight="bold"
        )

        # 1. Fidelity Metrics
        fidelity_metrics = ["PSNR (dB)", "SSIM × 100", "VIF × 100"]
        fidelity_values = [
            metrics_results["PSNR"],
            metrics_results["SSIM"] * 100,
            metrics_results["VIF"] * 100,
        ]
        axes[0, 0].bar(
            fidelity_metrics,
            fidelity_values,
            color=["#2E86AB", "#A23B72", "#F18F01"],
            alpha=0.8,
        )
        axes[0, 0].set_title("Fidelity Metrics", fontweight="bold", fontsize=14)
        axes[0, 0].set_ylabel("Score")
        axes[0, 0].grid(axis="y", alpha=0.3)

        for i, v in enumerate(fidelity_values):
            axes[0, 0].text(
                i,
                v + max(fidelity_values) * 0.02,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontweight="bold",
            )

        # 2. Fusion Quality Metrics
        fusion_metrics = ["QABF", "MI", "SF × 10"]
        fusion_values = [
            metrics_results["QABF"],
            metrics_results["MI"],
            metrics_results["SF"] * 10,
        ]
        axes[0, 1].bar(
            fusion_metrics,
            fusion_values,
            color=["#06A77D", "#D4A5A5", "#9B59B6"],
            alpha=0.8,
        )
        axes[0, 1].set_title("Fusion Quality Metrics", fontweight="bold", fontsize=14)
        axes[0, 1].set_ylabel("Score")
        axes[0, 1].grid(axis="y", alpha=0.3)

        for i, v in enumerate(fusion_values):
            axes[0, 1].text(
                i,
                v + max(fusion_values) * 0.02,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontweight="bold",
            )

        # 3. Model Summary
        axes[1, 0].axis("off")
        model_summary = f"""🎯 MODEL SUMMARY:

🚀 Architecture:
  • HybridTransformer (Image Fusion CNN)
  • ResNet-101 Feature Extractor
  • Fusion Scheme: {['MAX', 'SUM', 'MEAN'][cfg.FUSE_SCHEME]}
  • Parameters: {sum(p.numel() for p in model.parameters()):,}

📊 Dataset:
  • Inference samples: {len(inference_dataset)}
  • Lytro Multi-Focus Dataset

🏆 Key Metrics:
  • PSNR: {metrics_results['PSNR']:.2f} dB
  • SSIM: {metrics_results['SSIM']:.4f}
  • QABF: {metrics_results['QABF']:.4f}
  • Quality: {'🟢 Excellent' if metrics_results['PSNR'] > 25 else '🟡 Good'}
        """

        axes[1, 0].text(
            0.05,
            0.95,
            model_summary,
            transform=axes[1, 0].transAxes,
            fontsize=10,
            verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="lightblue", alpha=0.8),
        )

        # 4. Sample Fusion Result
        if len(fused_examples) > 0:
            sample_result = denormalize(fused_examples[0], cfg.MEAN, cfg.STD).cpu()
            axes[1, 1].imshow(sample_result.permute(1, 2, 0))
            axes[1, 1].set_title("Sample Fusion Result", fontweight="bold", fontsize=14)
            axes[1, 1].axis("off")

        plt.tight_layout()
        plt.show()

        # Print comprehensive results
        print(f"\n🎯 Final Performance Summary:")
        print(f"   📊 PSNR: {metrics_results['PSNR']:.2f} dB")
        print(f"   📊 SSIM: {metrics_results['SSIM']:.4f}")
        print(f"   📊 VIF:  {metrics_results['VIF']:.4f}")
        print(f"   📊 QABF: {metrics_results['QABF']:.4f}")
        print(f"   📊 MI:   {metrics_results['MI']:.4f}")
        print(f"   📊 SF:   {metrics_results['SF']:.4f}")
        print(f"   📊 EI:   {metrics_results['EI']:.4f}")
        print(
            f"✅ Model Status: {'Ready for Production!' if metrics_results['PSNR'] > 20 and metrics_results['SSIM'] > 0.6 else 'Consider Further Training'}"
        )
        print(f"=" * 80)

    except Exception as e:
        print(f"\n❌ INFERENCE FAILED: {str(e)}")
        print(f"=" * 50)

        import traceback

        print(f"\n📋 Full Error Traceback:")
        print(f"-" * 50)
        traceback.print_exc()
        print(f"-" * 50)
