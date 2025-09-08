import torch
from torchvision import transforms
from PIL import Image
import numpy as np
import argparse
import os
from model import create_model
from metrics import MFIFMetrics, FusionQualityAssessment
import matplotlib.pyplot as plt


def load_model(checkpoint_path, device, img_size=224):
    model = create_model(img_size=img_size)

    checkpoint = torch.load(checkpoint_path, map_location=device)

    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    if any(key.startswith("module.") for key in state_dict.keys()):
        state_dict = {
            key.replace("module.", ""): value for key, value in state_dict.items()
        }

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    return model


def preprocess_image(image_path, img_size=224):
    transform = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    image = Image.open(image_path).convert("RGB")
    return transform(image).unsqueeze(0)


def denormalize(tensor):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    if tensor.is_cuda:
        mean = mean.cuda()
        std = std.cuda()

    denorm_tensor = tensor * std + mean
    return torch.clamp(denorm_tensor, 0, 1)


def save_result(tensor, output_path):
    if tensor.dim() == 4:
        tensor = tensor.squeeze(0)

    tensor = denormalize(tensor)

    image_np = tensor.detach().cpu().numpy().transpose(1, 2, 0)
    image_np = (image_np * 255).astype(np.uint8)

    image_pil = Image.fromarray(image_np)
    image_pil.save(output_path)

    return image_np


def create_comparison_grid(near_path, far_path, fused_tensor, output_path):
    near_img = np.array(Image.open(near_path).convert("RGB"))
    far_img = np.array(Image.open(far_path).convert("RGB"))

    fused_img = save_result(fused_tensor.clone(), "temp_fused.jpg")
    fused_img = np.array(Image.open("temp_fused.jpg"))

    fig, axes = plt.subplots(2, 2, figsize=(12, 12))

    axes[0, 0].imshow(near_img)
    axes[0, 0].set_title("Near Focus Input", fontsize=14)
    axes[0, 0].axis("off")

    axes[0, 1].imshow(far_img)
    axes[0, 1].set_title("Far Focus Input", fontsize=14)
    axes[0, 1].axis("off")

    axes[1, 0].imshow(fused_img)
    axes[1, 0].set_title("Fused Output", fontsize=14)
    axes[1, 0].axis("off")

    axes[1, 1].axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    if os.path.exists("temp_fused.jpg"):
        os.remove("temp_fused.jpg")


def inference_single_pair(model, near_path, far_path, output_dir, device, img_size=224):
    near_tensor = preprocess_image(near_path, img_size).to(device)
    far_tensor = preprocess_image(far_path, img_size).to(device)

    with torch.no_grad():
        fused_tensor = model(near_tensor, far_tensor)
        fused_tensor = torch.clamp(fused_tensor, 0, 1)

    os.makedirs(output_dir, exist_ok=True)

    base_name = os.path.splitext(os.path.basename(near_path))[0]
    fused_path = os.path.join(output_dir, f"{base_name}_fused.jpg")
    comparison_path = os.path.join(output_dir, f"{base_name}_comparison.jpg")

    save_result(fused_tensor, fused_path)
    create_comparison_grid(near_path, far_path, fused_tensor, comparison_path)

    metrics = MFIFMetrics()
    metrics.update(fused_tensor, near_tensor, far_tensor)
    metric_results = metrics.compute()

    qa = FusionQualityAssessment()
    quality_results = qa.comprehensive_assessment(fused_tensor, near_tensor, far_tensor)

    print(f"Results for {base_name}:")
    print(f"  PSNR: {metric_results['PSNR']:.3f}")
    print(f"  SSIM: {metric_results['SSIM']:.3f}")
    print(f"  VIF: {metric_results['VIF']:.3f}")
    print(f"  QABF: {metric_results['QABF']:.3f}")
    print(f"  Focus Transfer: {quality_results['focus_transfer']:.3f}")
    print(f"  Detail Preservation: {quality_results['detail_preservation']:.3f}")
    print(f"  Overall Quality: {quality_results['overall_quality']:.3f}")
    print("-" * 50)

    return metric_results, quality_results


def inference_dataset(model, dataset_path, output_dir, device, img_size=224):
    all_metrics = []
    all_qualities = []

    for i in range(1, 21):
        near_path = os.path.join(dataset_path, f"lytro-{i:02d}-A.jpg")
        far_path = os.path.join(dataset_path, f"lytro-{i:02d}-B.jpg")

        if os.path.exists(near_path) and os.path.exists(far_path):
            metrics, quality = inference_single_pair(
                model, near_path, far_path, output_dir, device, img_size
            )
            all_metrics.append(metrics)
            all_qualities.append(quality)

    triple_series_path = os.path.join(dataset_path, "Triple Series")
    if os.path.exists(triple_series_path):
        for i in range(1, 5):
            near_path = os.path.join(triple_series_path, f"lytro-{i:02d}-A.jpg")
            far_path = os.path.join(triple_series_path, f"lytro-{i:02d}-B.jpg")

            if os.path.exists(near_path) and os.path.exists(far_path):
                metrics, quality = inference_single_pair(
                    model,
                    near_path,
                    far_path,
                    os.path.join(output_dir, "triple_series"),
                    device,
                    img_size,
                )
                all_metrics.append(metrics)
                all_qualities.append(quality)

    if all_metrics:
        avg_metrics = {}
        for key in all_metrics[0].keys():
            if not key.endswith("_std"):
                avg_metrics[key] = np.mean([m[key] for m in all_metrics])
                avg_metrics[f"{key}_std"] = np.std([m[key] for m in all_metrics])

        avg_quality = {}
        for key in all_qualities[0].keys():
            avg_quality[key] = np.mean([q[key] for q in all_qualities])

        print("\n" + "=" * 60)
        print("OVERALL DATASET RESULTS")
        print("=" * 60)
        print(
            f"Average PSNR: {avg_metrics['PSNR']:.3f} ± {avg_metrics['PSNR_std']:.3f}"
        )
        print(
            f"Average SSIM: {avg_metrics['SSIM']:.3f} ± {avg_metrics['SSIM_std']:.3f}"
        )
        print(f"Average VIF: {avg_metrics['VIF']:.3f}")
        print(f"Average QABF: {avg_metrics['QABF']:.3f}")
        print(f"Average SF: {avg_metrics['SF']:.3f}")
        print(f"Average EI: {avg_metrics['EI']:.3f}")
        print(f"Average MI: {avg_metrics['MI']:.3f}")
        print(f"Average Focus Transfer: {avg_quality['focus_transfer']:.3f}")
        print(f"Average Detail Preservation: {avg_quality['detail_preservation']:.3f}")
        print(f"Average Overall Quality: {avg_quality['overall_quality']:.3f}")
        print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Inference for Focal Transformer & CrossViT Hybrid MFIF"
    )
    parser.add_argument(
        "--model", type=str, required=True, help="Path to trained model checkpoint"
    )
    parser.add_argument(
        "--near", type=str, default=None, help="Path to near focus image"
    )
    parser.add_argument("--far", type=str, default=None, help="Path to far focus image")
    parser.add_argument(
        "--dataset", type=str, default=None, help="Path to Lytro dataset directory"
    )
    parser.add_argument(
        "--output", type=str, default="results", help="Output directory for results"
    )
    parser.add_argument("--img_size", type=int, default=224, help="Input image size")

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print("Loading model...")
    model = load_model(args.model, device, args.img_size)
    print("Model loaded successfully!")

    if args.near and args.far:
        print(f"Processing single pair: {args.near}, {args.far}")
        inference_single_pair(
            model, args.near, args.far, args.output, device, args.img_size
        )

    elif args.dataset:
        print(f"Processing entire dataset: {args.dataset}")
        inference_dataset(model, args.dataset, args.output, device, args.img_size)

    else:
        print(
            "Please provide either --near and --far for single pair, or --dataset for full dataset inference"
        )


if __name__ == "__main__":
    main()
