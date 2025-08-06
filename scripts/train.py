import torch
import torch.nn as nn
import torch.optim as optim
import wandb
import os
from tqdm import tqdm
import time
from data_loader import get_dataloader, get_validation_dataloader
from losses import MFIFLoss
import argparse


def save_checkpoint(model, optimizer, scheduler, epoch, loss, filepath):
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "loss": loss,
    }
    torch.save(checkpoint, filepath)


def load_checkpoint(filepath, model, optimizer=None, scheduler=None):
    checkpoint = torch.load(filepath, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])

    if optimizer:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scheduler:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    return checkpoint["epoch"], checkpoint["loss"]


def validate(model, val_loader, criterion, device):
    model.eval()
    total_loss = 0
    total_samples = 0

    with torch.no_grad():
        for near, far in val_loader:
            near, far = near.to(device), far.to(device)
            fused = model(near, far)

            loss_dict = criterion(fused, near, far)
            total_loss += loss_dict["total"].item() * near.size(0)
            total_samples += near.size(0)

    return total_loss / total_samples


def train_epoch(
    model, train_loader, criterion, optimizer, device, epoch, wandb_log=False
):
    model.train()
    total_loss = 0
    total_samples = 0

    progress_bar = tqdm(train_loader, desc=f"Epoch {epoch}")

    for batch_idx, (near, far) in enumerate(progress_bar):
        near, far = near.to(device, non_blocking=True), far.to(
            device, non_blocking=True
        )

        optimizer.zero_grad()
        fused = model(near, far)

        loss_dict = criterion(fused, near, far)
        loss = loss_dict["total"]

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * near.size(0)
        total_samples += near.size(0)

        if batch_idx % 10 == 0:
            progress_bar.set_postfix(
                {
                    "Loss": f"{loss.item():.4f}",
                    "L1": f'{loss_dict["l1"].item():.4f}',
                    "SSIM": f'{loss_dict["ssim"].item():.4f}',
                    "Focus": f'{loss_dict["focus"].item():.4f}',
                }
            )

            if wandb_log:
                wandb.log(
                    {
                        "batch_loss": loss.item(),
                        "batch_l1": loss_dict["l1"].item(),
                        "batch_ssim": loss_dict["ssim"].item(),
                        "batch_perceptual": loss_dict["perceptual"].item(),
                        "batch_gradient": loss_dict["gradient"].item(),
                        "batch_focus": loss_dict["focus"].item(),
                    }
                )

    return total_loss / total_samples


def train(args):
    if args.wandb:
        wandb.init(
            project="focal-crossvit-mfif",
            config={
                "model": "FocalCrossViTHybrid",
                "dataset": "Lytro",
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "learning_rate": args.lr,
                "img_size": args.img_size,
            },
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = create_model(
        img_size=args.img_size, embed_dim=768, depth_cross=4, depth_focal=6
    )
    model = model.to(device)

    if torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs")
        model = nn.DataParallel(model)

    criterion = MFIFLoss(alpha=1.0, beta=0.5, gamma=0.3, delta=0.2, epsilon=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, eps=1e-8)

    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    train_loader = get_dataloader(
        args.data_root,
        batch_size=args.batch_size,
        img_size=args.img_size,
        use_augmentation=True,
    )

    val_loader = get_validation_dataloader(
        args.data_root, batch_size=args.batch_size, img_size=args.img_size
    )

    os.makedirs("checkpoints", exist_ok=True)

    start_epoch = 0
    best_val_loss = float("inf")

    if args.resume:
        if os.path.exists(args.resume):
            print(f"Resuming from checkpoint: {args.resume}")
            start_epoch, _ = load_checkpoint(args.resume, model, optimizer, scheduler)
            start_epoch += 1

    print(f"Starting training from epoch {start_epoch}")
    print(f"Total training samples: {len(train_loader.dataset)}")
    print(f"Total validation samples: {len(val_loader.dataset)}")

    for epoch in range(start_epoch, args.epochs):
        start_time = time.time()

        train_loss = train_epoch(
            model, train_loader, criterion, optimizer, device, epoch + 1, args.wandb
        )

        val_loss = validate(model, val_loader, criterion, device)

        scheduler.step()

        epoch_time = time.time() - start_time

        print(f"Epoch {epoch + 1}/{args.epochs}")
        print(f"Train Loss: {train_loss:.6f}")
        print(f"Val Loss: {val_loss:.6f}")
        print(f"Learning Rate: {optimizer.param_groups[0]['lr']:.8f}")
        print(f"Time: {epoch_time:.2f}s")
        print("-" * 50)

        if args.wandb:
            wandb.log(
                {
                    "epoch": epoch + 1,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "learning_rate": optimizer.param_groups[0]["lr"],
                    "epoch_time": epoch_time,
                }
            )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(
                model,
                optimizer,
                scheduler,
                epoch,
                val_loss,
                os.path.join("checkpoints", "best_model.pth"),
            )
            print(f"New best model saved with val_loss: {val_loss:.6f}")

        if (epoch + 1) % 10 == 0:
            save_checkpoint(
                model,
                optimizer,
                scheduler,
                epoch,
                val_loss,
                os.path.join("checkpoints", f"checkpoint_epoch_{epoch + 1}.pth"),
            )

    final_model_path = os.path.join("checkpoints", "final_model.pth")
    save_checkpoint(
        model, optimizer, scheduler, args.epochs - 1, val_loss, final_model_path
    )
    print(f"Training completed. Final model saved to {final_model_path}")

    if args.wandb:
        wandb.finish()


def main():
    parser = argparse.ArgumentParser(
        description="Train Focal Transformer & CrossViT Hybrid for MFIF"
    )
    parser.add_argument(
        "--data_root", type=str, default="datasets/Lytro", help="Path to Lytro dataset"
    )
    parser.add_argument(
        "--epochs", type=int, default=100, help="Number of training epochs"
    )
    parser.add_argument(
        "--batch_size", type=int, default=4, help="Batch size for training"
    )
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--img_size", type=int, default=224, help="Input image size")
    parser.add_argument(
        "--resume", type=str, default=None, help="Path to checkpoint to resume from"
    )
    parser.add_argument(
        "--wandb", action="store_true", help="Use Weights & Biases for logging"
    )

    args = parser.parse_args()

    print("=" * 60)
    print("Focal Transformer & CrossViT Hybrid MFIF Training")
    print("=" * 60)
    print(f"Data root: {args.data_root}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    print(f"Image size: {args.img_size}")
    print(f"Resume: {args.resume}")
    print(f"W&B logging: {args.wandb}")
    print("=" * 60)

    train(args)


if __name__ == "__main__":
    main()
