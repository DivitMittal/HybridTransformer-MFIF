import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import vgg19
import numpy as np


class PerceptualLoss(nn.Module):
    def __init__(self, layers=["relu_1_1", "relu_2_1", "relu_3_1", "relu_4_1"]):
        super().__init__()
        self.vgg = vgg19(pretrained=True).features
        self.layer_name_mapping = {
            "3": "relu_1_1",
            "8": "relu_2_1",
            "17": "relu_3_1",
            "26": "relu_4_1",
            "35": "relu_5_1",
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
        pred_features = self.forward(pred)
        target_features = self.forward(target)

        loss = 0
        for layer in self.layers:
            loss += F.mse_loss(pred_features[layer], target_features[layer])
        return loss


class SSIM(nn.Module):
    def __init__(self, window_size=11, channel=3):
        super().__init__()
        self.window_size = window_size
        self.channel = channel
        self.window = self.create_window(window_size, channel)

    def gaussian(self, window_size, sigma):
        gauss = torch.Tensor(
            [
                np.exp(-((x - window_size // 2) ** 2) / float(2 * sigma**2))
                for x in range(window_size)
            ]
        )
        return gauss / gauss.sum()

    def create_window(self, window_size, channel):
        _1D_window = self.gaussian(window_size, 1.5).unsqueeze(1)
        _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
        window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
        return window

    def forward(self, img1, img2):
        if self.window.device != img1.device:
            self.window = self.window.to(img1.device)

        (_, channel, _, _) = img1.size()
        if channel == self.channel and self.window.data.type() == img1.data.type():
            window = self.window
        else:
            window = (
                self.create_window(self.window_size, channel)
                .to(img1.device)
                .type(img1.dtype)
            )
            self.window = window
            self.channel = channel

        mu1 = F.conv2d(img1, window, padding=self.window_size // 2, groups=channel)
        mu2 = F.conv2d(img2, window, padding=self.window_size // 2, groups=channel)

        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1 * mu2

        sigma1_sq = (
            F.conv2d(img1 * img1, window, padding=self.window_size // 2, groups=channel)
            - mu1_sq
        )
        sigma2_sq = (
            F.conv2d(img2 * img2, window, padding=self.window_size // 2, groups=channel)
            - mu2_sq
        )
        sigma12 = (
            F.conv2d(img1 * img2, window, padding=self.window_size // 2, groups=channel)
            - mu1_mu2
        )

        C1 = 0.01**2
        C2 = 0.03**2

        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / (
            (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
        )
        return ssim_map.mean()


class GradientLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.sobel_x = torch.tensor(
            [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32
        ).view(1, 1, 3, 3)
        self.sobel_y = torch.tensor(
            [[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32
        ).view(1, 1, 3, 3)

    def forward(self, pred, target):
        if self.sobel_x.device != pred.device:
            self.sobel_x = self.sobel_x.to(pred.device)
            self.sobel_y = self.sobel_y.to(pred.device)

        pred_gray = torch.mean(pred, dim=1, keepdim=True)
        target_gray = torch.mean(target, dim=1, keepdim=True)

        pred_grad_x = F.conv2d(pred_gray, self.sobel_x, padding=1)
        pred_grad_y = F.conv2d(pred_gray, self.sobel_y, padding=1)
        target_grad_x = F.conv2d(target_gray, self.sobel_x, padding=1)
        target_grad_y = F.conv2d(target_gray, self.sobel_y, padding=1)

        pred_grad = torch.sqrt(pred_grad_x**2 + pred_grad_y**2 + 1e-8)
        target_grad = torch.sqrt(target_grad_x**2 + target_grad_y**2 + 1e-8)

        return F.l1_loss(pred_grad, target_grad)


class FocusMapLoss(nn.Module):
    def __init__(self, kernel_size=5):
        super().__init__()
        self.kernel_size = kernel_size
        self.laplacian_kernel = torch.tensor(
            [[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=torch.float32
        ).view(1, 1, 3, 3)

    def get_focus_map(self, img):
        if self.laplacian_kernel.device != img.device:
            self.laplacian_kernel = self.laplacian_kernel.to(img.device)

        gray = torch.mean(img, dim=1, keepdim=True)
        focus_map = F.conv2d(gray, self.laplacian_kernel, padding=1)
        focus_map = torch.abs(focus_map)
        return focus_map

    def forward(self, fused, near, far):
        focus_fused = self.get_focus_map(fused)
        focus_near = self.get_focus_map(near)
        focus_far = self.get_focus_map(far)

        focus_max = torch.max(focus_near, focus_far)

        focus_preservation = F.l1_loss(focus_fused, focus_max)

        focus_enhancement = torch.mean(torch.clamp(focus_max - focus_fused, min=0))

        return focus_preservation + 0.5 * focus_enhancement


class MultiScaleLoss(nn.Module):
    def __init__(self, scales=[1, 0.5, 0.25]):
        super().__init__()
        self.scales = scales
        self.l1_loss = nn.L1Loss()

    def forward(self, pred, target):
        total_loss = 0
        for scale in self.scales:
            if scale != 1:
                h, w = int(pred.size(2) * scale), int(pred.size(3) * scale)
                pred_scaled = F.interpolate(
                    pred, size=(h, w), mode="bilinear", align_corners=False
                )
                target_scaled = F.interpolate(
                    target, size=(h, w), mode="bilinear", align_corners=False
                )
            else:
                pred_scaled, target_scaled = pred, target

            total_loss += self.l1_loss(pred_scaled, target_scaled)

        return total_loss / len(self.scales)


class MFIFLoss(nn.Module):
    def __init__(self, alpha=1.0, beta=0.5, gamma=0.3, delta=0.2, epsilon=0.1):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.delta = delta
        self.epsilon = epsilon

        self.l1_loss = nn.L1Loss()
        self.ssim_loss = SSIM()
        self.perceptual_loss = PerceptualLoss()
        self.gradient_loss = GradientLoss()
        self.focus_map_loss = FocusMapLoss()
        self.multiscale_loss = MultiScaleLoss()

    def forward(self, fused, near_focus, far_focus):
        pseudo_gt = (near_focus + far_focus) / 2

        l1_loss = self.l1_loss(fused, pseudo_gt)

        ssim_loss = 1 - self.ssim_loss(fused, pseudo_gt)

        perceptual_loss = (
            self.perceptual_loss.compute_loss(fused, near_focus)
            + self.perceptual_loss.compute_loss(fused, far_focus)
        ) / 2

        grad_loss = (
            self.gradient_loss(fused, near_focus) + self.gradient_loss(fused, far_focus)
        ) / 2

        focus_loss = self.focus_map_loss(fused, near_focus, far_focus)

        total_loss = (
            self.alpha * l1_loss
            + self.beta * ssim_loss
            + self.gamma * perceptual_loss
            + self.delta * grad_loss
            + self.epsilon * focus_loss
        )

        return {
            "total": total_loss,
            "l1": l1_loss,
            "ssim": ssim_loss,
            "perceptual": perceptual_loss,
            "gradient": grad_loss,
            "focus": focus_loss,
        }


class AdversarialMFIFLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.mfif_loss = MFIFLoss()

    def forward(
        self,
        fused,
        near_focus,
        far_focus,
        discriminator_real=None,
        discriminator_fake=None,
    ):
        losses = self.mfif_loss(fused, near_focus, far_focus)

        if discriminator_real is not None and discriminator_fake is not None:
            adv_loss = -torch.mean(torch.log(discriminator_fake + 1e-8))
            losses["adversarial"] = adv_loss
            losses["total"] += 0.1 * adv_loss

        return losses
