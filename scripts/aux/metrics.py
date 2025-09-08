import torch
import torch.nn.functional as F
import numpy as np
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
import cv2


class MFIFMetrics:
    def __init__(self):
        self.reset()

    def reset(self):
        self.psnr_scores = []
        self.ssim_scores = []
        self.vif_scores = []
        self.qabf_scores = []
        self.spatial_freq_scores = []
        self.edge_intensity_scores = []
        self.mutual_info_scores = []

    def compute_psnr(self, pred, target):
        pred_np = pred.detach().cpu().numpy().transpose(1, 2, 0)
        target_np = target.detach().cpu().numpy().transpose(1, 2, 0)

        pred_np = np.clip(pred_np, 0, 1)
        target_np = np.clip(target_np, 0, 1)

        return psnr(target_np, pred_np, data_range=1.0)

    def compute_ssim(self, pred, target):
        pred_np = pred.detach().cpu().numpy().transpose(1, 2, 0)
        target_np = target.detach().cpu().numpy().transpose(1, 2, 0)

        pred_np = np.clip(pred_np, 0, 1)
        target_np = np.clip(target_np, 0, 1)

        return ssim(target_np, pred_np, multichannel=True, data_range=1.0)

    def compute_vif(self, pred, target):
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
        img_gray = torch.mean(img, dim=0).detach().cpu().numpy()

        RF = np.mean(np.diff(img_gray, axis=1) ** 2)
        CF = np.mean(np.diff(img_gray, axis=0) ** 2)

        return np.sqrt(RF + CF)

    def compute_edge_intensity(self, img):
        img_gray = torch.mean(img, dim=0).detach().cpu().numpy()

        sobel_x = cv2.Sobel(img_gray, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(img_gray, cv2.CV_64F, 0, 1, ksize=3)

        edge_intensity = np.sqrt(sobel_x**2 + sobel_y**2)
        return np.mean(edge_intensity)

    def compute_mutual_information(self, img1, img2):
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


def evaluate_model(model, data_loader, device):
    model.eval()
    metrics = MFIFMetrics()

    with torch.no_grad():
        for near, far in data_loader:
            near, far = near.to(device), far.to(device)
            fused = model(near, far)

            fused = torch.clamp(fused, 0, 1)
            near = torch.clamp(near, 0, 1)
            far = torch.clamp(far, 0, 1)

            metrics.update(fused, near, far)

    return metrics.compute()


class FusionQualityAssessment:
    def __init__(self):
        pass

    def assess_focus_transfer(self, fused, near, far):
        def get_focus_measure(img):
            gray = torch.mean(img, dim=1, keepdim=True)
            laplacian = F.conv2d(
                gray,
                torch.tensor([[[[0, -1, 0], [-1, 4, -1], [0, -1, 0]]]])
                .float()
                .to(img.device),
                padding=1,
            )
            return torch.var(laplacian)

        focus_near = get_focus_measure(near)
        focus_far = get_focus_measure(far)
        focus_fused = get_focus_measure(fused)

        max_focus = torch.max(focus_near, focus_far)
        focus_retention = focus_fused / (max_focus + 1e-8)

        return focus_retention.item()

    def assess_detail_preservation(self, fused, near, far):
        def get_detail_measure(img):
            gray = torch.mean(img, dim=1, keepdim=True)
            sobel_x = F.conv2d(
                gray,
                torch.tensor([[[[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]]])
                .float()
                .to(img.device),
                padding=1,
            )
            sobel_y = F.conv2d(
                gray,
                torch.tensor([[[[-1, -2, -1], [0, 0, 0], [1, 2, 1]]]])
                .float()
                .to(img.device),
                padding=1,
            )
            return torch.mean(torch.sqrt(sobel_x**2 + sobel_y**2))

        detail_near = get_detail_measure(near)
        detail_far = get_detail_measure(far)
        detail_fused = get_detail_measure(fused)

        max_detail = torch.max(detail_near, detail_far)
        detail_retention = detail_fused / (max_detail + 1e-8)

        return detail_retention.item()

    def comprehensive_assessment(self, fused, near, far):
        focus_score = self.assess_focus_transfer(fused, near, far)
        detail_score = self.assess_detail_preservation(fused, near, far)

        return {
            "focus_transfer": focus_score,
            "detail_preservation": detail_score,
            "overall_quality": (focus_score + detail_score) / 2,
        }
