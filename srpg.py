# =============================
# SRPG: minimal utilities
# =============================
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def denormalize_01(x: torch.Tensor) -> torch.Tensor:
    # x assumed in [-1,1] -> [0,1]
    return (x / 2 + 0.5).clamp(0, 1)

def convert_to_gray(x: torch.Tensor) -> torch.Tensor:
    # x: (B,3,H,W) in [0,1]
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    return (0.299 * r + 0.587 * g + 0.114 * b).clamp(0, 1)

def image_binarize(x: torch.Tensor, thr: float = 0.5) -> torch.Tensor:
    # x: (B,1,H,W) or (B,3,H,W) in [0,1]
    if x.shape[1] == 3:
        x = convert_to_gray(x)
    return (x > thr).float()

def crop_padding(x: torch.Tensor, pad: int) -> torch.Tensor:
    # x: (B,C,H,W)
    if pad <= 0:
        return x
    return x[:, :, pad:-pad, pad:-pad]

def min_max_normalize_np(a):
    mn, mx = a.min(), a.max()
    if mx - mn < 1e-8:
        return a * 0.0
    return (a - mn) / (mx - mn)

# =============================
# SRPG losses (same structure as your reference)
# NOTE: to avoid cv2 dependency issues, Gaussian kernel is made in torch.
# =============================

def gaussian_kernel_2d(ksize: int, sigma: float, device, dtype):
    ax = torch.arange(ksize, device=device, dtype=dtype) - (ksize - 1) / 2
    xx, yy = torch.meshgrid(ax, ax, indexing="ij")
    kernel = torch.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    kernel = kernel / kernel.max()
    return kernel

class GaussianFilter(nn.Module):
    def __init__(self, module_size: int, filter_thres: float = 0.1, sigma: float = 1.5):
        super().__init__()
        self.module_size = module_size
        self.filter_thres = filter_thres
        self.sigma = sigma
        self.conv = nn.Conv2d(1, 1, kernel_size=module_size, stride=module_size, padding=0, bias=False)

    def _init_weights(self, device, dtype):
        k = gaussian_kernel_2d(self.module_size, self.sigma, device=device, dtype=dtype)
        k = k.clone()
        k[k < self.filter_thres] = 0.0
        # normalize sum is not required in their code; keep as is
        self.conv.weight = nn.Parameter(k.view(1,1,self.module_size,self.module_size), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.conv.weight.device != x.device or self.conv.weight.dtype != x.dtype:
            self._init_weights(x.device, x.dtype)
        return self.conv(x)

class RegionMeanFilter(nn.Module):
    def __init__(self, module_size: int):
        super().__init__()
        self.module_size = module_size
        self.conv = nn.Conv2d(1, 1, kernel_size=module_size, stride=module_size, padding=0, bias=False)
        # weights init later to match device/dtype
        self._inited = False

    def _init_weights(self, device, dtype):
        module_center = int(self.module_size / 2)
        radius = math.ceil(self.module_size / 6)
        w = torch.zeros((1, 1, self.module_size, self.module_size), device=device, dtype=dtype)
        w[:, :, module_center-radius:module_center+radius, module_center-radius:module_center+radius] = 1.0
        w = w / w.sum().clamp_min(1e-8)
        self.conv.weight = nn.Parameter(w, requires_grad=False)
        self._inited = True

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self._inited or self.conv.weight.device != x.device or self.conv.weight.dtype != x.dtype:
            self._init_weights(x.device, x.dtype)
        return self.conv(x)

class CenterPixelExtractor(nn.Module):
    def __init__(self, module_size: int):
        super().__init__()
        self.module_size = module_size
        self.conv = nn.Conv2d(1, 1, kernel_size=module_size, stride=module_size, padding=0, bias=False)
        self._inited = False

    def _init_weights(self, device, dtype):
        module_center = int(self.module_size / 2) + 1
        w = torch.zeros((1, 1, self.module_size, self.module_size), device=device, dtype=dtype)
        w[:, :, module_center, module_center] = 1.0
        self.conv.weight = nn.Parameter(w, requires_grad=False)
        self._inited = True

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self._inited or self.conv.weight.device != x.device or self.conv.weight.dtype != x.dtype:
            self._init_weights(x.device, x.dtype)
        return self.conv(x)

class QRCodeErrorExtractor(nn.Module):
    def __init__(self, module_size: int):
        super().__init__()
        self.region_mean_filter = RegionMeanFilter(module_size)
        self.center_pixel_extractor = CenterPixelExtractor(module_size)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        # x: gray image (B,1,H,W), y: binarized qrcode (B,1,H,W)
        x_center_mean = self.region_mean_filter(x)
        y_center_pixel = self.center_pixel_extractor(y)
        error_mask = ((y_center_pixel == 0) & (x_center_mean > 0.45)) | ((y_center_pixel == 1) & (x_center_mean < 0.65))
        return error_mask.float()

class ScanningRobustLoss(nn.Module):
    def __init__(self, module_size: int):
        super().__init__()
        self.gaussian_filter = GaussianFilter(module_size=module_size)
        self.module_error_extractor = QRCodeErrorExtractor(module_size=module_size)

    def _compute_error(self, image: torch.Tensor, qrcode: torch.Tensor) -> torch.Tensor:
        gray = convert_to_gray(image)  # (B,1,H,W)
        # qrcode expected (B,1,H,W) in {0,1}, with 1 meaning "black module"? (depends)
        # Your reference uses (1-qrcode) and qrcode; we follow it.
        error0 = 2 * torch.relu(gray - 0.45) * (1 - qrcode)
        error1 = 2 * torch.relu(0.65 - gray) * qrcode
        return error0 + error1

    def _early_stopping_mask(self, image: torch.Tensor, qrcode: torch.Tensor) -> torch.Tensor:
        gray = convert_to_gray(image.detach())
        return self.module_error_extractor(gray, image_binarize(qrcode))

    def forward(self, image: torch.Tensor, qrcode: torch.Tensor) -> torch.Tensor:
        err = self._compute_error(image, qrcode)
        sample_err = self.gaussian_filter(err)
        #mask = self._early_stopping_mask(image, qrcode)
        return torch.mean(sample_err)#torch.mean(sample_err * mask)

class ScanningRobustPerceptualGuidance(nn.Module):
    def __init__(self, module_size: int = 20, scanning_robust_guidance_scale: int = 1):
        super().__init__()
        self.module_size = module_size
        self.scanning_robust_guidance_scale = scanning_robust_guidance_scale
        self.scanning_robust_loss_fn = ScanningRobustLoss(module_size=module_size)
        self.num_updates = 50      # 1000은 step마다 하면 매우 느림. 먼저 10~50으로
        self.lr = 1e-3             # 1e-3은 픽셀 직접 최적화에 너무 약할 수 있음
        self.prev_final_loss = float("inf")

    @torch.no_grad()
    def reset(self):
        self.prev_final_loss = float("inf")

    def optimize_image(self, image_01: torch.Tensor, qrcode_bin: torch.Tensor) -> torch.Tensor:
        """
        image_01: (B,3,H,W) in [0,1]
        qrcode_bin: (B,1,H,W) in {0,1}
        returns: optimized image_01'
        """

        """
        Float으로 dtype을 바꾸지 않고 grad를 계산하면 nan, inf가 발생한다.
        """
        hat = nn.Parameter(image_01.float().clone()) 
        qrcode_bin = qrcode_bin.float()
        opt = torch.optim.AdamW([hat], lr=self.lr, weight_decay=0.0)

        best = None
        best_loss = float("inf")

        for _ in range(self.num_updates):
            opt.zero_grad(set_to_none=True)
            loss = self.scanning_robust_guidance_scale * self.scanning_robust_loss_fn(hat, qrcode_bin)
            loss.backward()
            opt.step()
            with torch.no_grad():
                hat.clamp_(0.0, 1.0)

            l = float(loss.item())
            if l < best_loss:
                best_loss = l
                best = hat.detach().clone()

        self.reset()
        return best.to(image_01.dtype) if best is not None else hat.detach().to(image_01.dtype)