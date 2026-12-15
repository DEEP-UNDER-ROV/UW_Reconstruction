import numpy as np
from PIL import Image

SSIM_WINDOW = 11
SSIM_SIGMA = 1.5
SSIM_C1 = 0.01 ** 2
SSIM_C2 = 0.03 ** 2


def load_rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.float64) / 255.0


def load_mask(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("L")) > 127


def psnr(rendered, reference, mask=None):
    squared_error = (rendered - reference) ** 2
    mse = np.mean(squared_error[mask]) if mask is not None else np.mean(squared_error)
    if mse == 0:
        return float("inf")
    return float(10.0 * np.log10(1.0 / mse))


def gaussian_kernel(size, sigma):
    offsets = np.arange(size) - size // 2
    kernel = np.exp(-(offsets ** 2) / (2.0 * sigma ** 2))
    return kernel / kernel.sum()


def blur(image, kernel):
    # separable filter with zero padding, the same as conv2d(padding=window // 2) in the 3DGS ssim
    radius = len(kernel) // 2
    padded = np.pad(image, ((radius, radius), (0, 0), (0, 0)))
    rows = sum(weight * padded[i:i + image.shape[0]] for i, weight in enumerate(kernel))
    padded = np.pad(rows, ((0, 0), (radius, radius), (0, 0)))
    return sum(weight * padded[:, i:i + image.shape[1]] for i, weight in enumerate(kernel))


def ssim(rendered, reference, mask=None):
    kernel = gaussian_kernel(SSIM_WINDOW, SSIM_SIGMA)
    mu_x = blur(rendered, kernel)
    mu_y = blur(reference, kernel)
    var_x = blur(rendered * rendered, kernel) - mu_x ** 2
    var_y = blur(reference * reference, kernel) - mu_y ** 2
    cov_xy = blur(rendered * reference, kernel) - mu_x * mu_y
    numerator = (2 * mu_x * mu_y + SSIM_C1) * (2 * cov_xy + SSIM_C2)
    denominator = (mu_x ** 2 + mu_y ** 2 + SSIM_C1) * (var_x + var_y + SSIM_C2)
    ssim_map = numerator / denominator
    if mask is not None:
        return float(np.mean(ssim_map[mask]))
    return float(np.mean(ssim_map))


def apply_mask(image, mask):
    return image * mask[:, :, None] if mask is not None else image


class Lpips:
    # official: inputs scaled to [-1, 1] as the lpips package expects (nerfstudio, torchmetrics)
    # gs: inputs left in [0, 1], what metrics.py in the 3DGS family feeds it (T2-Splat, TS+, MeshSplatting)
    CONVENTIONS = ("official", "gs")

    def __init__(self, nets, conventions, device):
        import lpips
        import torch

        for convention in conventions:
            if convention not in self.CONVENTIONS:
                raise ValueError(f"unknown lpips convention {convention!r}, use one of {self.CONVENTIONS}")
        self.torch = torch
        self.device = device
        self.conventions = list(conventions)
        self.models = {net: lpips.LPIPS(net=net, verbose=False).to(device).eval() for net in nets}

    def to_tensor(self, image, convention):
        tensor = self.torch.from_numpy(image).float().permute(2, 0, 1).unsqueeze(0)
        if convention == "official":
            tensor = tensor * 2.0 - 1.0
        return tensor.to(self.device)

    def __call__(self, rendered, reference):
        scores = {}
        with self.torch.no_grad():
            for convention in self.conventions:
                x = self.to_tensor(rendered, convention)
                y = self.to_tensor(reference, convention)
                for net, model in self.models.items():
                    name = f"lpips_{net}" if convention == "official" else f"lpips_{net}_{convention}"
                    scores[name] = float(model(x, y).item())
        return scores
