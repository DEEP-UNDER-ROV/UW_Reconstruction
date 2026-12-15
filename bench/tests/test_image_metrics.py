import numpy as np

from uwrecon_bench import image_metrics


def direct_blur(image, kernel):
    window = np.outer(kernel, kernel)
    radius = len(kernel) // 2
    padded = np.pad(image, ((radius, radius), (radius, radius), (0, 0)))
    result = np.zeros_like(image)
    for y in range(image.shape[0]):
        for x in range(image.shape[1]):
            patch = padded[y:y + len(kernel), x:x + len(kernel)]
            result[y, x] = np.tensordot(window, patch, axes=([0, 1], [0, 1]))
    return result


def test_separable_blur_matches_2d_window():
    rng = np.random.default_rng(0)
    image = rng.random((20, 17, 3))
    kernel = image_metrics.gaussian_kernel(11, 1.5)
    assert np.allclose(image_metrics.blur(image, kernel), direct_blur(image, kernel))


def test_psnr_known_value():
    reference = np.zeros((4, 4, 3))
    rendered = np.full((4, 4, 3), 0.1)
    assert abs(image_metrics.psnr(rendered, reference) - 20.0) < 1e-9


def test_ssim_identical_is_one_and_noise_is_lower():
    rng = np.random.default_rng(1)
    reference = rng.random((32, 32, 3))
    assert abs(image_metrics.ssim(reference, reference) - 1.0) < 1e-9
    noisy = np.clip(reference + rng.normal(0, 0.2, reference.shape), 0, 1)
    assert image_metrics.ssim(noisy, reference) < 0.9


def test_mask_ignores_pixels_outside():
    reference = np.zeros((8, 8, 3))
    rendered = np.zeros((8, 8, 3))
    rendered[:, :2] = 1.0
    mask = np.ones((8, 8), dtype=bool)
    mask[:, :2] = False
    assert image_metrics.psnr(rendered, reference, mask) == float("inf")
    assert image_metrics.psnr(rendered, reference) < 10
