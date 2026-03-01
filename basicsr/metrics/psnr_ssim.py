import cv2
import numpy as np
import torch
from basicsr.metrics.metric_util import reorder_image, to_y_channel
from basicsr.utils.registry import METRIC_REGISTRY

def _to_numpy(img, input_order):   
    if isinstance(img, torch.Tensor):
        if img.dim() == 4 and img.size(0) == 1:
            img = img.squeeze(0)          
        img = img.detach().cpu().numpy()
        img = reorder_image(img, input_order='CHW')
    else:
        img = reorder_image(img, input_order=input_order)
    img = img.astype(np.float64)
    max_val = img.max()
    if max_val <= 1.0 + 1e-6:
        img *= 255.0
    return img

@METRIC_REGISTRY.register()
def calculate_psnr(img,
                   img2,
                   crop_border,
                   input_order='HWC',
                   test_y_channel=False,
                   **kwargs):
    assert img.shape == img2.shape, (
        f'Image shapes are different: {img.shape}, {img2.shape}.')
    if input_order not in ['HWC', 'CHW']:
        raise ValueError(
            f'Wrong input_order {input_order}. Supported input_orders are "HWC" and "CHW"')

    img = _to_numpy(img, input_order)
    img2 = _to_numpy(img2, input_order)

    if crop_border != 0:
        img = img[crop_border:-crop_border, crop_border:-crop_border, ...]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border, ...]

    if test_y_channel:
        img = to_y_channel(img)
        img2 = to_y_channel(img2)

    mse = np.mean((img - img2) ** 2)
    if mse == 0:
        return float('inf')
    return 20. * np.log10(255. / np.sqrt(mse))

def _ssim(img, img2):
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    img = img.astype(np.float64)
    img2 = img2.astype(np.float64)
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())

    mu1 = cv2.filter2D(img, -1, window)[5:-5, 5:-5]
    mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = cv2.filter2D(img ** 2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(img2 ** 2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(img * img2, -1, window)[5:-5, 5:-5] - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / \
               ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))
    return ssim_map.mean()

@METRIC_REGISTRY.register()
def calculate_ssim(img,
                   img2,
                   crop_border,
                   input_order='HWC',
                   test_y_channel=False,
                   **kwargs):

    assert img.shape == img2.shape, (
        f'Image shapes are different: {img.shape}, {img2.shape}.')
    if input_order not in ['HWC', 'CHW']:
        raise ValueError(
            f'Wrong input_order {input_order}. Supported input_orders are "HWC" and "CHW"')

    img = _to_numpy(img, input_order)
    img2 = _to_numpy(img2, input_order)

    if crop_border != 0:
        img = img[crop_border:-crop_border, crop_border:-crop_border, ...]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border, ...]

    if test_y_channel:
        img = to_y_channel(img)
        img2 = to_y_channel(img2)
        return _ssim(img[..., 0], img2[..., 0])

    ssims = []
    for i in range(img.shape[2]):  
        ssims.append(_ssim(img[..., i], img2[..., i]))
    return float(np.mean(ssims))
