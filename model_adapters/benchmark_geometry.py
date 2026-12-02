"""MapAnything's native resize/crop geometry, without importing model code."""

import cv2
import numpy as np


def resize_crop_parameters(source_hw, target_hw):
    h, w = source_hw
    th, tw = target_hw
    scale = max(tw / w, th / h) + 1e-8
    rw, rh = np.floor(np.array([w, h]) * scale).astype(int)
    return int(rw), int(rh), (int(rw) - tw) // 2, (int(rh) - th) // 2


def mapanything_mask(mask, target_hw):
    rw, rh, left, top = resize_crop_parameters(mask.shape[:2], target_hw)
    resized = cv2.resize(mask.astype(np.uint8), (rw, rh), interpolation=cv2.INTER_NEAREST)
    h, w = target_hw
    return resized[top:top + h, left:left + w].astype(bool)


def mapanything_depth_to_gt(pred, gt_hw, source_hw):
    """Upsample prediction onto original GT pixels, excluding cropped-out FOV.

    Pixel centers follow PIL's resize convention. GT stays at its native
    resolution, preserving the existing sequence-fit/pixel-weighting protocol.
    """
    rw, rh, left, top = resize_crop_parameters(source_hw, pred.shape)
    gh, gw = gt_hw
    # GT is registered to the RGB FOV; allow a different GT raster size.
    xx = (np.arange(gw, dtype=np.float32) + .5) * rw / gw - .5 - left
    yy = (np.arange(gh, dtype=np.float32) + .5) * rh / gh - .5 - top
    mx, my = np.meshgrid(xx, yy)
    result = cv2.remap(pred, mx, my, interpolation=cv2.INTER_CUBIC,
                       borderMode=cv2.BORDER_REPLICATE)
    valid = (mx >= -.5) & (mx < pred.shape[1] - .5) & (my >= -.5) & (my < pred.shape[0] - .5)
    return result, valid
