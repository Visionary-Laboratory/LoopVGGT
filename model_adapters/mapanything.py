"""Offline official MapAnything model; image-only compact geometry outputs."""

import copy
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import load_model

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'third_party/map-anything'))
from mapanything.models import MapAnything
from mapanything.models.external.dinov2.hub import backbones
from mapanything.utils.image import load_images


def _offline_dino(repo, model, **kwargs):
    # Only initialization is redirected to the identical bundled upstream
    # factory. All parameters are subsequently replaced by strict checkpoint load.
    if repo != 'facebookresearch/dinov2' or model != 'dinov2_vitg14':
        raise ValueError(f'unexpected torch.hub request: {repo}/{model}')
    return backbones.dinov2_vitg14(pretrained=False)


class MapAnythingBenchmarkAPI:
    def __init__(self, checkpoint, device='cuda', resolution=518):
        checkpoint = Path(checkpoint)
        config = json.loads((checkpoint / 'config.json').read_text())
        config = copy.deepcopy(config)
        config['encoder_config']['torch_hub_pretrained'] = False
        with patch('torch.hub.load', side_effect=_offline_dino):
            self.model = MapAnything(**config)
        # Safetensors omits duplicate names for shared head parameters. Its
        # strict model loader validates those aliases rather than leaving any
        # independently trainable parameter uninitialized.
        load_model(self.model, str(checkpoint / 'model.safetensors'), strict=True)
        self.model.eval().to(device)
        self.resolution = resolution
        self.include_points = True

    def predict_native(self, images):
        views = load_images(list(images), resolution_set=self.resolution)
        return self.model.infer(views, memory_efficient_inference=False,
                                use_amp=True, amp_dtype='bf16', apply_mask=False,
                                mask_edges=False, apply_confidence_mask=False,
                                ignore_calibration_inputs=True, ignore_depth_inputs=True,
                                ignore_pose_inputs=True, use_multiview_confidence=False)

    @staticmethod
    def compact(pred):
        def stack(key):
            return torch.cat([p[key] for p in pred], dim=0).float().cpu().numpy()
        poses = stack('camera_poses')
        w2c = np.zeros_like(poses)
        w2c[:, :3, :3] = poses[:, :3, :3].transpose(0, 2, 1)
        w2c[:, :3, 3] = -np.einsum('nij,nj->ni', w2c[:, :3, :3], poses[:, :3, 3])
        w2c[:, 3, 3] = 1
        return dict(depth=stack('depth_z')[..., 0], extrinsics=w2c,
                    intrinsics=stack('intrinsics'), conf=stack('conf'),
                    world_points=stack('pts3d'), local_points=stack('pts3d_cam'),
                    ray_directions=stack('ray_directions'),
                    depth_along_ray=stack('depth_along_ray')[..., 0],
                    metric_scaling_factor=stack('metric_scaling_factor'))

    def predict(self, images):
        return self.compact(self.predict_native(images))

    def inference(self, image, extrinsics=None, intrinsics=None, export_dir=None,
                  export_format='mini_npz', ref_view_strategy='first', **kwargs):
        if extrinsics is not None or intrinsics is not None or ref_view_strategy != 'first':
            raise ValueError('only image-only, first-reference inference is supported')
        if export_format != 'mini_npz':
            raise ValueError('only compact benchmark output is supported')
        result = self.predict(image)
        if export_dir is not None:
            # Large diagnostic-only arrays are never written in benchmark runs.
            keys = ['depth', 'extrinsics', 'intrinsics', 'conf']
            if self.include_points:
                keys.append('world_points')
            result = {key: result[key] for key in keys}
            result['preprocess_mode'] = np.asarray('mapanything_fixed_mapping')
            dest = Path(export_dir) / 'exports/mini_npz/results.npz'
            dest.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(dest, **result)
        return result

    def flush(self):
        pass

    def close(self):
        pass
