"""Image-only DA3 Giant 1.1 with native preprocessing and camera-head poses."""

import json
import sys
from pathlib import Path

import numpy as np
from safetensors.torch import load_model

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'third_party/depth-anything-3/src'))
from depth_anything_3.api import DepthAnything3


class DA3BenchmarkAPI:
    def __init__(self, checkpoint, device='cuda', process_res=504):
        checkpoint = Path(checkpoint)
        config = json.loads((checkpoint / 'config.json').read_text())
        if config['model_name'] != 'da3-giant':
            raise ValueError('expected single DA3 Giant, not Nested or Metric')
        self.model = DepthAnything3(model_name='da3-giant')
        load_model(self.model, str(checkpoint / 'model.safetensors'), strict=True)
        self.model.eval().to(device)
        self.process_res = process_res

    def predict_native(self, images):
        return self.model.inference(list(images), process_res=self.process_res,
                                    process_res_method='upper_bound_resize',
                                    ref_view_strategy='first', use_ray_pose=False,
                                    infer_gs=False, export_dir=None)

    @staticmethod
    def compact(pred):
        return {key: np.asarray(getattr(pred, key), dtype=np.float32)
                for key in ('depth', 'extrinsics', 'intrinsics', 'conf')}

    def predict(self, images):
        return self.compact(self.predict_native(images))

    def inference(self, image, extrinsics=None, intrinsics=None, export_dir=None,
                  export_format='mini_npz', ref_view_strategy='first', **kwargs):
        if extrinsics is not None or intrinsics is not None or ref_view_strategy != 'first':
            raise ValueError('only unconditioned, first-reference inference is supported')
        if export_format != 'mini_npz':
            raise ValueError('only compact benchmark output is supported')
        result = self.predict(image)
        if export_dir is not None:
            result['preprocess_mode'] = np.asarray('da3_upper_bound_resize')
            dest = Path(export_dir) / 'exports/mini_npz/results.npz'
            dest.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(dest, **result)
        return result

    def flush(self):
        pass

    def close(self):
        pass
