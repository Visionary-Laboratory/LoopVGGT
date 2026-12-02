#!/usr/bin/env python3
"""Run raw/main-loop inference on a small set of your own images."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def create_api(model, checkpoint, device, workers):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for the released inference protocol')
    if model == 'vggt':
        from run_benchmark import VGGTBenchmarkAPI
        return VGGTBenchmarkAPI(checkpoint, device, torch.bfloat16, preprocess_workers=workers)
    if model == 'vggt-omega':
        from model_adapters.vggt_omega import VGGTOmegaBenchmarkAPI
        return VGGTOmegaBenchmarkAPI(checkpoint, device, torch.bfloat16, preprocess_workers=workers)
    if model == 'pi3':
        from model_adapters.pi3 import Pi3BenchmarkAPI
        api = Pi3BenchmarkAPI(checkpoint, device, torch.bfloat16, preprocess_workers=workers)
        api.configure_output(include_points=True)
        return api
    if model == 'da3':
        from model_adapters.da3 import DA3BenchmarkAPI
        return DA3BenchmarkAPI(checkpoint, device=device)
    if model == 'mapanything':
        from model_adapters.mapanything import MapAnythingBenchmarkAPI
        return MapAnythingBenchmarkAPI(checkpoint, device=device)
    raise ValueError(model)


def attach_loop(model, api, cfg):
    from looped_inference import AlternatingAttentionEulerLoop, OmegaLoopVariant, Pi3AlternatingAttentionEulerLoop
    from looped_inference.da3_local_wrapper import DA3LocalEulerLoop
    from looped_inference.mapanything_wrapper import MapAnythingEulerLoop
    args = (cfg['start'], cfg['end'], cfg['K'])
    if model == 'vggt':
        loop = AlternatingAttentionEulerLoop(api.model.aggregator, *args)
    elif model == 'vggt-omega':
        loop = OmegaLoopVariant(api.model.aggregator, *args, mode=cfg['loop_mode'], unit=cfg['loop_unit'], token_scope=cfg['token_scope'], anchor_beta=cfg['anchor_beta'])
    elif model == 'pi3':
        loop = Pi3AlternatingAttentionEulerLoop(api.model, *args)
    elif model == 'da3':
        loop = DA3LocalEulerLoop(api.model.model.backbone.pretrained, *args)
    else:
        loop = MapAnythingEulerLoop(api.model.info_sharing, *args)
    return loop.attach()


def main():
    config = json.loads((ROOT / 'configs/main.json').read_text())['models']
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True, choices=list(config))
    p.add_argument('--images', nargs='+', required=True, type=Path, help='ordered image paths, or one directory (sorted by filename)')
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--output-dir', type=Path, default=ROOT / 'outputs/demo')
    p.add_argument('--mode', choices=['raw', 'loop', 'both'], default='both')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--preprocess-workers', type=int, default=2)
    a = p.parse_args()
    images = a.images
    if len(images) == 1 and images[0].is_dir():
        images = sorted(p for p in images[0].iterdir() if p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.webp'})
    if not images or any(not x.is_file() for x in images):
        p.error('provide existing RGB images')
    cfg = config[a.model]
    checkpoint = a.checkpoint or ROOT / 'checkpoints' / cfg['checkpoint']
    if not checkpoint.exists():
        p.error(f'missing checkpoint: {checkpoint}')
    modes = ['raw', 'loop'] if a.mode == 'both' else [a.mode]
    for mode in modes:
        if (a.output_dir / mode / 'exports/mini_npz/results.npz').exists():
            p.error(f'existing output for {mode}; choose a new --output-dir')
    api = create_api(a.model, checkpoint, a.device, a.preprocess_workers)
    loop = None
    try:
        for mode in modes:
            if mode == 'loop':
                loop = attach_loop(a.model, api, cfg)
            out = a.output_dir / mode
            api.inference([str(x.resolve()) for x in images], export_dir=out, export_format='mini_npz', ref_view_strategy='first')
            api.flush()
            out.mkdir(parents=True, exist_ok=True)
            (out / 'inputs.json').write_text(json.dumps({'images': [str(x.resolve()) for x in images], 'model': a.model, 'mode': mode, 'configuration': cfg if mode == 'loop' else None}, indent=2) + '\n')
            print(out / 'exports/mini_npz/results.npz')
    finally:
        if loop is not None:
            loop.remove()
        api.close()


if __name__ == '__main__':
    main()
