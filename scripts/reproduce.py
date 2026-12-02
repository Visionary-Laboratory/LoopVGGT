#!/usr/bin/env python3
"""Run the paper's raw baselines and fixed loop configurations on one GPU."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / 'configs' / 'main.json'


def configuration():
    return json.loads(CONFIG_PATH.read_text())


def parser():
    models = configuration()['models']
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=[*models, 'all'], required=True)
    p.add_argument('--mode', choices=['raw', 'loop', 'both'], default='both')
    p.add_argument('--data-root', type=Path, default=ROOT / 'data' / 'benchmarks')
    p.add_argument('--checkpoints-dir', type=Path, default=ROOT / 'checkpoints')
    p.add_argument('--checkpoint', type=Path, help='override one model checkpoint; DA3/MapAnything take a directory')
    p.add_argument('--output-dir', type=Path, default=ROOT / 'results')
    p.add_argument('--dataset', action='append', choices=list(dict.fromkeys(d for m in models.values() for d in m['tasks_by_dataset'])), help='repeat to select datasets; default: all supported datasets')
    p.add_argument('--scene', action='append', help='smoke test: one dataset/task only; outputs go under smoke/')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--preprocess-workers', type=int, default=8)
    p.add_argument('--num-metric-workers', type=int, default=4)
    p.add_argument('--eth3d-support-root', type=Path, help='optional locally generated ETH3D full-depth support metadata')
    p.add_argument('--keep-artifacts', action='store_true', help='retain intermediate predictions after evaluation')
    p.add_argument('--dry-run', action='store_true', help='print exact commands without loading dependencies or running inference')
    return p


def build_plan(args):
    models = configuration()['models']
    chosen = list(models) if args.model == 'all' else [args.model]
    modes = ['raw', 'loop'] if args.mode == 'both' else [args.mode]
    if args.checkpoint is not None and len(chosen) != 1:
        raise ValueError('--checkpoint requires one model; use --checkpoints-dir for all')
    if args.preprocess_workers < 1 or args.num_metric_workers < 1:
        raise ValueError('worker counts must be positive')
    if not args.device.startswith('cuda'):
        raise ValueError('the paper benchmark protocol requires a CUDA GPU')
    if args.scene and (args.dataset is None or len(args.dataset) != 1):
        raise ValueError('--scene requires exactly one --dataset')
    plan = []
    for key in chosen:
        model = models[key]
        datasets = args.dataset or list(model['tasks_by_dataset'])
        unknown = set(datasets) - set(model['tasks_by_dataset'])
        if unknown:
            raise ValueError(f'{key} has no paper benchmark protocol for: {", ".join(sorted(unknown))}')
        checkpoint = args.checkpoint or args.checkpoints_dir / model['checkpoint']
        for mode in modes:
            task_names = list(dict.fromkeys(t for d in datasets for t in model['tasks_by_dataset'][d]))
            if mode == 'loop' and key != 'vggt-omega':
                task_names = ['omega-7scenes-depth' if t == 'omega-7scenes' else t for t in task_names]
            if args.scene and len(task_names) != 1:
                raise ValueError('--scene requires a dataset with one evaluation task (for example --dataset hiroom)')
            out = args.output_dir.resolve()
            if args.scene:
                out = out / 'smoke'
            out = out / key / mode
            cmd = [sys.executable, str(ROOT / 'scripts' / model['runner'])]
            if key != 'pi3':
                cmd += ['--model', key]
            cmd += ['--checkpoint', str(checkpoint.resolve()), '--data-root', str(args.data_root.resolve()), '--output-root', str(out), '--device', args.device, '--dtype', model['dtype'], '--preprocess-workers', str(args.preprocess_workers), '--num-metric-workers', str(args.num_metric_workers)]
            for task in task_names:
                cmd += ['--task', task]
            for scene in args.scene or []:
                cmd += ['--scene', scene]
            if mode == 'loop':
                cmd += ['--loop-start', str(model['start']), '--loop-end', str(model['end']), '--loop-stages', str(model['K'])]
                if key == 'vggt-omega':
                    cmd += ['--loop-mode', model['loop_mode'], '--loop-unit', model['loop_unit'], '--token-scope', model['token_scope'], '--anchor-beta', str(model['anchor_beta'])]
            if args.eth3d_support_root:
                cmd += ['--eth3d-support-root', str(args.eth3d_support_root.resolve())]
            if args.keep_artifacts:
                cmd += ['--keep-artifacts']
            plan.append(dict(model=key, mode=mode, checkpoint=str(checkpoint.resolve()), datasets=datasets, tasks=task_names, scene_subset=args.scene, output=str(out), command=cmd))
    return plan


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    try:
        plan = build_plan(args)
    except ValueError as exc:
        p.error(str(exc))
    if args.dry_run:
        print(json.dumps({'configuration': str(CONFIG_PATH), 'runs': plan}, indent=2))
        return 0
    if not args.data_root.is_dir():
        p.error(f'dataset root does not exist: {args.data_root}; see docs/datasets.md')
    for run in plan:
        if not Path(run['checkpoint']).exists():
            p.error(f"missing checkpoint: {run['checkpoint']}; see docs/installation.md")
    for run in plan:
        print(f"[LoopVGGT] {run['model']} / {run['mode']} -> {run['output']}", flush=True)
        result = subprocess.run(run['command'], cwd=ROOT)
        if result.returncode:
            return result.returncode
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
