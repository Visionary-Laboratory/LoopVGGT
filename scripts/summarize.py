#!/usr/bin/env python3
"""Collect generated benchmark metrics in the paper's per-dataset layout."""
from __future__ import annotations
import argparse
import csv
import io
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
MODELS = ('vggt', 'pi3', 'da3', 'mapanything', 'vggt-omega')


def metric_specs(model, mode):
    specs = []
    def add(dataset, task, relative, fields, per_scene):
        for field in fields:
            scale = 100.0 if field in {'auc03', 'auc30', 'fscore', 'delta_1.25'} or (dataset == 'HiRoom' and field == 'overall') else 1.0
            specs.append(dict(dataset=dataset, task=task, metric=field, relative=relative, per_scene=per_scene, multiplier=scale, higher_is_better=field not in {'overall', 'abs_rel'}))
    if model == 'vggt-omega':
        for name, slug in [('7Scenes','7scenes'),('NRGBD','nrgbd'),('ETH3D','eth3d'),('DyCheck','dycheck'),('Sintel','sintel'),('TUM-Dynamic','tum-dynamic')]:
            rel=f'omega-{slug}/metrics_summary.json'
            add(name,'camera',rel,('auc03','auc30'),False)
            add(name,'depth',rel,('delta_1.25','abs_rel'),False)
        return specs
    for name, slug, task in [('HiRoom','hiroom','da3-hiroom'),('ETH3D','eth3d','da3-eth3d'),('DTU','dtu64','da3-dtu64'),('7Scenes','7scenes','da3-7scenes'),('ScanNet++','scannetpp','da3-scannetpp')]:
        add(name,'camera',f'{task}/metric_results/{slug}_pose.json',('auc03','auc30'),True)
    for name, slug in [('NRGBD','nrgbd'),('DyCheck','dycheck'),('Sintel','sintel'),('TUM-Dynamic','tum-dynamic')]:
        add(name,'camera',f'omega-{slug}/metrics_summary.json',('auc03','auc30'),False)
    for name, slug, task in [('HiRoom','hiroom','da3-hiroom'),('ETH3D','eth3d','da3-eth3d'),('DTU','dtu','da3-dtu49'),('7Scenes','7scenes','da3-7scenes'),('ScanNet++','scannetpp','da3-scannetpp')]:
        add(name,'reconstruction',f'{task}/metric_results/{slug}_recon_unposed.json',('overall',) if name=='DTU' else ('fscore','overall'),True)
    for name, slug in [('ETH3D','eth3d'),('7Scenes','7scenes'),('NRGBD','nrgbd'),('DyCheck','dycheck'),('Sintel','sintel'),('TUM-Dynamic','tum-dynamic')]:
        if slug=='eth3d': rel='omega-eth3d-legacy-depth/metrics_summary_depth.json'
        elif slug=='7scenes' and mode=='loop': rel='omega-7scenes-depth/metrics_summary_depth.json'
        else: rel=f'omega-{slug}/metrics_summary.json'
        add(name,'depth',rel,('delta_1.25','abs_rel'),False)
    return specs


def read_value(path, spec):
    data = json.loads(path.read_text())
    field = spec['metric']
    if spec['per_scene']:
        scenes = [v for k,v in data.items() if k != 'mean']
        if not scenes or any(not isinstance(v,dict) or field not in v for v in scenes):
            raise ValueError(f'incomplete per-scene metric: {path}/{field}')
        values = [float(v[field]) for v in scenes]
        if not all(math.isfinite(v) for v in values):
            raise ValueError(f'non-finite per-scene metric: {path}/{field}')
        return statistics.fmean(values)
    value=float(data[field])
    if not math.isfinite(value):
        raise ValueError(f'non-finite metric: {path}/{field}')
    return value


def verify_complete_run(output_dir, model, mode):
    """Accept only intact full-suite completions produced by the runners."""
    from types import SimpleNamespace
    from run_vggt_benchmark_suite import RAW_TASKS, LOOP_TASKS, VGGT_OMEGA_TASKS
    from runtime_state import identity, is_complete
    from validate_results import load_json

    root = output_dir / model / mode
    manifest_path = root / 'run_manifest.json'
    completion_path = root / 'run_complete.json'
    if not manifest_path.is_file() or not completion_path.is_file():
        raise ValueError(f'missing full-suite manifest/completion record: {root}')
    manifest = load_json(manifest_path)
    completion = load_json(completion_path)
    if not isinstance(manifest, dict) or not isinstance(completion, dict):
        raise ValueError(f'invalid run manifest/completion record: {root}')
    if manifest.get('scenes') or manifest.get('smoke_only') or completion.get('smoke_only'):
        raise ValueError(f'smoke-only results cannot satisfy --require-complete: {root}')
    expected = set(VGGT_OMEGA_TASKS if model == 'vggt-omega' else LOOP_TASKS if mode == 'loop' else RAW_TASKS)
    if (manifest.get('model') != model or manifest.get('mode') != mode
            or completion.get('model') != model
            or set(manifest.get('tasks', [])) != expected
            or set(completion.get('tasks', [])) != expected):
        raise ValueError(f'run identity or task coverage is not the complete {model}/{mode} suite: {root}')
    run_identity = identity(manifest)
    if completion.get('identity') != run_identity:
        raise ValueError(f'run completion identity does not match its manifest: {root}')
    options = SimpleNamespace(scene=None, data_root=Path(manifest['data_root']))
    for task in sorted(expected):
        if not is_complete(root / task, task, run_identity, options):
            raise ValueError(f'missing validated task completion: {root / task}')


def collect(output_dir, models, modes, *, require_complete=False):
    rows=[]
    for model in models:
        for mode in modes:
            if require_complete:
                verify_complete_run(output_dir, model, mode)
            for spec in metric_specs(model,mode):
                path=output_dir/model/mode/spec['relative']
                row={k:spec[k] for k in ('dataset','task','metric','higher_is_better')}
                row.update(model=model,mode=mode,value=None,paper_value=None,status='missing',source=str(path))
                if path.is_file():
                    value=read_value(path,spec)
                    row.update(value=value,paper_value=value*spec['multiplier'],status='available')
                rows.append(row)
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,default=ROOT/'results')
    p.add_argument('--model',choices=[*MODELS,'all'],default='all')
    p.add_argument('--mode',choices=['raw','loop','both'],default='both')
    p.add_argument('--format',choices=['csv','json'],default='csv')
    p.add_argument('--output',type=Path,help='write to this file instead of stdout')
    p.add_argument('--require-complete',action='store_true',help='require intact validated full-suite results; reject smoke subsets and unfinished runs')
    a=p.parse_args()
    models=MODELS if a.model=='all' else [a.model]
    modes=['raw','loop'] if a.mode=='both' else [a.mode]
    try: rows=collect(a.output_dir,models,modes,require_complete=a.require_complete)
    except (ValueError,KeyError,OSError,TypeError,RuntimeError) as exc: p.error(str(exc))
    missing=sum(r['status']=='missing' for r in rows)
    if a.require_complete and missing: p.error(f'{missing}/{len(rows)} requested metric cells are missing')
    if a.format=='json': text=json.dumps({'complete':missing==0,'missing_cells':missing,'metrics':rows},indent=2,allow_nan=False)+'\n'
    else:
        buf=io.StringIO();writer=csv.DictWriter(buf,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows);text=buf.getvalue()
    if a.output:
        a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(text)
    else: sys.stdout.write(text)
    print(f'Available metrics: {len(rows)-missing}/{len(rows)}. Missing values remain empty.',file=sys.stderr)


if __name__=='__main__': main()
