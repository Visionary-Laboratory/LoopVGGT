#!/usr/bin/env python3
"""Compare generated measurements with the paper's printed reference tables."""
from __future__ import annotations

import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
import io
from pathlib import Path
import re
import statistics
import sys

from summarize import MODELS, ROOT, collect, metric_specs

MODEL_NAMES = {'VGGT': 'vggt', 'Pi3': 'pi3', 'DA3': 'da3',
               'MapAnything': 'mapanything', 'VGGT-Ω': 'vggt-omega'}
METRICS = {'AUC@3': ('camera', 'auc03'), 'AUC@30': ('camera', 'auc30'),
           'F1': ('reconstruction', 'fscore'), 'Distance': ('reconstruction', 'overall'),
           'δ1.25': ('depth', 'delta_1.25'), 'AbsRel': ('depth', 'abs_rel')}
AGGREGATES = [('delta_auc03', 'camera', 'auc03', False),
              ('delta_auc30', 'camera', 'auc30', False),
              ('delta_fscore', 'reconstruction', 'fscore', False),
              ('distance_reduction', 'reconstruction', 'overall', True),
              ('delta_accuracy', 'depth', 'delta_1.25', False),
              ('absrel_reduction', 'depth', 'abs_rel', True)]


def key(row):
    return tuple(row[k] for k in ('model', 'mode', 'dataset', 'task', 'metric'))


def references(path=ROOT / 'docs/paper_metrics.md'):
    rows, table, headers = [], None, None
    for line in path.read_text().splitlines():
        heading = re.match(r'## Table ([1-6]):', line)
        if heading:
            table, headers = int(heading[1]), None
        if table is None or not line.startswith('|'):
            continue
        cells = [cell.strip() for cell in line.strip().strip('|').split('|')]
        if cells[0] == 'Model':
            headers = cells
            continue
        if set(cells[0]) <= {'-', ':'}:
            continue
        if headers is None or len(cells) != len(headers):
            raise ValueError(f'malformed reference row in Table {table}')
        model = MODEL_NAMES[cells[0]]
        for i, value in enumerate(cells[1 if table == 1 else 2:]):
            if value in {'—', '–', '-'}:
                continue
            number = Decimal(value)
            if not number.is_finite():
                raise ValueError('reference values must be finite')
            if table == 1:
                dataset, task, metric, mode = 'all', 'aggregate', AGGREGATES[i][0], 'delta'
            else:
                dataset, label = headers[i + 2].rsplit(' ', 1)
                task, metric = METRICS[label]
                mode = cells[1]
            rows.append(dict(table=table, model=model, mode=mode, dataset=dataset,
                             task=task, metric=metric, expected=value))
    keys = [key(row) for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError('duplicate reference metric')
    expected = {(model, mode, spec['dataset'], spec['task'], spec['metric'])
                for model in MODELS for mode in ('raw', 'loop')
                for spec in metric_specs(model, mode)}
    for model in MODELS:
        for label, task, metric, _ in AGGREGATES:
            if any(spec['task'] == task and spec['metric'] == metric
                   for spec in metric_specs(model, 'raw')):
                expected.add((model, 'delta', 'all', 'aggregate', label))
    if set(keys) != expected:
        raise ValueError('reference tables do not cover exactly the supported main-table metrics')
    return rows


def aggregate_values(values, models):
    aggregates = {}
    for model in models:
        for label, task, metric, relative in AGGREGATES:
            datasets = [spec['dataset'] for spec in metric_specs(model, 'raw')
                        if spec['task'] == task and spec['metric'] == metric]
            if not datasets:
                continue
            changes = []
            for dataset in datasets:
                raw = values.get((model, 'raw', dataset, task, metric))
                loop = values.get((model, 'loop', dataset, task, metric))
                if raw is None or loop is None or (relative and raw == 0):
                    break
                changes.append(100 * (raw - loop) / raw if relative else loop - raw)
            aggregates[(model, 'delta', 'all', 'aggregate', label)] = (
                statistics.fmean(changes) if len(changes) == len(datasets) else None)
    return aggregates


def compare(measurements, targets, models):
    values = {key(row): row['paper_value'] for row in measurements}
    values.update(aggregate_values(values, models))
    rows = []
    for target in targets:
        if target['model'] not in models:
            continue
        measured = values.get(key(target))
        row = dict(target, measured=measured, difference=None, status='missing')
        if measured is not None:
            expected = Decimal(target['expected'])
            rounded = Decimal(str(measured)).quantize(expected, rounding=ROUND_HALF_UP)
            row.update(difference=measured - float(expected),
                       status='match' if rounded == expected else 'different')
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'results')
    parser.add_argument('--model', choices=[*MODELS, 'all'], default='all')
    parser.add_argument('--output', type=Path, help='write comparison CSV here instead of stdout')
    parser.add_argument('--allow-incomplete', action='store_true',
                        help='diagnose partial results; missing cells still fail the comparison')
    args = parser.parse_args()
    models = MODELS if args.model == 'all' else [args.model]
    try:
        targets = references()
        measurements = collect(args.output_dir, models, ['raw', 'loop'],
                               require_complete=not args.allow_incomplete)
        rows = compare(measurements, targets, models)
    except (ValueError, KeyError, OSError, TypeError, RuntimeError) as error:
        parser.error(str(error))
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(buf.getvalue())
    else:
        sys.stdout.write(buf.getvalue())
    counts = {status: sum(row['status'] == status for row in rows)
              for status in ('match', 'different', 'missing')}
    print(f"Paper comparison: {counts['match']} match printed precision; "
          f"{counts['different']} differ; {counts['missing']} missing.", file=sys.stderr)
    if counts['different'] or counts['missing']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
