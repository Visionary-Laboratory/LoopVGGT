"""The acceptance report must preserve missing cells and numerical differences."""
import importlib.util
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import compare_paper as comparison


class PaperComparisonTests(unittest.TestCase):
    def test_printed_reference_covers_all_tasks_and_aggregates(self):
        rows = comparison.references()
        self.assertEqual(sum(row['table'] != 1 for row in rows), 360)
        self.assertEqual(sum(row['table'] == 1 for row in rows), 28)

    def test_match_uses_printed_precision_and_keeps_difference(self):
        target = dict(table=2, model='vggt', mode='raw', dataset='HiRoom',
                      task='camera', metric='auc03', expected='48.19')
        measured = dict(target, paper_value=48.194)
        rows = comparison.compare([measured], [target], ['vggt'])
        self.assertEqual(rows[0]['status'], 'match')
        self.assertAlmostEqual(rows[0]['difference'], .004)
        measured['paper_value'] = 48.196
        self.assertEqual(comparison.compare([measured], [target], ['vggt'])[0]['status'], 'different')
        self.assertEqual(comparison.compare([], [target], ['vggt'])[0]['status'], 'missing')

    def test_relative_reduction_is_mean_of_benchmark_reductions(self):
        values = {}
        datasets = [s['dataset'] for s in comparison.metric_specs('vggt', 'raw')
                    if s['task'] == 'reconstruction' and s['metric'] == 'overall']
        for i, dataset in enumerate(datasets):
            raw = 1000 if i == 0 else 1
            values[('vggt', 'raw', dataset, 'reconstruction', 'overall')] = raw
            values[('vggt', 'loop', dataset, 'reconstruction', 'overall')] = raw * (0.5 if i == 0 else 1)
        aggregates = comparison.aggregate_values(values, ['vggt'])
        self.assertAlmostEqual(aggregates[('vggt', 'delta', 'all', 'aggregate', 'distance_reduction')], 10)
        del values[('vggt', 'loop', datasets[0], 'reconstruction', 'overall')]
        self.assertIsNone(comparison.aggregate_values(values, ['vggt'])[('vggt', 'delta', 'all', 'aggregate', 'distance_reduction')])


if __name__ == '__main__':
    unittest.main()
