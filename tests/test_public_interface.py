"""Checks of release boundaries that must work before downloading model code."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def module(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/'scripts'/f'{name}.py')
    obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj);return obj


class PublicInterfaceTests(unittest.TestCase):
    def test_clean_checkout_plan_is_complete_and_scoped(self):
        result=subprocess.run([sys.executable,str(ROOT/'scripts/reproduce.py'),'--model','all','--dry-run'],capture_output=True,text=True,check=True)
        runs=json.loads(result.stdout)['runs']
        self.assertEqual(len(runs),10)
        for r in runs:
            self.assertEqual(len(r['tasks']),6 if r['model']=='vggt-omega' else 12)
            self.assertNotIn('omega-eth3d-pi3-pose',r['tasks'])
            self.assertEqual('--loop-start' in r['command'],r['mode']=='loop')
        omega=next(r for r in runs if r['model']=='vggt-omega' and r['mode']=='loop')
        c=omega['command']
        self.assertEqual(c[c.index('--token-scope')+1],'patch')
        self.assertEqual(c[c.index('--anchor-beta')+1],'0.125')

    def test_unsupported_dataset_rejected_without_work(self):
        result=subprocess.run([sys.executable,str(ROOT/'scripts/reproduce.py'),'--model','vggt-omega','--dataset','hiroom','--dry-run'],capture_output=True,text=True)
        self.assertNotEqual(result.returncode,0)
        self.assertIn('no paper benchmark protocol',result.stderr)

    def test_subset_runs_cannot_overwrite_full_runs(self):
        m=module('reproduce')
        args=m.parser().parse_args(['--model','pi3','--dataset','hiroom','--scene','example','--dry-run'])
        self.assertTrue(all('/smoke/pi3/' in r['output'] for r in m.build_plan(args)))

    def test_summary_ignores_preaggregated_mean(self):
        m=module('summarize')
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'metrics.json';p.write_text(json.dumps({'a':{'fscore':0.2},'b':{'fscore':0.8},'mean':{'fscore':999}}))
            self.assertEqual(m.read_value(p,{'metric':'fscore','per_scene':True}),0.5)
            p.write_text(json.dumps({'a':{'fscore':0.2},'b':{}}))
            with self.assertRaises(ValueError):m.read_value(p,{'metric':'fscore','per_scene':True})

    def test_missing_results_are_not_zeros(self):
        m=module('summarize')
        with tempfile.TemporaryDirectory() as td:
            rows=m.collect(Path(td),['vggt'],['raw'])
            self.assertEqual(len(rows),39)
            self.assertTrue(all(r['value'] is None and r['status']=='missing' for r in rows))
            result=subprocess.run([sys.executable,str(ROOT/'scripts/summarize.py'),'--model','vggt','--mode','raw','--output-dir',td,'--require-complete'],capture_output=True,text=True)
            self.assertNotEqual(result.returncode,0)


if __name__=='__main__':unittest.main()
