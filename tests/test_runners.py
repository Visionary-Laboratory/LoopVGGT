"""Dependency-free runner, result validation and resume contract tests."""

import contextlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_vggt_benchmark_suite as suite
import runtime_state as state
import validate_results as validator
import summarize


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def results(work, task, scenes, data):
    if task in validator.DA3_TASKS:
        for relative, _, fields in validator.DA3_TASKS[task]:
            row = {f: 0.5 for f in fields}
            dump(work / relative, {**{scene: row for scene in scenes}, 'mean': row})
    else:
        spec = validator.OMEGA_TASKS[task]
        fields = validator.DEPTH_FIELDS if spec['metrics'] == 'depth' else validator.BOTH_FIELDS
        row = {f: (10 if f == 'valid_pixels' else 0.5) for f in fields}
        suffix = '_depth' if spec['metrics'] == 'depth' else ''
        dump(work / f'metrics_per_scene{suffix}.json', {scene: row for scene in scenes})
        summary = {'abs_rel': 0.5, 'delta_1.25': 0.5, 'valid_pixels': 10 * len(scenes),
                   'metrics': spec['metrics'], 'sampling': spec['sampling'],
                   'frames_per_scene': 10, 'seed': 42, 'scenes': len(scenes)}
        if spec['metrics'] == 'both':
            summary.update({f: 0.5 for f in validator.POSE_FIELDS})
        dump(work / f'metrics_summary{suffix}.json', summary)
        dump(work / 'samples.json', {scene: [str(data / scene / f'{i}.jpg') for i in range(10)] for scene in scenes})


class RunnerChecks(unittest.TestCase):
    def test_all_model_dry_runs_stdlib_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            for model in ('vggt', 'vggt-omega', 'pi3', 'da3', 'mapanything'):
                script = ('run_pi3_benchmark_suite.py' if model == 'pi3' else 'run_geometry_benchmark_suite.py'
                          if model in ('da3', 'mapanything') else 'run_vggt_benchmark_suite.py')
                args = [] if model == 'pi3' else ['--model', model]
                for loop in (False, True):
                    cmd = [sys.executable, '-S', str(ROOT/'scripts'/script), *args,
                           '--checkpoint', str(Path(tmp)/'weights'), '--data-root', str(Path(tmp)/'data'),
                           '--output-root', str(Path(tmp)/'not-created'), '--dry-run']
                    if loop:
                        start, end, stages = {'vggt': (5, 8, 4), 'pi3': (4, 8, 3), 'da3': (6, 6, 3),
                                              'mapanything': (2, 3, 2), 'vggt-omega': (8, 9, 4)}[model]
                        cmd += ['--loop-start', str(start), '--loop-end', str(end), '--loop-stages', str(stages)]
                    data = json.loads(subprocess.check_output(cmd, text=True))
                    self.assertEqual(len(data['tasks']), 6 if model == 'vggt-omega' else 12)
                    self.assertEqual(data['mode'], 'loop' if loop else 'raw')
                    if model != 'vggt-omega':
                        self.assertIn('omega-7scenes-depth' if loop else 'omega-7scenes', data['tasks'])
            self.assertFalse((Path(tmp)/'not-created').exists())

    def test_validator_rejects_bad_aggregate_and_partial_full_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            results(work, 'da3-dtu64', ['scan105'], work/'data')
            validator.validate_task(work, 'da3-dtu64', ['scan105'])
            with self.assertRaises(validator.ValidationError):
                validator.validate_task(work, 'da3-dtu64')
            path = work/'metric_results/dtu64_pose.json'
            value = json.loads(path.read_text()); value['mean']['auc03'] = 0.9; dump(path,value)
            with self.assertRaises(validator.ValidationError):
                validator.validate_task(work, 'da3-dtu64', ['scan105'])
            path.write_text('{"a": 1, "a": 2}')
            with self.assertRaises(validator.ValidationError):
                validator.load_json(path)

    def test_sample_identity_is_portable_and_rejects_escape(self):
        one = {'scene': [f'/machine-one/data/scene/{i}.jpg' for i in range(10)]}
        two = {'scene': [f'/machine-two/datasets/scene/{i}.jpg' for i in range(10)]}
        a = validator.normalized_samples_digest(one, Path('samples.json'), Path('/machine-one/data'))
        b = validator.normalized_samples_digest(two, Path('samples.json'), Path('/machine-two/datasets'))
        self.assertEqual(a,b)
        one['scene'][0] = '/elsewhere/image.jpg'
        with self.assertRaises(validator.ValidationError):
            validator.normalized_samples_digest(one,Path('samples.json'),Path('/machine-one/data'))

    def test_manifest_and_completed_results_tamper_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            options = types.SimpleNamespace(scene=['scan105'],data_root=root/'data')
            first = {'checkpoint': 'one', 'loop': None}
            with state.run_lock(root):
                identity = state.ensure_manifest(root, first)
                self.assertEqual(identity,state.ensure_manifest(root,first))
                with self.assertRaises(RuntimeError):
                    state.ensure_manifest(root, {'checkpoint':'two','loop':None})
                work = root/'da3-dtu64'
                results(work,'da3-dtu64',options.scene,options.data_root)
                state.mark_complete(work,'da3-dtu64',identity,options)
                self.assertTrue(state.is_complete(work,'da3-dtu64',identity,options))
                path = work/'metric_results/dtu64_pose.json'
                path.write_text(path.read_text()+' ')
                with self.assertRaises(RuntimeError):
                    state.is_complete(work,'da3-dtu64',identity,options)

    def test_task_lifecycle_one_load_bounded_artifacts_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); data=root/'data'; data.mkdir(); checkpoint=root/'weights.pt'; checkpoint.write_bytes(b'fixture')
            argv = ['--checkpoint',str(checkpoint),'--data-root',str(data),'--output-root',str(root/'out'),
                    '--task','da3-7scenes','--task','omega-7scenes-depth','--scene','chess']
            events=[]
            class Model:
                def to(self, device): events.append(('move',str(device))); return self
            class API:
                model=Model()
                def close(self): events.append(('close',))
            def factory(options): events.append(('load',)); return API()
            def infer(task,work,options,api):
                self.assertFalse(list((root/'out').rglob('*.npz')))
                (work/'predictions.npz').write_bytes(b'prediction')
                events.append(('infer',task.name))
            def evaluate(task,work,options):
                events.append(('eval',task.name)); results(work,task.name,options.scene,options.data_root)
            torch = types.SimpleNamespace(cuda=types.SimpleNamespace(
                is_available=lambda: True, is_bf16_supported=lambda: True,
                device=lambda _: contextlib.nullcontext(), empty_cache=lambda:None))
            with patch.dict(sys.modules,{'torch':torch}), patch.object(suite,'infer_task',infer), patch.object(suite,'run_eval',evaluate):
                suite.run_suite(suite.parse_args(argv),factory)
                suite.run_suite(suite.parse_args(argv),factory)
            self.assertEqual(events.count(('load',)),1)
            self.assertEqual(events.count(('close',)),1)
            self.assertFalse(list((root/'out').rglob('*.npz')))
            self.assertLess(events.index(('move','cpu')),events.index(('eval','omega-7scenes-depth')))
            self.assertIn(('move','cuda:0'),events)
            self.assertTrue(json.loads((root/'out/run_complete.json').read_text())['smoke_only'])


    def test_summary_paths_match_all_runner_protocols(self):
        for model in summarize.MODELS:
            for mode in ('raw', 'loop'):
                specs = summarize.metric_specs(model, mode)
                tasks = (suite.VGGT_OMEGA_TASKS if model == 'vggt-omega' else
                         suite.LOOP_TASKS if mode == 'loop' else suite.RAW_TASKS)
                self.assertEqual({spec['relative'].split('/', 1)[0] for spec in specs}, set(tasks))
                for spec in specs:
                    task, relative = spec['relative'].split('/', 1)
                    self.assertIn(relative, validator.required_files(task))

    def test_summary_rejects_smoke_flags_in_either_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / 'vggt' / 'raw'
            for manifest, completion in (
                ({'scenes': ['chess']}, {'smoke_only': False}),
                ({'smoke_only': True}, {'smoke_only': False}),
                ({'scenes': None}, {'smoke_only': True}),
            ):
                with self.subTest(manifest=manifest, completion=completion):
                    dump(run / 'run_manifest.json', manifest)
                    dump(run / 'run_complete.json', completion)
                    result = subprocess.run([
                        sys.executable, '-S', str(ROOT / 'scripts' / 'summarize.py'),
                        '--output-dir', str(root), '--model', 'vggt', '--mode', 'raw',
                        '--require-complete',
                    ], capture_output=True, text=True)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn('smoke-only results', result.stderr)

    def test_summary_accepts_validated_suite_and_rejects_result_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            run = output / 'vggt' / 'raw'
            data = output / 'data'
            options = types.SimpleNamespace(scene=None, data_root=data)
            manifest = {'model': 'vggt', 'mode': 'raw', 'scenes': None,
                        'data_root': str(data), 'tasks': list(suite.RAW_TASKS)}
            run_identity = state.identity(manifest)
            dump(run / 'run_manifest.json', manifest)
            fixture_protocols = {}
            for task in suite.RAW_TASKS:
                scenes = (validator.DA3_TASKS[task][0][1] if task in validator.DA3_TASKS
                          else validator.OMEGA_TASKS[task]['scenes'])
                results(run / task, task, scenes, data)
                if task in validator.OMEGA_TASKS:
                    # A synthetic frame protocol exercises the same strict
                    # schema and checksum checks without shipping real data.
                    samples_path = run / task / 'samples.json'
                    digest = validator.normalized_samples_digest(
                        json.loads(samples_path.read_text()), samples_path, data)
                    fixture_protocols[task] = dict(validator.OMEGA_TASKS[task], sample_digest=digest)
            with patch.dict(validator.OMEGA_TASKS, fixture_protocols):
                for task in suite.RAW_TASKS:
                    state.mark_complete(run / task, task, run_identity, options)
                dump(run / 'run_complete.json', {'model': 'vggt', 'tasks': list(suite.RAW_TASKS),
                                                'identity': run_identity, 'smoke_only': False})
                rows = summarize.collect(output, ['vggt'], ['raw'], require_complete=True)
                self.assertEqual(len(rows), 39)
                self.assertTrue(all(row['status'] == 'available' for row in rows))
                path = run / 'da3-7scenes' / validator.required_files('da3-7scenes')[0]
                path.write_text(path.read_text() + ' ')
                with self.assertRaisesRegex(RuntimeError, 'validated results changed'):
                    summarize.collect(output, ['vggt'], ['raw'], require_complete=True)


if __name__ == '__main__':
    unittest.main(verbosity=2)
