"""Checkpoint downloads must verify bytes before exposing any model file."""
import hashlib
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('download_checkpoints', ROOT / 'scripts/download_checkpoints.py')
checkpoints = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checkpoints)


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.payload = b'checkpoint test payload'
        self.entry = {'remote': 'weights/model.pt', 'bytes': len(self.payload),
                      'sha256': hashlib.sha256(self.payload).hexdigest()}
        self.config = {'gated': True, 'modelscope': {'repo_id': 'example/model', 'revision': 'pinned-revision'}}

    def test_mirror_pins_revision_and_publishes_verified_bytes(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'model.pt'
            with patch.object(checkpoints.urllib.request, 'urlopen', return_value=io.BytesIO(self.payload)) as request:
                checkpoints.download(self.config, self.entry, path, 'modelscope')
            self.assertEqual(path.read_bytes(), self.payload)
            self.assertEqual(list(Path(td).iterdir()), [path])
            url = request.call_args.args[0].full_url
            self.assertIn('Revision=pinned-revision', url)
            self.assertIn('FilePath=weights%2Fmodel.pt', url)

    def test_same_length_corruption_is_rejected_and_staging_removed(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'model.pt'
            with patch.object(checkpoints.urllib.request, 'urlopen', return_value=io.BytesIO(b'x' * len(self.payload))):
                with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
                    checkpoints.download(self.config, self.entry, path, 'modelscope')
            self.assertEqual(list(Path(td).iterdir()), [])

    def test_existing_destination_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'model.pt'
            path.write_bytes(b'keep existing file')
            with patch.object(checkpoints.urllib.request, 'urlopen', return_value=io.BytesIO(self.payload)):
                with self.assertRaises(ValueError):
                    checkpoints.download(self.config, self.entry, path, 'modelscope')
            self.assertEqual(path.read_bytes(), b'keep existing file')
            self.assertEqual(list(Path(td).iterdir()), [path])

    def test_auto_uses_verified_mirror_only_for_gated_models(self):
        self.assertEqual(checkpoints.choose_source(self.config, 'auto'), 'modelscope')
        self.assertEqual(checkpoints.choose_source({}, 'auto'), 'huggingface')
        self.assertEqual(checkpoints.choose_source(self.config, 'huggingface'), 'huggingface')
        with self.assertRaises(ValueError):
            checkpoints.choose_source({}, 'modelscope')


if __name__ == '__main__':
    unittest.main()
