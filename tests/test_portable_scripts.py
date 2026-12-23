"""CLI portability checks; no GPU inference or scientific evaluation is performed."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
from local_utils import load_network_manifest

ROOT = Path(__file__).resolve().parents[1]


class PortableScriptsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='portable paths with spaces ')
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)

    def cli(self, script, *args, success=True):
        result = subprocess.run([sys.executable, str(ROOT / script), *map(str, args)],
                                cwd=self.directory, capture_output=True, text=True)
        if success:
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        return result

    def manifest(self):
        models = self.directory / 'models and config'
        models.mkdir()
        # Path-discovery placeholder only; never loaded as a pickle.
        (models / 'chosen checkpoint.pkl').write_bytes(b'path fixture')
        manifest = models / 'models.json'
        manifest.write_text(json.dumps({'L9-L11_x1.05': 'chosen checkpoint.pkl'}))
        return manifest

    def test_all_help_commands_work_outside_repository(self):
        for script in ['test.py', 'test_gs.py', 'compare_gs.py', 'stack_test_results.py',
                       'check_alpha.py', 'histogram_equalization.py',
                       'check_data_leakage.py', 'create_graded_masks.py']:
            with self.subTest(script=script):
                self.assertIn('usage:', self.cli(script, '--help').stdout)

    def test_manifest_paths_are_relative_to_json_not_cwd(self):
        manifest = self.manifest()
        result = load_network_manifest(manifest)
        self.assertEqual(result['L9-L11_x1.05'], str((manifest.parent / 'chosen checkpoint.pkl').resolve()))

    def test_invalid_manifest_fails_with_specific_path(self):
        manifest = self.directory / 'missing.json'
        manifest.write_text(json.dumps({'model': 'missing.pkl'}))
        result = self.cli('test_gs.py', '--models-json', manifest, '--dry-run', success=False)
        self.assertIn(str(self.directory / 'missing.pkl'), result.stderr)
        manifest.write_text(json.dumps({'../escape': 'anything.pkl'}))
        with self.assertRaisesRegex(ValueError, 'Invalid model label'):
            load_network_manifest(manifest)

    def test_grid_test_dry_run_uses_real_default_data_outside_repository(self):
        manifest = self.manifest()
        output = self.directory / 'new test output'
        result = self.cli('test_gs.py', '--models-json', manifest, '--outdir', output, '--dry-run')
        self.assertIn('16 test pairs', result.stdout)
        self.assertFalse(output.exists())

    def test_image_helpers_accept_spaces_and_mixed_filename_padding(self):
        # Temporary layout fixtures made from an existing sample, not generated GAN data.
        source = ROOT / 'data_train_test_gray/test/images/image_136.png'
        output = self.directory / 'equalized images/output.png'
        self.cli('histogram_equalization.py', '--input', source, '--output', output)
        self.assertTrue(output.is_file())
        results = self.directory / 'model results'
        with Image.open(source) as image:
            tile = image.resize((32, 32)).convert('L')
        for name, filename in [('model-A', 'sample_000.png'), ('model-B', 'sample_0000.png')]:
            folder = results / name / 'comparisons'
            folder.mkdir(parents=True)
            panel = Image.new('L', (96, 72))
            for column in range(3):
                panel.paste(tile, (column * 32, 40))
            panel.save(folder / filename)
        combined = self.directory / 'combined output/rows.png'
        self.cli('stack_test_results.py', '--input-dir', results / 'model-A/comparisons', '--output', combined)
        self.assertTrue(combined.is_file())
        comparison = self.directory / 'comparison output'
        self.cli('compare_gs.py', '--results-dir', results, '--outdir', comparison)
        self.assertEqual(len(list(comparison.glob('comparison_*.png'))), 1)

    def test_missing_audit_data_is_an_error_not_a_false_pass(self):
        result = self.cli('check_data_leakage.py', '--data-root', self.directory / 'absent', success=False)
        self.assertIn('Missing data directory', result.stderr)
        self.assertNotIn('PASS', result.stdout)

    def test_slurm_spooled_script_uses_submit_directory(self):
        script = self.directory / 'spooled job.sh'
        script.write_text((ROOT / 'run_stylegan3.sh').read_text())
        env = os.environ.copy()
        for name in ('REPO_DIR', 'TRAIN_DATA', 'TEST_DATA', 'OUTDIR', 'GPUS'):
            env.pop(name, None)
        env.update(PYTHON=sys.executable, SLURM_SUBMIT_DIR=str(ROOT))
        result = subprocess.run(['bash', str(script), '--dry-run'], cwd=self.directory,
                                env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn(str(ROOT / 'data_train_test_gray/test'), result.stdout)
        self.assertIn('Dry run; exiting.', result.stdout)

    def test_metrics_reports_stale_dataset_path_before_gpu_launch(self):
        from click.testing import CliRunner
        import calc_metrics
        checkpoint = self.directory / 'copied checkpoint.pkl'
        checkpoint.write_bytes(b'path fixture')
        network = {'G_ema': object(), 'training_set_kwargs': {
            'class_name': 'training.dataset.PairedMaskFolderDataset',
            'path': str(self.directory / 'unavailable original dataset'),
        }}
        with patch.object(calc_metrics.legacy, 'load_network_pkl', return_value=network):
            result = CliRunner().invoke(calc_metrics.calc_metrics, [
                '--network', str(checkpoint), '--metrics', 'none', '--gpus', '1'])
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn('Pass --data', result.output)


if __name__ == '__main__':
    unittest.main()
