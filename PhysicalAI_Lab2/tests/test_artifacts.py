"""Проверки функций контроля результатов без запуска MuJoCo."""
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from collect_results import collect, read_last_mean_reward
from inference import select_checkpoint


class ArtifactTests(unittest.TestCase):
    def test_checkpoint_number_sorting(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for name in ('model_20.pt', 'model_100.pt', 'model_5.pt'):
                (root/name).write_bytes(b'test-only')
            self.assertEqual(select_checkpoint(root).name, 'model_100.pt')

    def test_empty_logs_do_not_create_metrics(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            result = collect(root)
            self.assertEqual(len(result), 5)
            self.assertTrue(all(r['mean_reward'] == '' for r in result))
            self.assertTrue(all(r['SR (k/10)'] == '' for r in result))
            self.assertTrue((root/'results/observations_real.csv').exists())

    def test_training_log_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root/'train_console.log').write_text('Mean reward: 1.25\nMean reward: 4.50\n', encoding='utf8')
            self.assertEqual(read_last_mean_reward(root), 4.5)

    def test_summary_requires_checkpoint_and_completed_flag(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            folder = root/'logs'/'baseline'
            folder.mkdir(parents=True)
            (folder/'training_summary.json').write_text(json.dumps({'completed': True, 'seconds': 5}), encoding='utf8')
            (folder/'inference_summary.json').write_text(json.dumps({'episodes': 10, 'successes': 8}), encoding='utf8')
            (folder/'train_console.log').write_text('Mean reward: 12.50\n', encoding='utf8')
            self.assertEqual(collect(root)[0]['SR (k/10)'], '')
            (folder/'model_1.pt').write_bytes(b'fixture, not a real checkpoint')
            res = collect(root)
            self.assertEqual(res[0]['SR (k/10)'], '8/10')
            self.assertEqual(res[0]['mean_reward'], 12.50)
            self.assertEqual(res[0]['Время обучения (с)'], 5)


if __name__ == '__main__':
    unittest.main()
