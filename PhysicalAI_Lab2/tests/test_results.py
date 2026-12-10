"""Проверки согласованности результатов отчёта, 50 эпизодов и кривых."""
import csv
import sys
import unittest
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sync_report_results import build, read_csv

ROOT = Path(__file__).resolve().parents[1]


class ReportResultsTests(unittest.TestCase):
    def test_summary_has_all_experiments(self):
        rows = read_csv(ROOT / 'results' / 'observations.csv')
        self.assertEqual(len(rows), 5)
        self.assertEqual({r['Эксперимент'] for r in rows}, {
            'baseline', 'num_envs_2048', 'box_target_strong', 'qpos_strong', 'box_target_half'})

    def test_inference_sr_from_50_episodes(self):
        rows = read_csv(ROOT / 'results' / 'inference_episodes.csv')
        self.assertEqual(len(rows), 50)
        summary = {r['Эксперимент']: r['SR (k/10)']
                   for r in read_csv(ROOT / 'results' / 'observations.csv')}
        for name in summary:
            relevant = [r for r in rows if r['Эксперимент'] == name]
            self.assertEqual(len(relevant), 10)
            successes = sum(int(r['Успех']) for r in relevant)
            self.assertEqual(f'{successes}/10', summary[name])
            self.assertTrue(all(int(r['Успех']) == int(Decimal(r['Расстояние до цели, м'].replace(',', '.')) < Decimal('0.05'))
                                for r in relevant))

    def test_qpos_mismatch(self):
        rows = {r['Эксперимент']: r for r in read_csv(ROOT / 'results' / 'observations.csv')}
        base = rows['baseline']
        qpos = rows['qpos_strong']
        self.assertEqual(base['SR (k/10)'], '9/10')
        self.assertEqual(qpos['SR (k/10)'], '0/10')
        self.assertEqual(qpos['mean_reward'], '4487,16')
        self.assertEqual(qpos['Δ mean_reward'], '3138,54')
        self.assertEqual(qpos['Δ SR (п.п.)'], '-90')

    def test_build_reproducibility(self):
        before = (ROOT / 'results' / 'comparison.csv').read_bytes()
        build(ROOT)
        self.assertEqual((ROOT / 'results' / 'comparison.csv').read_bytes(), before)


if __name__ == '__main__':
    unittest.main()
