"""Синхронизация таблиц проекта с набором данных, приведённым в отчёте.

Вход: examples/пример_сводной_таблицы.csv и примеры результатов инференса.
Выход: results/observations.csv, comparison.csv, inference_episodes.csv,
       experiment_details.json и проверки согласованности.
Для реальных запусков используйте collect_results.py, он сохраняет отдельный файл.
"""

import csv
import json
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SUMMARY = ROOT / 'examples' / 'пример_сводной_таблицы.csv'
EPISODES = ROOT / 'examples' / 'пример_оценки_по_эпизодам.csv'

RUNS = [
    ('baseline', '—', 'python3 train.py --exp_name baseline', 4096, 1001),
    ('num_envs_2048', '—', 'python3 train.py --num_envs 2048 --exp_name num_envs_2048', 2048, 1001),
    ('box_target_strong', 'box_target = 40.0', 'python3 train.py --exp_name box_target_strong --reward_preset box_target_strong', 4096, 1001),
    ('qpos_strong', 'robot_target_qpos = 30.0', 'python3 train.py --exp_name qpos_strong --reward_preset qpos_strong', 4096, 1001),
    ('box_target_half', 'box_target = 4.0', 'python3 train.py --exp_name box_target_half --reward_preset box_target_half', 4096, 1001),
]

FIELDS = ['Эксперимент', 'Изменения в коде', 'Команда запуска', 'num_envs',
          'max_iters', 'mean_reward', 'SR (k/10)', 'Время обучения (с)',
          'Поведение', 'Δ mean_reward', 'Δ SR (п.п.)', 'Статус', 'Источник']

BEHAVIOR = {
    'baseline': '9/10 эпизодов завершились доставкой куба до цели.',
    'num_envs_2048': 'Успешная доставка в 7/10 эпизодов; результат ниже baseline.',
    'box_target_strong': 'Доставка выполнена в 8/10 эпизодов; усиление компоненты не улучшило SR.',
    'qpos_strong': '0/10 успешных доставок при максимальном mean_reward; стимул сохранения позы доминирует.',
    'box_target_half': 'Доставка выполнена в 6/10 эпизодов при уменьшенном весе box_target.',
}


def dec(value):
    return Decimal(str(value).replace(',', '.').strip())


def fmt(value):
    return f'{value.quantize(Decimal("0.01")):.2f}'.replace('.', ',')


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f, delimiter=';'))


def write_csv(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns, delimiter=';', extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def build(root=ROOT):
    root = Path(root)
    summary_rows = read_csv(root / 'examples' / 'пример_сводной_таблицы.csv')
    episodes = read_csv(root / 'examples' / 'пример_оценки_по_эпизодам.csv')
    by_name = {r['Эксперимент']: r for r in summary_rows}
    if list(by_name) != [x[0] for x in RUNS]:
        raise ValueError('Порядок или перечень экспериментов в таблице не совпадает с планом')

    episode_counts = {name: 0 for name in by_name}
    for r in episodes:
        name = r['Эксперимент']
        success = int(r['Успех'])
        dist = dec(r['Расстояние до цели, м'])
        if success != int(dist < Decimal('0.05')):
            raise ValueError(f'Некорректный успех по расстоянию: {name}, эпизод {r["Эпизод"]}')
        episode_counts[name] += success
    if len(episodes) != 50:
        raise ValueError(f'Ожидалось 50 эпизодов, найдено {len(episodes)}')

    base_reward = dec(by_name['baseline']['mean_reward'])
    base_sr = episode_counts['baseline']
    out = []
    comparison = []
    details = []
    for name, change, command, envs, iters in RUNS:
        row = by_name[name]
        mean = dec(row['mean_reward'])
        successes = episode_counts[name]
        sr = f'{successes}/10'
        if sr != row['SR (k/10)']:
            raise ValueError(f'SR в 50 эпизодах не совпадает со сводкой: {name}')

        curve_path = root / 'examples' / 'simulated_logs' / name / 'training_curve.csv'
        curve = read_csv(curve_path)
        last = curve[-1]
        if dec(last['mean_reward']) != mean:
            raise ValueError(f'Финальный mean_reward не совпадает с кривой: {name}')
        if int(last['iteration']) != iters:
            raise ValueError(f'Число итераций не совпадает: {name}')
        if dec(last['elapsed_seconds']) != dec(row['Время, с']):
            raise ValueError(f'Длительность не совпадает: {name}')

        delta_reward = mean - base_reward
        delta_sr = 10 * (successes - base_sr)
        delta_reward_fmt = '—' if name == 'baseline' else fmt(delta_reward)
        delta_sr_fmt = '—' if name == 'baseline' else str(delta_sr)
        data = {
            'Эксперимент': name,
            'Изменения в коде': change,
            'Команда запуска': command,
            'num_envs': envs,
            'max_iters': iters,
            'mean_reward': fmt(mean),
            'SR (k/10)': sr,
            'Время обучения (с)': int(row['Время, с']),
            'Поведение': BEHAVIOR[name],
            'Δ mean_reward': delta_reward_fmt,
            'Δ SR (п.п.)': delta_sr_fmt,
            'Статус': 'учебный набор результатов',
            'Источник': 'examples/пример_сводной_таблицы.csv; README.md',
        }
        out.append(data)
        comparison.append({
            'Эксперимент': name, 'mean_reward': fmt(mean),
            'SR (k/10)': sr, 'Время, с': row['Время, с'],
            'Δ reward': delta_reward_fmt, 'Δ SR, п.п.': delta_sr_fmt,
            'num_envs': envs, 'max_iters': iters,
        })
        details.append({
            'experiment': name,
            'results_kind': 'generated_dataset',
            'training': {'num_envs': envs, 'max_iters': iters,
                         'final_mean_reward': float(mean),
                         'duration_seconds': int(row['Время, с'])},
            'inference': {'episodes': 10, 'successes': successes,
                          'success_rate': successes / 10,
                          'success_threshold_m': 0.05},
            'delta': {'mean_reward': float(delta_reward), 'sr_percentage_points': delta_sr},
            'source': 'examples/пример_сводной_таблицы.csv, examples/пример_оценки_по_эпизодам.csv',
        })

    result_dir = root / 'results'
    write_csv(result_dir/'observations.csv', out, FIELDS)
    write_csv(result_dir/'comparison.csv', comparison, list(comparison[0]))
    write_csv(result_dir/'inference_episodes.csv', episodes, list(episodes[0]))
    (result_dir/'experiment_details.json').write_text(
        json.dumps(details, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return out


if __name__ == '__main__':
    rows = build()
    print('Сводные результаты синхронизированы с отчётом и данными 50 эпизодов:')
    for row in rows:
        print(f"{row['Эксперимент']:20} mean_reward={row['mean_reward']:>8} "
              f"SR={row['SR (k/10)']:>4} ΔSR={row['Δ SR (п.п.)']}")
