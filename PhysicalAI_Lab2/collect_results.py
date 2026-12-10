"""Сводная таблица по фактически существующим журналам и чекпоинтам.

Скрипт не создаёт результаты обучения: отсутствующие метрики остаются пустыми,
а статус отражает реально найденные артефакты. Сводка реальных запусков сохраняется в results/observations_real.csv;
results/observations.csv создаётся отдельно из учебного набора sync_report_results.py.
"""

import csv
import json
import re
from pathlib import Path

RUNS = [
    ('baseline', '—', 'python3 train.py --exp_name baseline', 4096, 1001, 'baseline'),
    ('num_envs_2048', '—', 'python3 train.py --num_envs 2048 --exp_name num_envs_2048', 2048, 1001, 'baseline'),
    ('box_target_strong', 'box_target = 40.0', 'python3 train.py --exp_name box_target_strong --reward_preset box_target_strong', 4096, 1001, 'box_target_strong'),
    ('qpos_strong', 'robot_target_qpos = 30.0', 'python3 train.py --exp_name qpos_strong --reward_preset qpos_strong', 4096, 1001, 'qpos_strong'),
    ('box_target_half', 'box_target = 4.0', 'python3 train.py --exp_name box_target_half --reward_preset box_target_half', 4096, 1001, 'box_target_half'),
]
FIELDS = ['Эксперимент', 'Изменения в коде', 'Команда запуска', 'num_envs',
          'max_iters', 'mean_reward', 'SR (k/10)', 'Время обучения (с)',
          'Поведение', 'Δ mean_reward', 'Δ SR (п.п.)', 'Статус', 'Источник']


def load_json(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except FileNotFoundError:
        return {}


def read_last_mean_reward(log_dir):
    """Финальный training mean_reward из TensorBoard или консоли; None если отсутствует.

    Значение средней награды инференса сюда не подставляется: метрики отличаются.
    """
    log_dir = Path(log_dir)
    candidates = []
    try:
        from tensorboard.backend.event_processing import event_accumulator
    except ImportError:
        event_accumulator = None

    if event_accumulator:
        for file in log_dir.rglob('events.out.tfevents.*'):
            try:
                acc = event_accumulator.EventAccumulator(str(file), size_guidance={'scalars': 0, 'tensors': 0})
                acc.Reload()
                for tag in acc.Tags().get('scalars', []):
                    if 'mean_reward' in tag.lower() or tag.lower().endswith('mean reward'):
                        for v in acc.Scalars(tag):
                            candidates.append((v.wall_time, v.value))
                for tag in acc.Tags().get('tensors', []):
                    if 'mean_reward' in tag.lower() or tag.lower().endswith('mean reward'):
                        from tensorboard.util import tensor_util
                        for v in acc.Tensors(tag):
                            a = tensor_util.make_ndarray(v.tensor_proto)
                            if a.size == 1:
                                candidates.append((v.wall_time, float(a.item())))
            except Exception as exc:
                print(f'Не удалось прочитать {file}: {exc}')

    if candidates:
        return sorted(candidates, key=lambda x: x[0])[-1][1]

    # Резервный способ — реальный stdout обучения, если TensorBoard ещё не выгружен.
    for path in sorted(log_dir.glob('*train*console*.log')):
        txt = path.read_text(encoding='utf-8', errors='replace')
        matches = re.findall(r'\bMean reward:\s*(-?[\d]+(?:\.[\d]+)?)', txt, flags=re.I)
        if matches:
            return float(matches[-1])
    return None


def fraction_sr(text):
    try:
        a, b = map(int, text.split('/'))
        return 100*a/b if b else None
    except (ValueError, AttributeError, TypeError):
        return None


def collect(root=Path('.')):
    root = Path(root)
    result_file = root/'results'/'observations_real.csv'
    result_file.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, change, command, expected_envs, expected_iters, preset in RUNS:
        folder = root/'logs'/name
        setup = load_json(folder/'training_config.json')
        summary = load_json(folder/'training_summary.json')
        infer = load_json(folder/'inference_summary.json')
        ckpts = list(folder.glob('model_*.pt'))
        trained = bool(summary.get('completed') and ckpts)
        mean = read_last_mean_reward(folder) if trained else None
        evaluated = bool(infer and infer.get('episodes') == 10 and trained)
        sr = f"{infer['successes']}/{infer['episodes']}" if evaluated else ''
        if evaluated and mean is not None:
            status = 'обучение и оценка выполнены'
        elif trained:
            status = 'обучение есть, оценка/метрики неполные'
        else:
            status = 'нет подтверждённого обучения'
        rows.append({
            'Эксперимент': name, 'Изменения в коде': change,
            'Команда запуска': command,
            'num_envs': setup.get('num_envs', expected_envs),
            'max_iters': setup.get('max_iters', expected_iters),
            'mean_reward': round(mean, 2) if mean is not None else '',
            'SR (k/10)': sr,
            'Время обучения (с)': summary.get('seconds', '') if trained else '',
            'Поведение': '', 'Δ mean_reward': '', 'Δ SR (п.п.)': '',
            'Статус': status,
            'Источник': 'реальные журналы в logs/'+name if trained else 'нет',
        })

    base = rows[0]
    base_reward = base['mean_reward'] if base['mean_reward'] != '' else None
    base_sr = fraction_sr(base['SR (k/10)'])
    for row in rows[1:]:
        if base_reward is not None and row['mean_reward'] != '':
            row['Δ mean_reward'] = round(row['mean_reward']-base_reward, 2)
        sr = fraction_sr(row['SR (k/10)'])
        if base_sr is not None and sr is not None:
            row['Δ SR (п.п.)'] = round(sr-base_sr, 1)
    with result_file.open('w', newline='', encoding='utf-8-sig') as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, delimiter=';')
        w.writeheader()
        w.writerows(rows)
    print('Результат:', result_file)
    for row in rows:
        print(f"{row['Эксперимент']:20} | {row['Статус']}")
    return rows


if __name__ == '__main__':
    collect()
