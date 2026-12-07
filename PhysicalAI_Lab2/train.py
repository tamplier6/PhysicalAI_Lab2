"""PandaPickCube: единый скрипт обучения для пяти контролируемых опытов.

Передаём только ОДНО содержательное изменение относительно baseline:
  --num_envs 2048     (масштаб)
  --reward_preset ... (одна компонента функции награды)

Имена опытов хранятся в отдельной папке logs/<exp_name>/.
"""

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from config import ENV_NAME, build_runner_cfg
from device_utils import configure_cpu_mjx, jax_device_rank, select_device, select_num_envs

PRESETS = ('baseline', 'box_target_strong', 'qpos_strong', 'box_target_half')


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Лабораторная: PPO / PandaPickCube')
    parser.add_argument('--exp_name', required=True, help='Папка в logs/')
    parser.add_argument('--num_envs', type=int, default=None, help='4096 на CUDA или 64 на CPU')
    parser.add_argument('--max_iters', type=int, default=1001)
    parser.add_argument('--reward_preset', choices=PRESETS, default='baseline')
    parser.add_argument('--device', default=None)
    parser.add_argument('--save_interval', type=int, default=50)
    parser.add_argument('--seed', type=int, default=1)
    return parser.parse_args(argv)


def update_reward(env_cfg, preset):
    """Только одна компонента награды меняется в каждом опыте."""
    if preset == 'box_target_strong':
        env_cfg.reward_config.scales.box_target = 40.0
    elif preset == 'qpos_strong':
        env_cfg.reward_config.scales.robot_target_qpos = 30.0
    elif preset == 'box_target_half':
        env_cfg.reward_config.scales.box_target = 4.0
    return env_cfg


def run_training(args):
    import jax
    import torch
    from mujoco_playground import registry, wrapper_torch
    from rsl_rl.runners import OnPolicyRunner

    if args.max_iters < 1 or (args.num_envs is not None and args.num_envs < 1):
        raise ValueError('num_envs и max_iters должны быть положительными')
    jax.config.update('jax_default_matmul_precision', 'highest')
    torch.manual_seed(args.seed)
    device = select_device(args.device)
    num_envs = select_num_envs(args.num_envs)
    out_dir = Path('logs') / args.exp_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # Получаем исходную среду. baseline остаётся БЕЗ правок весов.
    env_cfg = registry.get_default_config(ENV_NAME)
    configure_cpu_mjx(env_cfg)
    update_reward(env_cfg, args.reward_preset)  # ДО registry.load(...)
    print('Веса награды:', env_cfg.reward_config.scales)
    raw_env = registry.load(ENV_NAME, config=env_cfg)

    wrapped_env = wrapper_torch.RSLRLBraxWrapper(
        raw_env, num_actors=num_envs, seed=args.seed,
        episode_length=env_cfg.episode_length,
        action_repeat=1, device_rank=jax_device_rank(device),
    )
    wrapped_env.device = torch.device(device)
    wrapped_env.cfg = {}  # совместимость с RSL-RL 3.x

    runner_cfg = build_runner_cfg(raw_env.observation_size)
    runner_cfg['seed'] = args.seed
    runner_cfg['max_iterations'] = args.max_iters
    runner_cfg['save_interval'] = args.save_interval
    config_info = {
        'environment': ENV_NAME, 'experiment': args.exp_name,
        'reward_preset': args.reward_preset,
        'num_envs': num_envs, 'max_iters': args.max_iters,
        'device': device, 'seed': args.seed,
        'reward_scales': dict(env_cfg.reward_config.scales),
        'runner_cfg': runner_cfg,
    }
    (out_dir / 'training_config.json').write_text(
        json.dumps(config_info, ensure_ascii=False, indent=2, default=str), encoding='utf-8'
    )
    print(f'Эксперимент: {args.exp_name}; device: {device}; '
          f'envs: {num_envs}; iters: {args.max_iters}')
    print('learning_rate:', runner_cfg['algorithm']['learning_rate'])

    started_at = datetime.now(timezone.utc).isoformat()
    runner = OnPolicyRunner(wrapped_env, runner_cfg, str(out_dir), device=device)
    t0 = time.perf_counter()
    # Если возникнет исключение, флага completed не будет, и сборщик не примет
    # незавершённое обучение за реальный эксперимент.
    runner.learn(num_learning_iterations=args.max_iters, init_at_random_ep_len=False)
    seconds = round(time.perf_counter() - t0, 2)
    checkpoint_files = sorted(out_dir.glob('model_*.pt'),
                              key=lambda x: int(x.stem.rsplit('_', 1)[-1]))
    summary = {
        'experiment': args.exp_name,
        'completed': True,
        'started_at_utc': started_at,
        'finished_at_utc': datetime.now(timezone.utc).isoformat(),
        'seconds': seconds,
        'checkpoint_files': [p.name for p in checkpoint_files],
        'device': device,
        'num_envs': num_envs,
        'max_iters': args.max_iters,
        'seed': args.seed,
        'reward_preset': args.reward_preset,
    }
    (out_dir / 'training_summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    print(f'Обучение завершено за {seconds:.1f} с')
    print('Найдено чекпоинтов:', len(checkpoint_files))
    print('Чекпоинты и TensorBoard:', out_dir)


if __name__ == '__main__':
    run_training(parse_args())
