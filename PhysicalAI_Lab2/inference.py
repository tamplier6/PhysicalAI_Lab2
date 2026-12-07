"""Проверка обученной политики на 10 эпизодах. SR: расстояние < 0.05 м.

Отдельный скрипт оценивания: не дообучает модель и не использует
изменённую функцию награды для определения успеха.
"""

import argparse
import csv
import json
from pathlib import Path

from config import ENV_NAME, build_runner_cfg
from device_utils import configure_cpu_mjx, jax_device_rank, select_device

SUCCESS_DISTANCE = 0.05
GRASP_HEIGHT = 0.20


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp_name', required=True)
    parser.add_argument('--checkpoint', default=None)
    parser.add_argument('--episodes', type=int, default=10)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default=None)
    parser.add_argument('--record', default=None, help='Необязательный путь mp4')
    return parser.parse_args(argv)


def select_checkpoint(run_dir, requested=None):
    if requested:
        path = Path(requested)
        if not path.exists():
            raise FileNotFoundError(path)
        return path
    files = list(run_dir.glob('model_*.pt'))
    if not files:
        raise FileNotFoundError(f'Нет model_*.pt в {run_dir}; сначала train.py')
    return max(files, key=lambda p: int(p.stem.split('_')[-1]))


def evaluate(args):
    import jax
    import numpy as np
    import torch
    from mujoco_playground import registry, wrapper_torch
    from rsl_rl.runners import OnPolicyRunner

    if args.episodes < 1:
        raise ValueError('--episodes должен быть положительным')
    jax.config.update('jax_default_matmul_precision', 'highest')
    run_dir = Path('logs') / args.exp_name
    ckpt = select_checkpoint(run_dir, args.checkpoint)
    device = select_device(args.device)

    cfg_env = registry.get_default_config(ENV_NAME)
    configure_cpu_mjx(cfg_env)
    env = registry.load(ENV_NAME, config=cfg_env)
    wrapper = wrapper_torch.RSLRLBraxWrapper(
        env, num_actors=1, seed=args.seed,
        episode_length=cfg_env.episode_length,
        action_repeat=1, device_rank=jax_device_rank(device),
    )
    wrapper.device = torch.device(device)
    wrapper.cfg = {}
    runner = OnPolicyRunner(wrapper, build_runner_cfg(env.observation_size),
                            str(run_dir), device=device)
    runner.load(str(ckpt), map_location=device)
    policy = runner.get_inference_policy(device=device)
    reset = jax.jit(env.reset)
    step = jax.jit(env.step)

    successes, grasps, rewards = 0, 0, []
    frames = []
    episode_rows = []
    is_dict_obs = isinstance(env.observation_size, dict)
    for episode in range(1, args.episodes + 1):
        state = reset(jax.random.PRNGKey(args.seed + episode - 1))
        total_reward = 0.0
        max_z = float(state.data.qpos[11])
        trajectory = [state] if args.record else None
        for _ in range(cfg_env.episode_length):
            observation = state.obs['state'] if is_dict_obs else state.obs
            observation_t = wrapper_torch._jax_to_torch(observation)
            with torch.no_grad():
                action = policy({'state': observation_t}).clamp(-1.0, 1.0)
            state = step(state, wrapper_torch._torch_to_jax(action.flatten()))
            total_reward += float(state.reward)
            max_z = max(max_z, float(state.data.qpos[11]))
            if trajectory is not None:
                trajectory.append(state)
            if bool(state.done):
                break
        distance = float(np.linalg.norm(
            np.asarray(state.info['target_pos']).reshape(-1) -
            np.asarray(state.data.qpos[9:12]).reshape(-1)))
        is_success = distance < SUCCESS_DISTANCE
        is_grasp = max_z > GRASP_HEIGHT
        successes += int(is_success)
        grasps += int(is_grasp)
        rewards.append(total_reward)
        episode_rows.append({
            'episode': episode, 'success': int(is_success),
            'grasp': int(is_grasp), 'final_distance_m': round(distance, 6),
            'episode_reward': round(total_reward, 3),
        })
        print(f'Эпизод {episode}/{args.episodes}: '
              f'успех={is_success}, захват={is_grasp}, '
              f'расстояние={distance:.3f} м, reward={total_reward:.2f}')
        if args.record:
            frames.extend(env.render(trajectory[::4], height=360, width=480))

    summary = {
        'experiment': args.exp_name, 'checkpoint': str(ckpt),
        'episodes': args.episodes, 'successes': successes, 'grasps': grasps,
        'success_rate': successes / args.episodes,
        'mean_episode_reward': sum(rewards) / len(rewards),
        'success_threshold_m': SUCCESS_DISTANCE,
    }
    with (run_dir / 'inference_episodes.csv').open('w', newline='', encoding='utf-8-sig') as file:
        writer = csv.DictWriter(file, fieldnames=episode_rows[0].keys(), delimiter=';')
        writer.writeheader()
        writer.writerows(episode_rows)
    (run_dir / 'inference_summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Итого: SR = {successes}/{args.episodes}; захваты = {grasps}/{args.episodes}')
    if args.record and frames:
        import imageio.v3 as iio
        out_path = Path(args.record)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        iio.imwrite(out_path, np.stack(frames), fps=12)
        print('Видео сохранено:', out_path)


if __name__ == '__main__':
    evaluate(parse_args())
