"""Простые вспомогательные функции для GPU/CPU."""


def select_device(requested=None):
    if requested:
        return requested
    import torch
    return 'cuda:0' if torch.cuda.is_available() else 'cpu'


def select_num_envs(requested=None):
    if requested is not None:
        return requested
    import torch
    return 4096 if torch.cuda.is_available() else 64


def jax_device_rank(device):
    return int(device.split(':')[-1]) if device.startswith('cuda') and ':' in device else (0 if device == 'cuda' else None)


def configure_cpu_mjx(env_cfg):
    """Для CPU отключаем warp-бэкенд, требующий CUDA."""
    import jax
    try:
        cuda_devices = jax.devices('cuda')
    except (RuntimeError, ValueError):
        cuda_devices = []
    if not cuda_devices:
        with env_cfg.unlocked():
            env_cfg.impl = 'jax'
    return env_cfg
