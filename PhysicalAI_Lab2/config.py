"""Конфигурация политики и алгоритма для лабораторной PandaPickCube."""

ENV_NAME = 'PandaPickCube'
ACTOR_HIDDEN_DIMS = [512, 256, 128]
CRITIC_HIDDEN_DIMS = [512, 256, 128]
ACTIVATION = 'elu'
INIT_NOISE_STD = 1.0


def build_runner_cfg(observation_size):
    """Адаптирует конфиг MuJoCo Playground к интерфейсу RSL-RL 3.x."""
    from mujoco_playground.config import manipulation_params

    result = manipulation_params.rsl_rl_config(ENV_NAME).to_dict()
    result.pop('policy', None)
    result['actor'] = {
        'class_name': 'rsl_rl.models.mlp_model.MLPModel',
        'hidden_dims': ACTOR_HIDDEN_DIMS,
        'activation': ACTIVATION,
        'distribution_cfg': {
            'class_name': 'rsl_rl.modules.distribution.GaussianDistribution',
            'init_std': INIT_NOISE_STD,
        },
    }
    result['critic'] = {
        'class_name': 'rsl_rl.models.mlp_model.MLPModel',
        'hidden_dims': CRITIC_HIDDEN_DIMS,
        'activation': ACTIVATION,
    }
    result['obs_groups'] = (
        {'actor': ['state'], 'critic': ['privileged_state']}
        if isinstance(observation_size, dict)
        else {'actor': ['state'], 'critic': ['state']}
    )
    return result
