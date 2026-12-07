#!/usr/bin/env bash
# Запускать в подготовленном GPU-контейнере или на Colab GPU.
set -euo pipefail
cd "$(dirname "$0")"

usage() {
  echo 'Использование: bash run_experiments.sh --plan | --smoke | --full'
  echo '--plan  показать пять конфигураций (ничего не обучает)'
  echo '--smoke проверить короткий цикл обучения 64 env x 2 итерации'
  echo '--full  провести пять настоящих экспериментов и оценить SR'
}

run() {
  local name="$1"; shift
  mkdir -p "logs/$name"
  echo "===== обучение: $name ====="
  python3 -u train.py --exp_name "$name" "$@" 2>&1 | tee "logs/$name/train_console.log"
  echo "===== оценка: $name ====="
  python3 -u inference.py --exp_name "$name" --episodes 10 2>&1 | tee "logs/$name/inference_console.log"
}

case "${1:---plan}" in
  --plan)
    echo 'baseline              python3 train.py --exp_name baseline'
    echo 'num_envs_2048         python3 train.py --num_envs 2048 --exp_name num_envs_2048'
    echo 'box_target_strong     python3 train.py --exp_name box_target_strong --reward_preset box_target_strong'
    echo 'qpos_strong           python3 train.py --exp_name qpos_strong --reward_preset qpos_strong'
    echo 'box_target_half       python3 train.py --exp_name box_target_half --reward_preset box_target_half'
    ;;
  --smoke)
    run smoke_64_2 --num_envs 64 --max_iters 2 --save_interval 1
    python3 collect_results.py
    ;;
  --full)
    run baseline
    run num_envs_2048 --num_envs 2048
    run box_target_strong --reward_preset box_target_strong
    run qpos_strong --reward_preset qpos_strong
    run box_target_half --reward_preset box_target_half
    python3 collect_results.py
    ;;
  *) usage; exit 2;;
esac
