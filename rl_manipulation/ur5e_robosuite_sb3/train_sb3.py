"""Train, evaluate (including decoder swaps), and check the simulator adapter."""
import argparse
import csv
import importlib.metadata
import json
from dataclasses import asdict, replace
from pathlib import Path
import time

import numpy as np
import torch
import wandb
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, EvalCallback
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.logger import configure
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from robosuite_env import EnvConfig, TASKS, UR5eTask


def versions():
    return {p: importlib.metadata.version(p) for p in
            ('robosuite', 'mujoco', 'gymnasium', 'stable-baselines3', 'numpy', 'torch')}


def make_env(config, seed, render=False):
    def build():
        return Monitor(UR5eTask(config, render_mode='human' if render else None, seed=seed),
                       info_keywords=('is_success',))
    return build


def make_vec(config, n_envs, seed):
    factories = [make_env(config, seed + i) for i in range(n_envs)]
    base = DummyVecEnv(factories) if n_envs == 1 else SubprocVecEnv(factories, start_method='spawn')
    base.seed(seed)
    return base


class SaveBestNormalization(BaseCallback):
    def __init__(self, path):
        super().__init__()
        self.path = path

    def _on_step(self):
        self.model.get_vec_normalize_env().save(str(self.path))
        return True


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def train(args):
    if args.n_envs < 1 or args.n_steps < 2 or args.total_timesteps < 1:
        raise ValueError('Invalid environment count, rollout length, or training budget')
    rollout = args.n_envs * args.n_steps
    if args.batch_size < 2 or args.batch_size > rollout or rollout % args.batch_size:
        raise ValueError('batch-size must divide n-envs*n-steps and be between 2 and that product')
    config = EnvConfig(args.task, args.decoder, args.control_freq, args.horizon,
                       args.translation_step, args.rotation_step_deg,
                       args.representation_module, args.observation_name, args.action_name,
                       args.pose_mode, args.action_translation_scale, args.action_rotation_scale)
    out = Path(args.out or f'runs/{args.task}_{args.observation_name}_{args.action_name}_seed{args.seed}').resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(f'Output directory is not empty: {out}; choose a new --out')
    torch.set_num_threads(1)
    set_random_seed(args.seed)
    # Inspect the exact observation schema before multiprocessing.
    probe = UR5eTask(config, seed=args.seed)
    metadata = probe.describe()
    probe.close()
    write_json(out / 'config.json', dict(metadata, seed=args.seed, versions=versions(),
                                       ppo=dict(n_envs=args.n_envs, n_steps=args.n_steps,
                                                batch_size=args.batch_size, n_epochs=10,
                                                learning_rate=1e-4), requested_steps=args.total_timesteps))
    train_env = eval_env = None
    run = None  

    try:
        train_env = VecNormalize(make_vec(config, args.n_envs, args.seed), norm_obs=True,
                                 norm_reward=False, clip_obs=10.)
        eval_env = VecNormalize(make_vec(config, 1, args.seed + 100000), training=False,
                                norm_obs=True, norm_reward=False, clip_obs=10.)
        run = wandb.init(
            project="UR5e-representations",
            name=(
                f"{args.task}"
                f"_obs-{args.observation_name}"
                f"_act-{args.action_name}"
                f"_seed{args.seed}"
            ),
            group=args.task,
            config=json.loads(
                (out / "config.json").read_text(encoding="utf-8")
            ),
            sync_tensorboard=True,
            dir=str(out),
        )


        evaluate = EvalCallback(
            eval_env, best_model_save_path=str(out / 'best'), log_path=str(out / 'evaluations'),
            eval_freq=max(args.eval_freq // args.n_envs, 1), n_eval_episodes=args.eval_episodes,
            deterministic=True,
            callback_on_new_best=SaveBestNormalization(out / 'best' / 'vecnormalize.pkl'))
        checkpoints = CheckpointCallback(
            save_freq=max(args.checkpoint_freq // args.n_envs, 1), save_path=str(out / 'checkpoints'),
            name_prefix='ppo', save_vecnormalize=True)
        model = PPO('MlpPolicy', train_env, seed=args.seed, n_steps=args.n_steps,
                    batch_size=args.batch_size, n_epochs=10, learning_rate=1e-4,
                    gamma=.99, gae_lambda=.95, clip_range=.2, ent_coef=.01,
                    vf_coef=1., max_grad_norm=1., policy_kwargs=dict(net_arch=[64, 128, 256]),
                    device=args.device, verbose=1)
        model.set_logger(
            configure(
                str(out / "logs"),
                ["stdout", "csv", "tensorboard"],
            )
        )
        model.learn(total_timesteps=args.total_timesteps, callback=[evaluate, checkpoints])
        model.save(str(out / 'final_model'))
        train_env.save(str(out / 'final_vecnormalize.pkl'))
        print(f'Saved model and normalization: {out}')
    finally:
        if eval_env is not None:
            eval_env.close()
        if train_env is not None:
            train_env.close()
        if run is not None:
            run.finish()


def evaluate(args):
    out = Path(args.run).resolve()
    saved = json.loads((out / 'config.json').read_text(encoding='utf-8'))
    config = EnvConfig(**saved['environment'])
    trained_decoder = config.decoder or config.action_name
    config = replace(config, decoder=args.decoder or config.decoder)
    evaluated_decoder = config.decoder or config.action_name
    if args.episodes < 1:
        raise ValueError('episodes must be positive')
    model_path = out / ('best/best_model.zip' if args.checkpoint == 'best' else 'final_model.zip')
    norm_path = out / ('best/vecnormalize.pkl' if args.checkpoint == 'best' else 'final_vecnormalize.pkl')
    if not model_path.is_file() or not norm_path.is_file():
        raise FileNotFoundError(f'Missing paired model and normalization: {model_path}, {norm_path}')
    torch.set_num_threads(1)
    base = DummyVecEnv([make_env(config, args.seed, args.render)])
    env = VecNormalize.load(str(norm_path), base)
    env.training, env.norm_reward = False, False
    rows = []
    try:
        actual_schema = env.envs[0].unwrapped.schema
        if actual_schema != saved['observation_schema']:
            raise ValueError('Observation schema differs from the training schema')
        model = PPO.load(str(model_path), env=env, device=args.device)
        for episode in range(args.episodes):
            trial_seed = args.seed + episode
            # The same sequence can be reused across decoder choices and training seeds.
            env.seed(trial_seed)
            obs = env.reset()
            total, coupling_sum, coupling_max = 0., 0., float('nan')
            for step in range(1, config.horizon + 1):
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, done, info = env.step(action)
                total += float(reward[0])
                coupling_sum += info[0]['coupling_m']
                value = info[0]['coupling_m']
                if np.isfinite(value):
                    coupling_max = max(coupling_max, value) if np.isfinite(coupling_max) else value
                if args.render:
                    time.sleep(1. / config.control_freq)
                if done[0]:
                    success = bool(info[0]['is_success'])
                    rows.append(dict(episode=episode, scenario_seed=trial_seed, success=int(success),
                                     steps=step, duration_s=step/config.control_freq, episode_return=total,
                                     truncated=int(info[0].get('TimeLimit.truncated', False)),
                                     coupling_mean_m=coupling_sum/step, coupling_max_m=coupling_max,
                                     trained_decoder=trained_decoder, evaluated_decoder=evaluated_decoder))
                    break
        # Separate filenames prevent overwriting native runs with decoder-swap results.
        csv_path = Path(args.csv or out / f'eval_{args.checkpoint}_{evaluated_decoder}_seed{args.seed}.csv')
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(json.dumps(dict(episodes=len(rows), success_rate=float(np.mean([r['success'] for r in rows])),
                              trained_decoder=trained_decoder, evaluated_decoder=evaluated_decoder,
                              results=str(csv_path.resolve())), indent=2))
    finally:
        env.close()


def check(args):
    config = EnvConfig(task=args.task, decoder=args.decoder, horizon=20,
                       representation_module=args.representation_module,
                       observation_name=args.observation_name, action_name=args.action_name,
                       pose_mode=args.pose_mode)
    env = UR5eTask(config, seed=14)
    try:
        check_env(env, warn=True)
        first, _ = env.reset(seed=1234)
        second, _ = env.reset(seed=1234)
        np.testing.assert_allclose(first, second, atol=1e-7, rtol=0)
        print(json.dumps(dict(env.describe(), check='SB3 checker and repeated seeded reset passed'), indent=2))
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    train_parser = sub.add_parser('train')
    train_parser.add_argument('--task', choices=TASKS, default='Lift')
    train_parser.add_argument('--decoder', choices=['se3', 'tso3'])
    train_parser.add_argument('--representation-module', default='project_representations')
    train_parser.add_argument('--observation-name', choices=['se3', 'tso3', 'tq', 'dq'], default='se3')
    train_parser.add_argument('--action-name', choices=['se3', 'tso3', 'tq', 'dq'], default='se3')
    train_parser.add_argument('--pose-mode', choices=['relative', 'absolute'], default='relative')
    train_parser.add_argument('--action-translation-scale', type=float)
    train_parser.add_argument('--action-rotation-scale', type=float)
    train_parser.add_argument('--seed', type=int, default=14)
    train_parser.add_argument('--n-envs', type=int, default=8)
    train_parser.add_argument('--n-steps', type=int, default=512)
    train_parser.add_argument('--batch-size', type=int, default=1024)
    train_parser.add_argument('--total-timesteps', type=int, default=3_000_000)
    train_parser.add_argument('--horizon', type=int, default=500)
    train_parser.add_argument('--control-freq', type=int, default=20)
    train_parser.add_argument('--translation-step', type=float, default=.01)
    train_parser.add_argument('--rotation-step-deg', type=float, default=3.)
    train_parser.add_argument('--eval-freq', type=int, default=50_000)
    train_parser.add_argument('--eval-episodes', type=int, default=10)
    train_parser.add_argument('--checkpoint-freq', type=int, default=100_000)
    train_parser.add_argument('--device', default='cpu')
    train_parser.add_argument('--out')
    train_parser.set_defaults(function=train)
    eval_parser = sub.add_parser('evaluate')
    eval_parser.add_argument('--run', required=True)
    eval_parser.add_argument('--checkpoint', choices=['best', 'final'], default='best')
    eval_parser.add_argument('--decoder', choices=['se3', 'tso3'])
    eval_parser.add_argument('--episodes', type=int, default=100)
    eval_parser.add_argument('--seed', type=int, default=10000)
    eval_parser.add_argument('--device', default='cpu')
    eval_parser.add_argument('--render', action='store_true')
    eval_parser.add_argument('--csv')
    eval_parser.set_defaults(function=evaluate)
    check_parser = sub.add_parser('check')
    check_parser.add_argument('--task', choices=TASKS, default='Lift')
    check_parser.add_argument('--decoder', choices=['se3', 'tso3'])
    check_parser.add_argument('--representation-module', default='project_representations')
    check_parser.add_argument('--observation-name', choices=['se3', 'tso3', 'tq', 'dq'], default='se3')
    check_parser.add_argument('--action-name', choices=['se3', 'tso3', 'tq', 'dq'], default='se3')
    check_parser.add_argument('--pose-mode', choices=['relative', 'absolute'], default='relative')
    check_parser.set_defaults(function=check)
    args = parser.parse_args()
    args.function(args)


if __name__ == '__main__':
    main()


'''

MUJOCO_GL=glfw python - <<'PY'
import time
import numpy as np
from robosuite_env import EnvConfig, UR5eTask

config = EnvConfig(
    task="PickPlaceCan",
    observation_name="se3",
    action_name="se3",
)

env = UR5eTask(config, render_mode="human")

try:
    env.reset(seed=14)
    env.render()

    for step in range(2000):
        start = time.monotonic()

        # Acción: [phi_x, phi_y, phi_z, rho_x, rho_y, rho_z, pinza]
        action = np.zeros(env.action_space.shape, dtype=np.float32)

        # Movimiento periódico en el eje X local del TCP.
        action[3] = 0.4 * np.cos(2 * np.pi * step / 100)

        # Alternar apertura y cierre de la pinza.
        action[-1] = 1.0 if (step // 60) % 2 == 0 else -1.0

        obs, reward, terminated, truncated, info = env.step(action)

        if terminated or truncated:
            env.reset()

        time.sleep(max(0, 1 / config.control_freq
                       - (time.monotonic() - start)))

except KeyboardInterrupt:
    pass
finally:
    env.close()
PY

'''