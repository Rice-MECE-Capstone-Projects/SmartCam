import argparse
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.env_util import make_vec_env

from navigation_env import NavigationEnv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=500_000)
    parser.add_argument("--envs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("runs/ppo_nav.zip"))
    args = parser.parse_args()
    if args.steps < 1 or args.envs < 1 or args.seed < 0:
        parser.error("steps and envs must be positive, seed must be nonnegative")
    check_env(NavigationEnv())
    env = make_vec_env(NavigationEnv, n_envs=args.envs, seed=args.seed)
    try:
        model = PPO("MlpPolicy", env, n_steps=256, batch_size=64,
                    learning_rate=3e-4, gamma=0.99, seed=args.seed,
                    device="cpu", verbose=1)
        model.learn(total_timesteps=args.steps)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        model.save(args.out)
    finally:
        env.close()


if __name__ == "__main__":
    main()
