import argparse
import json
from collections import Counter

import numpy as np

from navigation_env import NavigationEnv


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--model")
    mode.add_argument("--random", action="store_true")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1000)
    args = parser.parse_args()
    if args.episodes < 1 or args.seed < 0:
        parser.error("episodes must be positive and seed must be nonnegative")

    model = None
    if args.model:
        from stable_baselines3 import PPO
        model = PPO.load(args.model, device="cpu")

    env = NavigationEnv()
    counts = Counter(success=0, collision=0, timeout=0)
    rewards = []
    for episode in range(args.episodes):
        seed = args.seed + episode
        obs, _ = env.reset(seed=seed)
        env.action_space.seed(seed)
        total = 0.0
        while True:
            action = (model.predict(obs, deterministic=True)[0] if model
                      else env.action_space.sample())
            obs, reward, terminated, truncated, info = env.step(action)
            total += reward
            if terminated or truncated:
                outcome = ("success" if info["success"] else
                           "collision" if info["collision"] else "timeout")
                counts[outcome] += 1
                rewards.append(total)
                break
    env.close()
    print(json.dumps({"episodes": args.episodes, **counts,
                      "success_rate": counts["success"] / args.episodes,
                      "mean_reward": float(np.mean(rewards))}, indent=2))


if __name__ == "__main__":
    main()
