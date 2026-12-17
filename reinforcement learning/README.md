MentorPi PPO Navigation


This project trains a PPO agent with Stable-Baselines3 to reach a goal and avoid obstacles in a 2D Gymnasium simulation. Each episode samples a new starting pose, goal, and obstacle layout.
Reinforcement learning setup
- Observation: 24 normalized LiDAR ranges, goal distance, sine and cosine of the relative goal bearing, previous linear and angular velocity commands, and episode progress. The policy receives 30 values.
- Action: Two continuous values control forward speed and yaw rate. Each step represents 0.15 s, with limits of 0.30 m/s and ±1.30 rad/s.
- Reward: The agent earns reward for moving closer to the goal and reaching it. Collisions, elapsed steps, and turning carry penalties.
- Training and evaluation: train.py trains an MLP policy and saves a checkpoint. evaluate.py reports success rate, collisions, timeouts, and mean reward for a trained policy or a random baseline.
Run locally
python -m pip install -r requirements.txt
python train.py --steps 500000
python evaluate.py --model runs/ppo_nav.zip --episodes 50
python evaluate.py --random --episodes 50
The environment and policy interface are designed for simulation. Running on a physical MentorPi requires a separate hardware adapter.