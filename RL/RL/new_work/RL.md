# Reinforcement Learning (RL)

**Chen-En Lin**  
ELEC 594 | Fall 2026

## 1. Workstation and software environment

- Operating system: Ubuntu 22.04
- Robot middleware: ROS 2 Humble
- Simulator: Gazebo Classic with the MentorPi robot description and simulation assets
- RL software stack recorded for training: Python 3.10, Stable-Baselines3 2.9.0, Gymnasium 1.3.0, NumPy 2.2.6, and PyTorch 2.14.0

## 2. Simulation and policy setup

- The ROS 2 and Gazebo environment simulates MentorPi navigating among obstacles.
- The policy receives a 30-dimensional observation containing 24 LiDAR values, relative goal information, and measured robot motion.
- It outputs continuous forward and angular velocity commands.
- Episodes end when the robot reaches the goal, collides, or reaches the step limit. Terminal assistance was disabled during the algorithm comparison.

## 3. PPO training and LiDAR study

- PPO training used a curriculum of basic goal-reaching, single-obstacle, cluttered static, and moving-obstacle scenes.
- The mixed curriculum allocated about 25% of episodes to basic tasks, 50% to complex static scenes, and 25% to dynamic-obstacle scenes.
- The LiDAR study compared 24, 12, 8, 6, and 4 sectors, using five episodes per setting in one- and two-obstacle simulations.
- With one obstacle, 24 and 12 sectors each succeeded in 5/5 episodes. With two obstacles, each succeeded in 4/5. Lower sector counts were less reliable.
- We selected 24 sectors as the current policy input because training converged with this resolution.

## 4. PPO, SAC, and TD3 comparison

- Each algorithm was trained for 30,720 steps using the same state and action spaces, reward, and simulation environment.
- Each was evaluated on the same 35 episodes, with five episodes in each of seven scenario categories. Terminal assistance was disabled.
- Evaluation scenarios: single-obstacle, two-obstacle, three-obstacle, clear path, wide gate, staggered obstacles, and moving obstacle.
- PPO: 30/35 successes (85.7%), five collisions, and no timeouts. It averaged 89.7 steps per episode and a 4.00 m successful path.
- SAC: 35/35 successes (100%), no collisions or timeouts. It averaged 114.9 steps per episode and a 4.42 m successful path.
- TD3: 31/35 successes (88.6%), one collision, and three timeouts. It averaged 134.4 steps per episode and a 4.23 m successful path.
- SAC had the highest success rate in this evaluation. PPO had the fewest mean episode steps and the shortest mean successful path. These results are from one comparison set, not repeated training seeds.
- The policies used similar actor sizes: PPO had 6,276 parameters, SAC had 6,404, and TD3 had 6,274. Training took about 14 hours per algorithm.

## 5. Physical robot status

- The policy was run on the physical MentorPi, which moved in response to velocity commands.
