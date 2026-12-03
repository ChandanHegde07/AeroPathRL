# AeroPath RL

![ ](screenshots/README%20-%201.png)

AeroPath RL is an autonomous drone navigation project that applies reinforcement learning. An agent is trained to fly a drone from a spawn point to a target location in 3D space while avoiding collisions, using Proximal Policy Optimization (PPO).

## Overview

AeroPath RL implements a complete reinforcement learning pipeline for autonomous drone navigation. The agent sees its state through position, velocity, and sensor observations, and learns to produce velocity control actions `(vx, vy, vz)` that guide it to the goal while steering clear of obstacles. The underlying environment models a drone with distance sensors and dynamic obstacles, and the reward function encourages goal reaching while penalizing collisions.

## Why Reinforcement Learning?

Traditional drone navigation relies on rule-based systems or path-planning algorithms (such as A\* or RRT) that require pre-defined maps and explicit obstacle modeling. Reinforcement learning offers a fundamentally different approach:

| Benefit | Description |
|---------|-------------|
| **Adaptive Behavior** | Learns to handle dynamic, unknown environments without explicit programming |
| **End-to-End Learning** | Maps raw sensor observations directly to control actions |
| **Collision Avoidance** | Learns safe navigation through trial and error with reward shaping |
| **Generalization** | Adapts to different drone configurations and environments |

## How It Works

### Training

The project uses the PPO algorithm from Stable-Baselines3 to train the agent. Training runs across vectorized environments, with each episode starting the drone at a spawn position and requiring it to reach the target. The environment supports configurable difficulty levels (easy, medium, hard) and dynamic obstacles, so the agent must learn robust navigation rather than memorizing a fixed route.

A curriculum-learning approach can be used to progressively increase task difficulty, helping the agent master simpler behaviors before tackling harder ones. Checkpoints are saved throughout training, and the best-performing model is retained automatically.

### Reward Shaping

Navigation quality is driven entirely by the reward function. The drone earns a large positive reward for reaching the goal and a penalty for collisions. Intermediate guidance is provided through reward shaping so the agent learns smooth, efficient paths rather than random exploration.

### Evaluation

After training, separate evaluation episodes measure how well the agent generalizes. The project records trajectory data and summary statistics including success rate, mean reward, collision rate, mean path length, and mean episode length. Evaluation can run a single episode with live trajectory visualization or batch runs across many episodes to gather statistically meaningful metrics.

## Features

- PPO training pipeline with vectorized environments
- Custom drone navigation environment with obstacle generation
- Configurable difficulty levels (easy, medium, hard)
- Comprehensive reward shaping for goal reaching and collision avoidance
- Evaluation pipeline for single and batch episodes
- Model checkpointing and best-model saving
- TensorBoard integration for training monitoring
- Detailed console logging with progress tracking
- Trajectory saving and an interactive results dashboard
- Live 2D trajectory visualization during evaluation
- Command-line interface with subcommands

## Project Structure

The codebase is organized into focused modules:

```
AeroPath RL/
├── agent/            # Training orchestration and evaluation pipeline
├── environment/      # Custom drone navigation, reward, and state processing
├── config/           # Environment and training hyperparameters
├── utils/            # Logging and visualization utilities
├── models/           # Trained model checkpoints and final artifacts
├── eval_results/     # Evaluation statistics and trajectory data
├── dashboard.html    # Interactive results visualization
└── main.py           # Command-line entry point
```

## Results & Evaluation

Evaluation produces both quantitative metrics and visual output. Summary statistics and full trajectory data are stored under `eval_results/`, along with generated visualizations such as reward curves, sensor heatmaps, and 3D trajectory plots. The interactive dashboard presents these results for quick inspection.

**Key Metrics:**
- **Success Rate**: Percentage of episodes reaching the target
- **Mean Reward**: Average episode reward
- **Collision Rate**: Percentage of episodes ending in collision
- **Mean Path Length**: Average distance traveled per episode
- **Mean Steps**: Average episode length in steps

## Quality Assurance

This project includes a repeatable QA baseline for the simulator: automated regression tests, a CI quality gate, and test documentation focused on safety, reproducibility, observations, actions, and reward behavior.

```bash
pip install -r requirements-dev.txt
pytest
```

See the [QA test plan](docs/QA_TEST_PLAN.md) for scope, risk-based scenarios, execution criteria, and exploratory testing. The [bug report template](docs/BUG_REPORT_TEMPLATE.md) records reproducible defects with seeds and trajectory evidence.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Built with [Stable-Baselines3](https://stable-baselines3.readthedocs.io/)
- Uses [Gymnasium](https://gymnasium.farama.org/) for the environment interface
- Visualization powered by [Matplotlib](https://matplotlib.org/) and [Plotly](https://plotly.com/)
