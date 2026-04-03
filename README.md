# UAV Fertilizer Optimization with Reinforcement Learning

A reinforcement learning project that trains autonomous agents to optimally control an unmanned aerial vehicle (UAV) for precision fertilizer application. The project compares three different RL algorithms: **PPO**, **DQN**, and **REINFORCE**.

## Project Overview

This project simulates a precision agriculture scenario where a drone must navigate a 10×10 grid field and apply fertilizer optimally to maximize crop growth while managing limited battery and fertilizer resources.

### Key Features

- **Custom Gymnasium Environment**: `FertilizerDroneEnv` with realistic constraints
- **Three RL Algorithms**: PPO, DQN, and REINFORCE for comparison
- **Interactive Pygame Visualization**: Real-time rendering of agent behavior
- **Multiple Training Runs**: 10 runs per algorithm with logged results
- **Best Model Selection**: PPO Run 8 identified as the overall best performer

## Environment Details

### Observation Space

The agent observes a dictionary with the following components:

- **position** (2D): Current drone position on the grid [0-9, 0-9]
- **battery** (1D): Battery level 0-100%
- **tank** (1D): Fertilizer tank level 0-100%
- **soil_nutrient** (10×10 grid): Nutrient levels at each grid cell (0-100)
- **growth_stage** (1D): Crop growth stage (0-4)
- **weather** (1D): Weather/rain probability (0-1)

### Action Space

5 discrete actions:

- **0**: Move UP
- **1**: Move DOWN
- **2**: Move LEFT
- **3**: Move RIGHT
- **4**: Apply fertilizer

### Rewards

- **Movement**: Small penalty (-0.01) to encourage efficiency
- **Fertilizer Application**: Reward (+0.1) based on application efficiency and soil deficiency
- **Overapplication**: Penalty (-0.05) to prevent waste
- **Terminal Reward**: Based on final average soil nutrient level and growth stage achieved
- **Timeout Penalty**: Penalty (-20) if max steps reached

## Directory Structure

```
.
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
├── main.py                            # Run best trained agent (PPO Run 8)
├── environment/
│   └── custom_environment.py          # Random agent demo with auto venv setup
├── models/
│   ├── ppo/
│   │   ├── ppo/                       # Trained PPO models (ppo_run_1.zip - ppo_run_10.zip)
│   │   ├── ppo_logs/                  # Training logs for each PPO run
│   │   └── ppo_results.csv            # PPO performance metrics
│   ├── dqn/
│   │   ├── dqn/                       # Trained DQN models (dqn_run_1.zip - dqn_run_10.zip)
│   │   ├── dqn_logs/                  # Training logs for each DQN run
│   │   └── dqn_results.csv            # DQN performance metrics
│   └── reinforce/
│       ├── reinforce/                 # Trained REINFORCE models (.pth files)
│       └── reinforce_results.csv      # REINFORCE performance metrics
├── training/
│   └── training scripts.ipynb         # Jupyter notebook with training code
├── plots/                             # Generated visualization plots
└── rl_env/                            # Python virtual environment
```

## Installed Dependencies

The project uses the following key libraries:

- **stable-baselines3**: PPO and DQN implementations
- **gymnasium**: RL environment framework
- **pygame**: GUI visualization
- **numpy**: Numerical computations
- **cloudpickle**: Model serialization

See `requirements.txt` for complete list with versions.

## Usage

### Prerequisites

1. **Python 3.8+** installed
2. **Virtual environment** (automatic setup on first run)

### Running the Best Agent

Execute the main script to visualize the best-performing agent (PPO Run 8):

```bash
cd Hirwa_Armstrong_Brian_rl_summative
python main.py
```

**What you'll see:**

- 10×10 grid with color-coded nutrient levels (red = low, green = high)
- Blue circle representing the drone
- Real-time battery, tank, and reward tracking
- Terminal output with detailed step-by-step actions

Close the Pygame window at any time to exit.

### Running the Random Agent Demo

Try the random agent demonstration with automatic virtual environment setup:

```bash
python environment/custom_environment.py
```

This script handles venv creation and dependency installation automatically on any OS (Windows, macOS, Linux).

### Training New Agents

Open and run the training notebook to train new models:

```bash
jupyter notebook training/training\ scripts.ipynb
```

## Algorithm Comparison

All three algorithms were trained for 10 independent runs on the same environment:

| Algorithm     | Best Run | Notes                                                  |
| ------------- | -------- | ------------------------------------------------------ |
| **PPO**       | Run 8    | Best overall performance; stable and efficient         |
| **DQN**       | Run 5    | Discrete action space; more sample-efficient initially |
| **REINFORCE** | N/A      | Policy gradient; slower convergence                    |

Results and detailed metrics are available in each algorithm's CSV file under `models/`.

## Model Files

- **PPO Models**: `models/ppo/ppo/ppo_run_*.zip` (stable-baselines3 format)
- **DQN Models**: `models/dqn/dqn/dqn_run_*.zip` (stable-baselines3 format)
- **REINFORCE Models**: `models/reinforce/reinforce/reinforce_run_*.pth` (PyTorch format)

All saved models can be loaded and used for inference or evaluation.

## Performance Metrics

Training logs and results are stored in:

- `models/{algorithm}/ppo_logs/run_X/` - Tensorboard logs
- `models/{algorithm}/{algorithm}_results.csv` - Summary metrics per run

Visualizations and plots are generated in the `plots/` directory.

## Cross-Platform Compatibility

The project is designed to work seamlessly on:

- ✅ Windows
- ✅ macOS
- ✅ Linux

The `custom_environment.py` script automatically handles virtual environment creation and setup across all platforms.

## Project Context

This is a summative assessment project from ALU (African Leadership University) demonstrating:

- Reinforcement learning fundamentals
- Custom environment design
- Multi-algorithm comparison
- Practical RL deployment with visualization

**Theme**: Precision agriculture automation in Rwanda using UAV technology for optimized crop nutrient management.

## License

Academic project for ALU summative assessment.
