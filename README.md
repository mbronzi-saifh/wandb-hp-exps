# Wandb Hyperparameter Search Demo

Quick demo of wandb hyperparameter sweeps.

## Setup

```bash
pip install wandb pyyaml
wandb login
```

## Configuration Files

This project uses two separate configuration files:

1. **`model_config.yaml`** - Default parameters for your training script
   - Contains all base configuration values
   - Used when running single experiments
   - Provides defaults that sweeps can override

2. **`sweep_config.yaml`** - Hyperparameter search configuration
   - Defines which parameters to search over
   - Specifies search method (bayes, grid, random)
   - Parameters here override `model_config.yaml` defaults

## Run a single experiment

```bash
python hp_search.py
```

This uses the default values from `model_config.yaml`.

## Run a hyperparameter sweep

```bash
# Create the sweep
wandb sweep sweep_config.yaml

# Run agents (use the sweep ID from the previous command)
wandb agent <your-entity>/<project-name>/<sweep-id>

# Or run multiple agents in parallel
wandb agent <sweep-id> --count 10
```

The sweep will use defaults from `model_config.yaml` but override the parameters specified in `sweep_config.yaml`.

## How it works

1. Script loads `model_config.yaml` as base configuration
2. `wandb.init()` merges sweep parameters (if running in a sweep)
3. Sweep parameters override defaults
4. Non-searched parameters (like `batch_size`, `seed`) keep their default values
