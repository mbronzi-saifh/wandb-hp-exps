# Wandb Hyperparameter Search Demo

Quick demo of wandb hyperparameter sweeps.

## Setup

```bash
pip install wandb
wandb login
```

## Run a single experiment

```bash
python hp_search.py
```

## Run a hyperparameter sweep

```bash
# Create the sweep
wandb sweep sweep_config.yaml

# Run agents (use the sweep ID from the previous command)
wandb agent <your-entity>/<project-name>/<sweep-id>

# Or run multiple agents in parallel
wandb agent <sweep-id> --count 10
```

## Configuration

Edit `sweep_config.yaml` to customize:
- Search method (bayes, grid, random)
- Hyperparameter ranges
- Optimization metric
