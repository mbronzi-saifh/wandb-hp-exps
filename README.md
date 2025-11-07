# Wandb Hyperparameter Search Demo

Quick demo of wandb hyperparameter sweeps with Hydra configuration management.

## Setup

Using uv (recommended):
```bash
# Install uv if you haven't already
curl -LsSf https://astral.sh/uv/install.sh | sh

# Login to wandb
uv run wandb login
```

Or using pip:
```bash
pip install wandb hydra-core
wandb login
```

## Configuration Structure

This project uses **Hydra** for structured configuration management:

```
conf/
├── simple_exp.yaml          # Main config (entry point)
├── paths/
│   └── default.yaml         # Path configurations
├── training/
│   └── default.yaml         # Training hyperparameters
└── model/
    └── default.yaml         # Model configurations
```

**Configuration breakdown:**

1. **`conf/simple_exp.yaml`** - Top-level config that composes all others
2. **`conf/paths/default.yaml`** - Path settings (data_path, output_dir)
3. **`conf/training/default.yaml`** - Training params (epochs, learning_rate, dropout, etc.)
4. **`conf/model/default.yaml`** - Model params (name, hidden_size)
5. **`sweep_config.yaml`** - Wandb sweep search configuration (defines what to optimize)

## Run a single experiment

Using Hydra's default config:
```bash
uv run python hp_search.py
```

Override specific parameters:
```bash
uv run python hp_search.py training.learning_rate=0.01 model.hidden_size=256
```

Use a different training config:
```bash
# First, create conf/training/aggressive.yaml with different params
uv run python hp_search.py training=aggressive
```

## Run a hyperparameter sweep

```bash
# Create the sweep
uv run wandb sweep sweep_config.yaml

# Run agents (use the sweep ID from the previous command)
uv run wandb agent <your-entity>/<project-name>/<sweep-id>

# Or run multiple agents in parallel
uv run wandb agent <sweep-id> --count 10
```

## How it works

### Normal runs (with Hydra):
1. Hydra composes configs from `conf/` folder based on `simple_exp.yaml`
2. Creates nested config structure (training.epochs, model.hidden_size, etc.)
3. Script flattens it and passes to wandb
4. You can override any parameter via command line

### Sweep runs (wandb agent):
1. Hydra loads default configs from `conf/` folder
2. Wandb injects sweep parameters (model, hidden_size) as overrides
3. Sweep parameters override the Hydra defaults
4. Non-searched parameters keep their default values from Hydra configs

## Benefits of Hydra

- **Organized**: Configs split into logical groups (paths, training, model)
- **Composable**: Mix and match different config files
- **Overridable**: Easy command-line overrides
- **Type-safe**: Optional structured configs with dataclasses
- **Reusable**: Share configs across experiments
