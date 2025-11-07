#!/usr/bin/env python3
"""
Simple wandb hyperparameter search simulation script.
Simulates training a model with different hyperparameters.
"""

import os
import wandb
import random
import math
import hydra
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf
from pathlib import Path

def train_model(config):
    """Simulate training with given hyperparameters."""
    # Simulate training for N epochs
    for epoch in range(config['epochs']):
        # Simulate metrics based on hyperparameters
        # Better learning rates and more hidden units generally lead to better results
        base_acc = 0.5
        lr_factor = 1.0 - abs(config['learning_rate'] - 0.001) * 100
        hidden_factor = min(config['hidden_size'] / 256, 1.0)
        dropout_factor = 1.0 - abs(config['dropout'] - 0.3) * 2

        # Model-specific performance (llama slightly better than qwen in this simulation)
        model_factor = 1.1 if config.get('model') == 'llama' else 1.0

        # Add some randomness and epoch progression
        progress = (epoch + 1) / config['epochs']
        noise = random.uniform(-0.05, 0.05)

        accuracy = base_acc + (0.4 * lr_factor * hidden_factor * dropout_factor * model_factor * progress) + noise
        accuracy = max(0.0, min(1.0, accuracy))  # Clamp between 0 and 1

        # Simulate loss (inversely related to accuracy)
        loss = -math.log(accuracy + 0.01) + random.uniform(-0.1, 0.1)

        # Log metrics to wandb
        wandb.log({
            'epoch': epoch,
            'accuracy': accuracy,
            'loss': loss,
            'learning_rate': config['learning_rate'],
            'model': config.get('model', 'unknown')
        })

    return accuracy

def load_hydra_config():
    """Load Hydra config manually (compatible with wandb sweeps)."""
    # Get absolute path to config directory
    config_dir = str(Path(__file__).parent / "conf")

    # Initialize Hydra without the decorator (works with wandb sweeps)
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        cfg = compose(config_name="simple_exp")

    return cfg

def run_training(cfg: DictConfig):
    """Shared training logic (DRY - used by both normal and sweep modes)."""
    # Flatten the Hydra config for wandb
    # Convert nested structure (training.epochs, model.hidden_size) to flat dict
    flat_config = {
        'epochs': cfg.training.epochs,
        'batch_size': cfg.training.batch_size,
        'seed': cfg.training.seed,
        'learning_rate': cfg.training.learning_rate,
        'dropout': cfg.training.dropout,
        'model': cfg.model.name,
        'hidden_size': cfg.model.hidden_size,
        'data_path': cfg.paths.data_path,
        'output_dir': cfg.paths.output_dir,
        'verbose': cfg.verbose,
    }

    # Initialize wandb with flattened config
    # Sweep parameters will override these defaults
    run = wandb.init(project=cfg.wandb_project, config=flat_config)

    # Access merged hyperparameters from wandb config
    # This contains defaults + sweep overrides
    config = wandb.config

    print(f"Training with config: {dict(config)}")

    # Train the model
    final_accuracy = train_model(config)

    # Log final metrics
    wandb.log({'final_accuracy': final_accuracy})
    print(f"Final accuracy: {final_accuracy:.4f}")

    # Finish the run
    wandb.finish()

@hydra.main(version_base=None, config_path="conf", config_name="simple_exp")
def main_with_hydra(cfg: DictConfig):
    """Entry point for normal runs (with Hydra decorator for command-line overrides)."""
    run_training(cfg)

def main_with_sweep():
    """Entry point for wandb sweeps (no decorator to avoid argument conflicts)."""
    cfg = load_hydra_config()
    run_training(cfg)

if __name__ == "__main__":
    # Detect if running in a wandb sweep
    # wandb agent sets WANDB_SWEEP_ID environment variable
    if os.environ.get("WANDB_SWEEP_ID"):
        main_with_sweep()
    else:
        main_with_hydra()
