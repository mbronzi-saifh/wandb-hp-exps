#!/usr/bin/env python3
"""
Simple wandb hyperparameter search simulation script.
Simulates training a model with different hyperparameters.
"""

import wandb
import random
import math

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

        # Add some randomness and epoch progression
        progress = (epoch + 1) / config['epochs']
        noise = random.uniform(-0.05, 0.05)

        accuracy = base_acc + (0.4 * lr_factor * hidden_factor * dropout_factor * progress) + noise
        accuracy = max(0.0, min(1.0, accuracy))  # Clamp between 0 and 1

        # Simulate loss (inversely related to accuracy)
        loss = -math.log(accuracy + 0.01) + random.uniform(-0.1, 0.1)

        # Log metrics to wandb
        wandb.log({
            'epoch': epoch,
            'accuracy': accuracy,
            'loss': loss,
            'learning_rate': config['learning_rate']
        })

    return accuracy

def main():
    """Run a single training run with wandb."""
    # Initialize wandb
    run = wandb.init(project="hp-search-demo")

    # Access hyperparameters from wandb config
    config = wandb.config

    print(f"Training with config: {dict(config)}")

    # Train the model
    final_accuracy = train_model(config)

    # Log final metrics
    wandb.log({'final_accuracy': final_accuracy})
    print(f"Final accuracy: {final_accuracy:.4f}")

    # Finish the run
    wandb.finish()

if __name__ == "__main__":
    main()
