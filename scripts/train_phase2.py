"""
Script to run:
    python scripts/train_phase2.py --config <e.g. configs/phase2_baseline.yaml>
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch
import yaml
import csv

from tinystories_project.training.dataset import prepare_datasets

from tinystories_project.training.models import (
    build_gpt_neo,
    count_parameters
)

from tinystories_project.training.trainer import (
    create_dataloader,
    train_one_epoch,
    evaluate
)

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--config", required=True)

    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    # Set seed, select hw, create results dir, separate config
    torch.manual_seed(config["seed"])

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    print(f"Device: {device}")

    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    model_config = config["model"]
    data_config = config["data"]
    train_config = config["training"]

    # Prepare the datasets
    tokenizer, train_dataset, val_dataset = prepare_datasets(
        block_size=data_config["block_size"],
        max_train_stories=data_config["max_train_stories"],
        max_val_stories=data_config["max_val_stories"]
    )

    train_loader = create_dataloader(
        train_dataset,
        batch_size=train_config["batch_size"],
        shuffle=True
    )

    val_loader = create_dataloader(
        val_dataset,
        batch_size=train_config["batch_size"],
        shuffle=False
    )

    print(f"Training blocks: {len(train_dataset)}")
    print(f"Validation blocks: {len(val_dataset)}")

    # Build the model and optimizer
    model = build_gpt_neo(
        vocab_size=len(tokenizer),
        hidden_size=model_config["hidden_size"],
        num_layers=model_config["num_layers"],
        num_heads=model_config["num_heads"],
        block_size=data_config["block_size"],
        eos_token_id=tokenizer.eos_token_id
    )

    model = model.to(device)

    parameter_counts = count_parameters(model)
    print(parameter_counts)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_config["learning_rate"],
        weight_decay=train_config["weight_decay"]
    )

    # Train the model and record metrics
    metrics_path = output_dir / "training_metrics.csv"
    best_val_loss = float("inf")

    with open(metrics_path, "w", newline="") as f:
        writer = csv.writer(f)

        writer.writerow([
            "epoch",
            "train_loss",
            "val_loss",
            "perplexity",
            "train_time_seconds"
        ])

        for epoch in range(train_config["epochs"]):
            start_time = time.time()

            train_loss = train_one_epoch(
                model, train_loader, optimizer, device
            )

            train_time = time.time() - start_time

            val_loss = evaluate(
                model, val_loader, device
            )

            perplexity = math.exp(val_loss)

            writer.writerow([
                epoch + 1,
                train_loss,
                val_loss,
                perplexity,
                train_time
            ])

            f.flush()

            print(
                f"Epoch {epoch + 1}: "
                f"Train loss={train_loss:.4f}, "
                f"Val loss={val_loss:.4f}, "
                f"Perplexity={perplexity:.4f}, "
                f"Time={train_time:.2f}s",
                flush=True
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss

                model.save_pretrained(output_dir / "model")
                tokenizer.save_pretrained(output_dir / "model")

                print("Saved best model.", flush=True)


    # Save the experiment metadata
    with open(output_dir / "parameter_counts.json", "w") as f:
        json.dump(parameter_counts, f, indent=4)

    with open(output_dir / "config.yaml", "w") as f:
        yaml.safe_dump(config, f)

    print("Training complete.")


if __name__ == "__main__":
    main()
