"""
Script to run:
    python scripts/train_phase2.py --config <e.g. configs/phase2_baseline.yaml>
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
import yaml
import csv

from tinystories_project.training.dataset import prepare_datasets

from tinystories_project.training.models import (
    build_gpt_neo,
    build_modern_transformer,
    build_mingru,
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
    train_dataset, val_dataset, tokenizer = prepare_datasets(
        block_size=data_config["block_size"],
        max_train_stories=data_config["max_train_stories"],
        max_val_stories=data_config["max_val_stories"]
    )

    train_generator = torch.Generator()
    train_loader = create_dataloader(
        train_dataset,
        batch_size=train_config["batch_size"],
        shuffle=True,
        generator=train_generator
    )

    val_loader = create_dataloader(
        val_dataset,
        batch_size=train_config["batch_size"],
        shuffle=False
    )

    print(f"Training blocks: {len(train_dataset)}")
    print(f"Validation blocks: {len(val_dataset)}")

    # Select and build the model (specified in the config) and optimizer
    architecture = model_config["architecture"]
    
    if architecture == "gpt_neo":
        model = build_gpt_neo(
            vocab_size=len(tokenizer),
            hidden_size=model_config["hidden_size"],
            num_layers=model_config["num_layers"],
            num_heads=model_config["num_heads"],
            block_size=data_config["block_size"],
            eos_token_id=tokenizer.eos_token_id
        )
    
    elif architecture == "modern_transformer":
        model = build_modern_transformer(
            vocab_size=len(tokenizer),
            hidden_size=model_config["hidden_size"],
            num_layers=model_config["num_layers"],
            num_heads=model_config["num_heads"],
            num_kv_heads=model_config["num_kv_heads"],
            intermediate_size=model_config["intermediate_size"],
            block_size=data_config["block_size"],
            eos_token_id=tokenizer.eos_token_id
        )

    elif architecture == "mingru":
        model = build_mingru(
            vocab_size=len(tokenizer),
            hidden_size=model_config["hidden_size"],
            num_layers=model_config["num_layers"],
            block_size=data_config["block_size"],
            eos_token_id=tokenizer.eos_token_id
        )
    
    else:
        raise ValueError(f"Unsupported architecture: {architecture}")

    model = model.to(device)

    parameter_counts = count_parameters(model)
    print(parameter_counts)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_config["learning_rate"],
        weight_decay=train_config["weight_decay"]
    )

    # Save metadata before training and reject incompatible resumes.
    checkpoint_path = output_dir / "checkpoint.pt"
    config_path = output_dir / "config.yaml"
    metrics_path = output_dir / "training_metrics.csv"
    state = None
    if checkpoint_path.exists():
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if state["config"] != config:
            raise ValueError("Checkpoint configuration differs from requested configuration.")
    elif metrics_path.exists() or (output_dir / "model").exists():
        raise RuntimeError("Existing results without a resumable checkpoint; use a new output directory.")

    with open(config_path, "w") as f:
        yaml.safe_dump(config, f)
    with open(output_dir / "parameter_counts.json", "w") as f:
        json.dump(parameter_counts, f, indent=4)

    rows = []
    best_val_loss = float("inf")
    first_epoch, first_batch, partial_loss, elapsed = 0, 0, 0.0, 0.0
    if state is not None:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        first_epoch, first_batch = state["epoch"], state["batch"]
        partial_loss, elapsed = state["loss_sum"], state["elapsed"]
        best_val_loss, rows = state["best_val_loss"], state["rows"]
        torch.set_rng_state(state["cpu_rng"])
        if device.type == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        print(f"Resuming epoch {first_epoch + 1}, after batch {first_batch}", flush=True)

    def save_checkpoint(epoch, batch, loss_sum, elapsed):
        temp = checkpoint_path.with_suffix(".tmp")
        torch.save({
            "config": config, "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "epoch": epoch,
            "batch": batch, "loss_sum": loss_sum, "elapsed": elapsed,
            "best_val_loss": best_val_loss, "rows": rows,
            "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
        }, temp)
        os.replace(temp, checkpoint_path)

    def write_metrics():
        temp = metrics_path.with_suffix(".tmp")
        with open(temp, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "train_loss", "val_loss", "perplexity", "train_time_seconds"])
            writer.writerows(rows)
        os.replace(temp, metrics_path)

    write_metrics()
    for epoch in range(first_epoch, train_config["epochs"]):
        # Recreate the same shuffled order when resuming this epoch.
        train_generator.manual_seed(config["seed"] + epoch)
        start_batch = first_batch if epoch == first_epoch else 0
        loss_sum = partial_loss if epoch == first_epoch else 0.0
        prior_time = elapsed if epoch == first_epoch else 0.0
        start_time = time.time()

        def checkpoint_batch(batch, running_loss):
            if batch % 1000 == 0:
                save_checkpoint(epoch, batch, running_loss, prior_time + time.time() - start_time)
                print(f"Saved checkpoint at batch {batch}.", flush=True)

        train_loss = train_one_epoch(
            model, train_loader, optimizer, device,
            epoch=epoch + 1, epochs=train_config["epochs"],
            start_batch=start_batch, total_loss=loss_sum,
            checkpoint_callback=checkpoint_batch,
        )
        train_time = prior_time + time.time() - start_time
        val_loss = evaluate(model, val_loader, device)
        perplexity = math.exp(val_loss)
        rows.append([epoch + 1, train_loss, val_loss, perplexity, train_time])
        print(f"Epoch {epoch + 1}: Train loss={train_loss:.4f}, "
              f"Val loss={val_loss:.4f}, Perplexity={perplexity:.4f}, "
              f"Time={train_time:.2f}s", flush=True)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model.save_pretrained(output_dir / "model")
            tokenizer.save_pretrained(output_dir / "model")
            print("Saved best model.", flush=True)
        save_checkpoint(epoch + 1, 0, 0.0, 0.0)
        write_metrics()

    print("Training complete.")


if __name__ == "__main__":
    main()
