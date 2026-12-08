import torch
from torch.utils.data import DataLoader

# Converts individual dataset examples into a batch
def collate_batch(examples):
    input_ids = torch.tensor(
        [example["input_ids"] for example in examples],
        dtype=torch.long
    )

    return {
        "input_ids": input_ids,
        "labels": input_ids.clone()
    }

# Loads multiple sequences at a time instead of needing to individually feed them into the model
def create_dataloader(dataset, batch_size, shuffle=False, generator=None):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        collate_fn=collate_batch
    )

def train_one_epoch(model, dataloader, optimizer, device, *, epoch=1, epochs=1, start_batch=0, total_loss=0.0, checkpoint_callback=None, log_every=100):
    model.train()

    for batch_num, batch in enumerate(dataloader, start=1):
        if batch_num <= start_batch:
            continue
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad()

        outputs = model(
            input_ids=input_ids,
            labels=labels
        )

        loss = outputs.loss

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

        if batch_num % log_every == 0 or batch_num == len(dataloader):
            print(f"Epoch {epoch}/{epochs} | Batch {batch_num}/{len(dataloader)} | "
                  f"Avg loss={total_loss / batch_num:.4f}", flush=True)

        if checkpoint_callback is not None:
            checkpoint_callback(batch_num, total_loss)

    return total_loss / len(dataloader)

def evaluate(model, dataloader, device):
    model.eval()

    total_loss = 0.0

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                labels=labels
            )

            total_loss += outputs.loss.item()

    return total_loss / len(dataloader)
