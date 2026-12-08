from datasets import load_dataset
from transformers import AutoTokenizer
from itertools import chain

TOKENIZER_ID = "EleutherAI/gpt-neo-125M"
DATASET_ID = "roneneldan/TinyStories"

# Load the GPT-Neo tokenizer
def load_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_ID)
    tokenizer.pad_token = tokenizer.eos_token

    return tokenizer

# Load TinyStories dataset
def load_stories():
    dataset = load_dataset(DATASET_ID)

    return dataset

# Convert stories into token IDs
def tokenize_stories(dataset, tokenizer):
    def tokenize(batch):
        tokens = tokenizer(
            batch["text"],
            add_special_tokens=False,
            truncation=False
        )

        tokens["input_ids"] = [
            ids + [tokenizer.eos_token_id]
            for ids in tokens["input_ids"]
        ]

        return {"input_ids": tokens["input_ids"]}

    return dataset.map(
        tokenize,
        batched=True,
        remove_columns=dataset.column_names
    )

""" Flatten indivdiual stories into one long sequence of tokens
    within each preprocessing batch and dividing it into chunks of 256
"""
def group_tokens(dataset, block_size=256):
    def group(batch):
        tokens = list(chain.from_iterable(batch["input_ids"]))

        total_length = len(tokens)
        total_length = (total_length // block_size) * block_size

        input_ids = [
            tokens[i:i + block_size]
            for i in range(0, total_length, block_size)
        ]

        return {"input_ids": input_ids}

    return dataset.map(group, batched=True)


""" Load tokenizer and dataset and convert the data into tokens.
    Then split tokens into training data and validation data.
"""
def prepare_datasets(block_size=256,
                     max_train_stories=None,
                     max_val_stories=None):

    tokenizer = load_tokenizer()
    dataset = load_stories()

    train_data = dataset["train"]
    val_data = dataset["validation"]


    # Control how much data is processed for testing so not all 2.1 million stories gets processed
    if max_train_stories is not None:
        train_data = train_data.select(
            range(min(max_train_stories, len(train_data)))
        )

    if max_val_stories is not None:
        val_data = val_data.select(
            range(min(max_val_stories, len(val_data)))
        )

    train_data = tokenize_stories(train_data, tokenizer)
    val_data = tokenize_stories(val_data, tokenizer)

    train_data = group_tokens(train_data, block_size)
    val_data = group_tokens(val_data, block_size)

    return train_data, val_data, tokenizer
