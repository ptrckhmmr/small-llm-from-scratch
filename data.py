# data.py

import os
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
from itertools import cycle
import config 


def check_local_dataset_exists() -> bool:
    """Checks if the tokenized and chunked datasets exist locally."""
    return os.path.exists(config.TRAIN_FILE) and os.path.exists(config.TEST_FILE)

def tokenize_and_chunk(dataset_raw: Dataset, tokenizer: AutoTokenizer, chunk_size: int, train_rows: int, test_rows: int):
    """
    Generator that tokenizes raw text and yields fixed-size input/target pairs.
    (Detailed docstring omitted here, but retained from previous iteration)
    """
    buffer = []
    row_count = 0
    max_total_rows = train_rows + test_rows

    for example in dataset_raw:
        tokens = tokenizer(example["text"], truncation=False, padding=False)["input_ids"]
        buffer.extend(tokens)

        while len(buffer) >= chunk_size + 1:
            if row_count >= max_total_rows:
                return
            
            input_chunk = buffer[:chunk_size]
            target_chunk = buffer[1:chunk_size + 1]
            split = "train" if row_count < train_rows else "test"

            yield {
                "split": split,
                "input": input_chunk,
                "target": target_chunk
            }

            buffer = buffer[chunk_size:]
            row_count += 1  

def prepare_dataloaders(tokenizer: AutoTokenizer):
    """
    Main function to prepare and return the training and testing DataLoaders.
    Handles initial generation if data files are missing.
    """
    if not check_local_dataset_exists():
        print("Tokenized dataset not found locally... Generating and saving to disk.")
        
        # Load raw dataset
        raw_dataset = load_dataset(config.DATASET_NAME, config.DATASET_VERSION, split="train")

        # Convert generator output to a Hugging Face Dataset
        tokenized_dataset = Dataset.from_generator(
            lambda: tokenize_and_chunk(
                raw_dataset, tokenizer, config.CHUNK_SIZE, config.TRAIN_ROWS, config.TEST_ROWS
            )
        )

        # Split and save
        dataset_splits = tokenized_dataset.train_test_split(
            test_size=config.TEST_ROWS / (config.TRAIN_ROWS + config.TEST_ROWS), 
            seed=config.SEED
        )
        
        os.makedirs(os.path.dirname(config.TRAIN_FILE), exist_ok=True)
        dataset_splits["train"].to_parquet(config.TRAIN_FILE)
        dataset_splits["test"].to_parquet(config.TEST_FILE)
        print("Saved tokenized dataset to disk.")
    else:
        print("Tokenized dataset found locally. Loading from disk.")

    # Load from disk
    train_dataset = load_dataset("parquet", data_files=config.TRAIN_FILE, split="train")
    test_dataset = load_dataset("parquet", data_files=config.TEST_FILE, split="train")

    # Set format and create DataLoaders
    train_dataset.set_format(type='torch', columns=['input', 'target'])
    test_dataset.set_format(type='torch', columns=['input', 'target'])

    train_dataloader = cycle(DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=False))
    test_dataloader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE, shuffle=False)
    
    return train_dataloader, test_dataloader