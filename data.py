# data.py

import os
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
from itertools import cycle
import config

###################### Pre-Training Data Preparation ######################

def check_local_dataset_exists() -> bool:
    """Checks if the tokenized and chunked datasets exist locally."""
    return os.path.exists(config.TRAIN_FILE) and os.path.exists(config.TEST_FILE)

def tokenize_and_chunk(dataset_raw: Dataset, tokenizer: AutoTokenizer, chunk_size: int, max_rows: int):
    """
    Generator that tokenizes raw text and yields fixed-size input/target pairs.
    
    Args:
        dataset_raw: The raw dataset containing text examples.
        tokenizer: The tokenizer to use for encoding text.
        chunk_size: The size of each chunk (sequence length).
        max_rows: Maximum number of chunks to generate.
    
    Yields:
        dict: Contains 'input' and 'target' token sequences.
    """
    buffer = []
    row_count = 0

    for example in dataset_raw:
        tokens = tokenizer(example["text"], truncation=False, padding=False)["input_ids"]
        buffer.extend(tokens)

        while len(buffer) >= chunk_size + 1:
            if row_count >= max_rows:
                return
            
            input_chunk = buffer[:chunk_size]
            target_chunk = buffer[1:chunk_size + 1]

            yield {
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
                raw_dataset, tokenizer, config.CHUNK_SIZE, config.TRAIN_ROWS + config.TEST_ROWS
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

    train_dataloader = cycle(DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True))
    test_dataloader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE, shuffle=False)
    
    return train_dataloader, test_dataloader





###################### Supervised Fine-Tuning Data Preparation ######################

def check_sft_dataset_exists() -> bool:
    """Checks if the tokenized and processed SFT datasets exist locally."""
    return os.path.exists(config.SFT_TRAIN_FILE) and os.path.exists(config.SFT_TEST_FILE)

def sft_process_and_chunk(dataset_raw: Dataset, tokenizer: AutoTokenizer, max_sequence_len: int, max_rows: int):
    """
    Generator that processes raw QA examples into a formatted string, tokenizes it, 
    and chunks/truncates into fixed-size input/target pairs for SFT.
    """
    row_count = 0
    
    # Define the template for instruction fine-tuning
    prompt_template = config.SFT_PROMPT_FORMAT + tokenizer.eos_token # Append EOS token for sequence end

    for example in dataset_raw:
        if row_count >= max_rows:
            break
            
        # 1. Format the example using the template
        formatted_text = prompt_template.format(
            question=example['question'], 
            answer=example['answer']
        )
        
        # 2. Tokenize the formatted text
        # We need the full token sequence (input_ids)
        tokens = tokenizer(
            formatted_text, 
            truncation=True, # Truncate if sequence > tokenizer max length (usually 512/1024)
            max_length=max_sequence_len + 1, # T+1 needed for input/target pair
            padding=False
        )["input_ids"]

        # 3. Create input/target pairs
        # We only consider sequences that can form at least one input/target pair
        if len(tokens) >= 2:
            input_chunk = tokens[:-1] # All tokens except the last one
            target_chunk = tokens[1:]  # All tokens except the first one (shifted target)
            
            # Pad or truncate the sequences to the model's sequence length (T)
            pad_len = max_sequence_len - len(input_chunk)
            
            # Padding strategy:
            # - Input: pad with EOS token (any valid token works since we mask the loss)
            # - Target: pad with -100 (PyTorch convention for ignore_index in cross_entropy)
            if pad_len > 0:
                pad_token_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
                input_chunk = input_chunk + [pad_token_id] * pad_len
                target_chunk = target_chunk + [-100] * pad_len  # -100 tells PyTorch to ignore these positions
            elif pad_len < 0:
                 # Truncate if the length is greater than max_sequence_len
                 input_chunk = input_chunk[:max_sequence_len]
                 target_chunk = target_chunk[:max_sequence_len]
            
            yield {
                "input": input_chunk,
                "target": target_chunk
            }
            
            row_count += 1  # Only count when we actually yield an example


def prepare_sft_dataloaders(tokenizer: AutoTokenizer):
    """
    Main function to prepare and return the training and testing DataLoaders 
    for the Supervised Fine-Tuning (SFT) task.
    """
    if not check_sft_dataset_exists():
        print("SFT tokenized dataset not found locally... Generating and saving to disk.")
        
        # Load raw dataset in streaming mode for large datasets
        raw_dataset_stream = load_dataset(
            config.SFT_DATASET_NAME, 
            split="train", 
            streaming=True
        )

        # Convert generator output to a Hugging Face Dataset
        # The generator yields the processed, tokenized, and chunked examples
        processed_dataset = Dataset.from_generator(
            lambda: sft_process_and_chunk(
                raw_dataset_stream, 
                tokenizer, 
                config.MODEL_CONFIG.sequence_length,
                config.SFT_MAX_ROWS
            )
        )

        # Split and save
        dataset_splits = processed_dataset.train_test_split(
            test_size=config.SFT_TEST_SIZE, 
            seed=config.SEED
        )
        
        os.makedirs(os.path.dirname(config.SFT_TRAIN_FILE), exist_ok=True)
        dataset_splits["train"].to_parquet(config.SFT_TRAIN_FILE)
        dataset_splits["test"].to_parquet(config.SFT_TEST_FILE)
        print("Saved SFT tokenized dataset to disk.")
    else:
        print("SFT tokenized dataset found locally. Loading from disk.")

    # Load from disk
    train_dataset = load_dataset("parquet", data_files=config.SFT_TRAIN_FILE, split="train")
    test_dataset = load_dataset("parquet", data_files=config.SFT_TEST_FILE, split="train")

    # Set format and create DataLoaders
    train_dataset.set_format(type='torch', columns=['input', 'target'])
    test_dataset.set_format(type='torch', columns=['input', 'target'])

    # Using cycle for train dataloader to ensure we don't run out of batches
    train_dataloader = cycle(DataLoader(train_dataset, batch_size=config.SFT_BATCH_SIZE, shuffle=True))
    test_dataloader = DataLoader(test_dataset, batch_size=config.SFT_BATCH_SIZE, shuffle=False)
    
    return train_dataloader, test_dataloader


