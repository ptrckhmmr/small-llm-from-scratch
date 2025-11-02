# config.py

import torch
from model import GPTConfig # Assuming GPTConfig is defined in model.py

# --- A. Data Configuration ---
DATASET_NAME = "wikitext"
DATASET_VERSION = "wikitext-103-v1" #"wikitext-2-raw-v1"
TRAIN_FILE = f"./data/{DATASET_NAME}_train.parquet"
TEST_FILE = f"./data/{DATASET_NAME}_test.parquet"
TRAIN_ROWS = 2500000
TEST_ROWS = 10000
CHUNK_SIZE = 512
SEED = 42

# --- B. Model Architecture Configuration ---
# These values will be used to initialize the GPTConfig object
N_LAYER = 24 #8
N_HEAD = 16 #8
N_EMBEDDING = 512 #128
VOCAB_SIZE = 50257 # gpt2 tokenizer vocab size + 1 (for pad/unk if used)
SEQUENCE_LEN = CHUNK_SIZE # 128

# Define the model config object for easy access
MODEL_CONFIG = GPTConfig(
    vocabulary_size=VOCAB_SIZE, 
    n_layer=N_LAYER, 
    n_head=N_HEAD, 
    n_embedding=N_EMBEDDING, 
    sequence_length=SEQUENCE_LEN
)

# --- C. Training Configuration ---
BATCH_SIZE = 8 #64
NUM_STEPS = 25000
ACCUMULATION_STEPS = 32 #100
LEARNING_RATE = 5e-4
MAX_GRAD_NORM = 1.0
MODEL_PATH = f"./models/pretrained_gpt_model_{DATASET_NAME}_run2.pth"

# --- D. Hardware/Environment Setup ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- E. Inference Configuration ---
DIRECT_INFERENCE = False  # Set to True to skip training and load existing model