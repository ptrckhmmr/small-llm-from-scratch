# config.py

import torch
from model import GPTConfig # Assuming GPTConfig is defined in model.py

# --- Hardware/Environment Setup ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

################# Pre-Training Configuration #################
# --- A. Data Configuration Pre-Training ---
DATASET_NAME = "wikitext"
DATASET_VERSION = "wikitext-103-v1" #"wikitext-2-raw-v1"
TRAIN_FILE = f"./data/{DATASET_NAME}_train.parquet"
TEST_FILE = f"./data/{DATASET_NAME}_test.parquet"
TRAIN_ROWS = 1800000
TEST_ROWS = 10000
CHUNK_SIZE = 512
SEED = 42

# --- B. Model Architecture Configuration ---
# These values will be used to initialize the GPTConfig object
N_LAYER = 12 #24 #8
N_HEAD = 8 #32 #16 #8
N_EMBEDDING = 512 #1024 #512 #128
VOCAB_SIZE = 50257 # gpt2 tokenizer vocab size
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
BATCH_SIZE = 8 
ACCUMULATION_STEPS = 64 #32 #8 #100
NUM_STEPS = 500000 #200000 #50000 #25000
EVALUATION = 2500 #1000 #500
LEARNING_RATE = 1e-3 #7e-4 #5e-4
MAX_GRAD_NORM = 1.0
MODEL_PATH = f"./models/pretrained_gpt_model_{DATASET_NAME}_0_500k.pth"
#MODEL_PATH_50k_100k = f"./models/pretrained_gpt_model_{DATASET_NAME}_50k_100k.pth"

#run 2886243 --> 200k default params as with 100k
#run 2886548 --> adjusted params for 200k
#run 2886617 --> 500k run with adjusted params --> best run

################## Supervised Fine-Tuning (SFT) Configuration #################
# --- A. Data Configuration Supervised Fine-Tuning 
SFT_DATASET_NAME = "rubenroy/GammaCorpus-Fact-QA-450k"
SFT_DATA_PREFIX = SFT_DATASET_NAME.replace("/", "_")  # Sanitize for filename
SFT_TRAIN_FILE = f"./data/{SFT_DATA_PREFIX}_sft_train.parquet"
SFT_TEST_FILE = f"./data/{SFT_DATA_PREFIX}_sft_test.parquet"
SFT_PROMPT_FORMAT = "Question: {question}\nAnswer: {answer}"
SFT_MAX_ROWS = 50000 # Max number of rows to process for SFT
SFT_TEST_SIZE = 500

# --- B. Training Configuration Supervised Fine-Tuning
SFT_BATCH_SIZE = 32
SFT_LEARNING_RATE = 2e-5
SFT_NUM_STEPS = 1500       # Total training steps
SFT_ACCUMULATION_STEPS = 4  # Accumulate gradients over 4 batches before update
SFT_EVALUATION = 150         # Run evaluation every 500 steps
SFT_GRADIENT_CLIP_NORM = 1.0    # For stabilizing training
SFT_EVALUATION_PROMPTS = True          # Whether to run evaluation during SFT
SFT_MODEL_PATH = f"./models/sft_finetuned_gpt_model_{SFT_DATA_PREFIX}_0_500k_sft1500.pth"