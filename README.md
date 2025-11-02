# small-llm-from-scratch

🧠 Mini-GPT

This project implements a modularized, from-scratch Generative Pre-trained Transformer (GPT) model using PyTorch, designed to train on a corpus of text and perform text generation (autoregressive inference).

The architecture is based on the Decoder-Only Transformer and incorporates best practices like pre-normalization, residual connections, and weight tying.

📁 Project Structure

The project uses a modular design to separate concerns into four core files:
File	Role	Description
config.py	Configuration	Central file for all hyperparameters, model sizes (N_EMBEDDING, N_LAYER), and training constants (NUM_STEPS).
data.py	Data Pipeline	Handles dataset loading, tokenization (using GPT-2), chunking into fixed-length sequences, and preparing PyTorch DataLoaders.
model.py	Architecture	Defines the model classes: GPTConfig, CausalSelfAttention, GPTBlock, and the main GPTModel. Also contains the robust inference function.
train.py	Execution	The main entry point. Orchestrates data loading, model initialization, the training loop, checkpoint saving, and final inference.
requirements.txt	Dependencies	Lists all required Python packages for full reproducibility.

🚀 Setup and Installation

Follow these steps to set up the environment and install dependencies.

1. Environment Setup

Create and activate a Python virtual environment:
Bash

# Create the environment
python -m venv venv 


2. Install Dependencies

Install all necessary packages using the provided requirements.txt:
Bash

pip install -r requirements.txt

3. Create Necessary Directories

The script requires directories to save the processed data and the model checkpoints:
Bash

mkdir -p data models

⚙️ Configuration Details

The project is highly configurable via config.py. The current settings are optimized for a quick test run:
Parameter	Description
TRAIN_ROWS	Number of samples to use for the training data generation.
CHUNK_SIZE / SEQUENCE_LEN	The context window size (T) for the Transformer.
N_LAYER The number of stacked Transformer blocks.
N_EMBEDDING	The model's latent dimension (dmodel​).
NUM_STEPS	Total optimization steps to run.
BATCH_SIZE	Batch size per training step.
MODEL_PATH	Location where the model checkpoint will be saved.

▶️ How to Execute

The entire pipeline—data processing, training, and final inference—is executed by running the train.py script.

1. Run the Main Script

Execute the script from your terminal:
Bash

python train.py

2. Execution Flow Details

    Data Check: train.py calls data.prepare_dataloaders(). If the tokenized parquet files are not found, the script will:

        Download raw CNN/Daily Mail data.

        Tokenize articles and chunk them into sequences of length 128.

        Save cnn_dailymail_train.parquet and cnn_dailymail_test.parquet to the ./data directory.

    Model Loading/Training:

        The script attempts to load the model from the path specified in config.MODEL_PATH.

        If the file is not found, training begins for 1500 steps. The model will save the final checkpoint.

        If the file is found, training is skipped, and the model is loaded for immediate inference.

    Inference:

        The trained or loaded model generates text for a fixed set of prompts, demonstrating its language capabilities.

3. Restarting Training

To force the model to retrain from scratch (i.e., ignore the existing checkpoint), simply delete the saved model file:
Bash

rm ./models/pretrained_gpt_model.pth