# 🤖 Build a Small GPT-like LLM from Scratch

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c)
![License](https://img.shields.io/badge/License-MIT-green)

This repository provides a clean, modular, and educational implementation of a decoder-only Generative Pre-trained Transformer (GPT) model built entirely in PyTorch from first principles. It covers the complete LLM training pipeline:

1. **Pre-training** on a large text corpus (WikiText-103)
2. **Supervised Fine-Tuning (SFT)** on a question-answering dataset
3. **Inference** with temperature and top-k sampling

The implementation includes modern training practices like Automatic Mixed Precision (AMP), Gradient Accumulation, Learning Rate Warmup, and Weight Tying.

---

## 📂 Project Structure

```text
.
├── config.py           # ⚙️ Configuration (Hyperparameters, Paths, Model Config)
├── data.py             # 💾 Data Pipeline (Download, Tokenize, Chunk, DataLoader)
├── model.py            # 🧠 Model Architecture (Attention, MLP, GPT Blocks)
├── pre-training.py     # 🏋️ Pre-training Loop (AMP, Warmup, Checkpointing)
├── sft-training.py     # 🎯 Supervised Fine-Tuning Loop
├── inference.py        # 🗣️ Text Generation (Top-K Sampling, Temperature)
├── utils.py            # 🛠️ Utilities (Seeding)
├── requirements.txt
├── README.md
│
├── data/               # (Generated) Stores .parquet datasets and loss logs
└── models/             # (Generated) Stores model checkpoints (.pth)
```

---

## 🚀 Getting Started

### 1. Prerequisites

* **Python:** Version 3.8 or higher
* **Hardware:** A CUDA-capable GPU is recommended for training (~16GB+ VRAM)
### 2. Installation

Clone the repository and install the required dependencies:

```bash
# Clone the repository
git clone https://github.com/ptrckhmmr/small-llm-from-scratch.git
cd small-llm-from-scratch

# Install dependencies
pip install -r requirements.txt
```

---

## 🛠️ Usage

### Step 1: Pre-training

Pre-train the model on WikiText-103 (~1.28 billion tokens). The script automatically downloads and processes the dataset on first run.

```bash
python pre-training.py
```

**What happens:**
- Downloads WikiText-103 from Hugging Face
- Tokenizes and chunks the text into 512-token sequences
- Trains the GPT model with warmup + cosine annealing schedule
- Saves checkpoints to `./models/pretrained_gpt_model_wikitext_0_500k.pth`

### Step 2: Supervised Fine-Tuning (SFT)

Fine-tune the pre-trained model on a question-answering dataset to improve instruction-following capabilities.

```bash
python sft-training.py
```

**What happens:**
- Loads the pre-trained checkpoint
- Downloads and processes the GammaCorpus QA dataset
- Fine-tunes with a lower learning rate and adaptive scheduling
- Saves the fine-tuned model to `./models/sft_finetuned_gpt_model_rubenroy_GammaCorpus-Fact-QA-450k_0_500k_sft1500.pth`

### Step 3: Inference

Generate text using the trained model:

```bash
python inference.py
```

**What happens:**
- Loads the model checkpoint
- Runs predefined prompts through the model
- Generates continuations using top-k sampling and temperature scaling

---

## ⚙️ Configuration

All hyperparameters are centralized in `config.py`. Adjust these to fit your hardware capabilities.

### Model Architecture (~63M parameters)

```python
MODEL_CONFIG = GPTConfig(
    vocabulary_size=50257,  # GPT-2 tokenizer vocabulary
    n_layer=12,             # Transformer blocks
    n_head=8,               # Attention heads (64 dim per head)
    n_embedding=512,        # Model dimension
    sequence_length=512     # Context window
)
```

### Pre-training Configuration

```python
BATCH_SIZE = 8
ACCUMULATION_STEPS = 64      
NUM_STEPS = 500000           
LEARNING_RATE = 1e-3
```

### SFT Configuration

```python
SFT_BATCH_SIZE = 32
SFT_ACCUMULATION_STEPS = 4  
SFT_NUM_STEPS = 1500        
SFT_LEARNING_RATE = 2e-5 
```

---

## 🧠 Technical Architecture

This implementation follows the standard Transformer decoder architecture with modern design choices:

### Multi-Head Causal Self-Attention

- Implements a look-ahead mask (`torch.triu`) to ensure autoregressive prediction
- Each head operates on `n_embedding // n_head` dimensions
- Scaled dot-product attention with proper `sqrt(head_dim)` scaling

### Sinusoidal Positional Encodings

- Fixed mathematical encodings (sine/cosine) from the original Transformer paper
- Allows generalization to sequence lengths not seen during training

### Weight Tying

- Token embedding weights are shared with the output projection layer
- Reduces parameter count and acts as a regularizer

### Pre-Normalization (Pre-LN)

- LayerNorm applied *before* Attention and FFN blocks
- Standard in modern LLMs (GPT-3, LLaMA) for improved training stability

### Training Optimizations

- **Mixed Precision (AMP):** FP16 forward/backward with FP32 master weights
- **Gradient Accumulation:** Simulate larger batch sizes on limited VRAM
- **Gradient Clipping:** Prevents exploding gradients (max_norm=1.0)
- **Learning Rate Warmup:** Linear warmup followed by cosine decay (pre-training)

---

## 📊 Training Pipeline Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                        PRE-TRAINING                             │
│  Dataset: WikiText-103 (~1.28B tokens)                          │
│  Task: Next-token prediction (language modeling)                │
│  Schedule: OneCycleLR (1% warmup → cosine decay)                │
│  Output: pretrained_gpt_model_wikitext_testrun.pth              │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    SUPERVISED FINE-TUNING                       │
│  Dataset: GammaCorpus QA (~50K examples)                        │
│  Task: Question → Answer generation                             │
│  Schedule: ReduceLROnPlateau (adaptive)                         │
│  Output: sft_finetuned_gpt_model.pth                            │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                         INFERENCE                               │
│  Method: Autoregressive generation                              │
│  Sampling: Top-K (k=50) + Temperature (0.8)                     │
│  Context: Sliding window for long generations                   │
└─────────────────────────────────────────────────────────────────┘
```

---

## 📈 Monitoring Training

Training and test losses are logged in real-time and saved to `.npy` files in the `data/` directory:

- `training_losses_wikitext.npy` - Pre-training losses
- `test_losses_wikitext.npy` - Pre-training validation losses  
- `sft_training_losses.npy` - SFT training losses
- `sft_test_losses.npy` - SFT validation losses

You can visualize these with matplotlib:

```python
import numpy as np
import matplotlib.pyplot as plt

losses = np.load('./data/training_losses_wikitext.npy')
plt.plot(losses)
plt.xlabel('Step')
plt.ylabel('Loss')
plt.title('Pre-training Loss')
plt.show()
```

---

## 🕐 Estimated Training Times

| Phase | Steps | Time (A100 GPU) |
|-------|-------|-----------------|
| Pre-training | 50,000 | ~7-8 hours |
| SFT | 5,000 | ~30-60 minutes |
| Inference | - | ~1-2 sec/response |

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.

---

## 🙏 Acknowledgements

- ["Attention Is All You Need"](https://arxiv.org/abs/1706.03762) (Vaswani et al., 2017)
- ["Improving Language Understanding by Generative Pre-Training"](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) (Radford et al., 2018)
- [Hugging Face](https://huggingface.co/) for the Transformers, Tokenizers, and Datasets libraries
- [Andrej Karpathy](https://karpathy.ai/) & [Kevinpdev](https://github.com/kevinpdev/gpt-from-scratch/tree/main) for the "Let's build GPT" inspiration