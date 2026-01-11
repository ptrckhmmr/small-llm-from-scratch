import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

import config
from utils import set_seed
from model import GPTModel

def generate_text(model: torch.nn.Module, tokenizer: AutoTokenizer, prompt: str, max_new_tokens: int, device: torch.device, temperature: float = 1.0, top_k: int = None) -> str:
    """
    Generates text using the GPT model in an autoregressive manner.

    Args:
        model (torch.nn.Module): The trained GPT model.
        tokenizer (AutoTokenizer): Hugging Face tokenizer.
        prompt (str): The input text string to start generation.
        max_new_tokens (int): The number of tokens to generate.
        device (torch.device): Device to run inference on.
        temperature (float): Controls randomness. 1.0 is standard. 
                           Lower (<1.0) is more deterministic, Higher (>1.0) is more creative.
        top_k (int, optional): If set, only sample from the top K most probable tokens.

    Returns:
        str: The generated text including the original prompt.
    """
    model.eval()
    
    # 1. Tokenize and prepare input
    # We use a batch dimension of 1: (1, seq_len)
    idx = torch.tensor(tokenizer.encode(prompt), dtype=torch.long, device=device).unsqueeze(0)
    
    # 2. Autoregressive Generation Loop
    with torch.no_grad():
        for _ in range(max_new_tokens):
            # Crop the context if it exceeds the model's block size (sequence_length)
            # This implements a sliding window context for long generations
            idx_cond = idx if idx.size(1) <= config.MODEL_CONFIG.sequence_length else idx[:, -config.MODEL_CONFIG.sequence_length:]
            
            # Forward pass
            logits = model(idx_cond)
            
            # Focus only on the last time step (the prediction for the next token)
            logits = logits[:, -1, :] # Shape: (1, vocab_size)
            
            # Apply Temperature
            logits = logits / temperature
            
            # Optional: Top-K Sampling (filters out low probability tails)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                # Mask logits that are smaller than the k-th largest logit
                logits[logits < v[:, [-1]]] = float('-inf')

            # Apply Softmax to get probabilities
            probs = F.softmax(logits, dim=-1)
            
            # Sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1) # Shape: (1, 1)
            
            # EOS token check to stop generation
            if idx_next.item() == tokenizer.eos_token_id:
                idx = torch.cat((idx, idx_next), dim=1)
                break

            # Append sampled index to the running sequence
            idx = torch.cat((idx, idx_next), dim=1)

    # 3. Decode
    # Access the first batch element [0] to get the list of token IDs
    return tokenizer.decode(idx[0].tolist())


def main():
    """
    Main execution function for inference.
    """
    # 1. Setup
    set_seed()
    print(f"Running inference on device: {config.DEVICE}")

    # 2. Load Tokenizer
    hf_tokenizer = AutoTokenizer.from_pretrained("gpt2")

    # 3. Load Model
    if not torch.cuda.is_available() and config.DEVICE.type == 'cuda':
        print("Warning: Config requests CUDA but it is not available. Loading to CPU.")
        map_location = 'cpu'
    else:
        map_location = config.DEVICE

    # Initialize the architecture
    model = GPTModel(config.MODEL_CONFIG, config.DEVICE).to(config.DEVICE)
    try:
        print(f"Loading model weights from {config.SFT_MODEL_PATH}...")
        checkpoint = torch.load(config.SFT_MODEL_PATH, map_location=map_location, weights_only=False)
        # Handle both old format (just state_dict) and new format (full checkpoint)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        print("Model loaded successfully.")
    except FileNotFoundError:
        print(f"Error: Model file not found at {config.SFT_MODEL_PATH}. Please run train.py first.")
        return

    # 4. Define Prompts
    prompts = [
        "The declaration of independence was signed in",
        "What is the color of the sky on a clear day?",
        "At what temperature does water boil?",
        "The capital of the USA is",
        "In which state is Grant County located?",
        "What is the largest mammal on Earth?",
    ]

    if config.SFT_EVALUATION_PROMPTS:
        prompts = [f"Question: {p}\nAnswer:" for p in prompts]
    
    max_gen_tokens = 30
    
    # 5. Run Inference
    print("\n--- Starting Inference ---")
    for prompt in prompts:
        print(f"Prompt:  '{prompt}'")
        
        generated_text = generate_text(
            model=model,
            tokenizer=hf_tokenizer,
            prompt=prompt,
            max_new_tokens=max_gen_tokens,
            device=config.DEVICE,
            temperature=0.8,
            top_k=50         
        )
        
        # Formatting output to distinguish generated part (optional logic)
        print(f"Output:  {generated_text}")
        print("-" * 40)

if __name__ == "__main__":
    main()