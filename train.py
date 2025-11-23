import os
import time
import torch
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from transformers import AutoTokenizer
import numpy as np
import config 
import data   
from model import GPTModel
from utils import set_seed



def main():
    """Executes the data preparation, model training, and inference pipeline."""

    # 1. Setup and Initialization
    set_seed()
    hf_tokenizer = AutoTokenizer.from_pretrained("gpt2")
    
    # Load DataLoaders (handles generation if needed)
    train_dataloader, test_dataloader = data.prepare_dataloaders(hf_tokenizer)

    # Initialize Model and move to DEVICE
    model = GPTModel(config.MODEL_CONFIG, config.DEVICE).to(config.DEVICE)

    # Initialize the GradScaler for Mixed Precision (AMP)
    scaler = GradScaler(config.DEVICE.type)
    
    # Ensure model directory exists
    os.makedirs(os.path.dirname(config.MODEL_PATH), exist_ok=True)

    #if config.DIRECT_INFERENCE:
    #    # NOTE: When loading a saved model for inference/resuming, 
    #    # load it onto the device and re-initialize the scaler if needed.
    #    model = torch.load(config.MODEL_PATH, map_location=config.DEVICE)
    #    print(f"Loaded existing model from {config.MODEL_PATH}. Skipping training.")
    #else:
        
    # 2. Training Setup
    print(f"Starting training loop on {config.DEVICE}...")

    # Check for existing checkpoint
    use_existing_model = os.path.exists(config.MODEL_PATH)
    if use_existing_model:
        model = torch.load(config.MODEL_PATH, map_location=config.DEVICE)
        print(f"Loaded existing model from {config.MODEL_PATH}. Continue training.")
        
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.7, patience=100, min_lr=1e-5, threshold=5e-3
    #optimizer, mode='min', factor=0.3, patience=10, min_lr=5e-6, threshold=1e-4
    )

    losses = []
    test_losses = []
    accumulator = 0 
    accumulator_loss = 0.0
    start_time = time.time()

    # 3. Training Loop Execution
    for step in range(1, config.NUM_STEPS + 1):
        model.train()
        example = next(train_dataloader)
        train_input = example['input'].to(config.DEVICE)
        train_target = example['target'].to(config.DEVICE)
            
        # --- START: AMP Context Manager ---
        with autocast(config.DEVICE.type):
            # Forward pass and loss calculation
            logits = model(train_input)
            # Ensure loss calculation is compatible with the model's output and target
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), train_target.view(-1))
        # --- END: AMP Context Manager ---

        # Use the scaler to perform backward pass (handles scaling the loss)
        scaler.scale(loss).backward()

        accumulator += 1
        accumulator_loss += loss.item() # Use unscaled loss for logging

        # Gradient accumulation logic
        if accumulator >= config.ACCUMULATION_STEPS:
                
            # Unscale the gradients before clipping
            scaler.unscale_(optimizer) 
                
            # Clip the gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.MAX_GRAD_NORM)
                
            # Perform optimizer step and update the scaler
            scaler.step(optimizer)
            scaler.update() # Checks for NaNs/Infs and updates the scale factor

            optimizer.zero_grad()

            avg_train_loss = accumulator_loss / accumulator
            losses.append(avg_train_loss)
            accumulator = 0
            accumulator_loss = 0.0
                
            # Perform Test Evaluation
            test_loss_sum = 0.0
            test_accumulator = 0
            model.eval()
            with torch.no_grad():
                for test_example in test_dataloader:
                    test_input = test_example['input'].to(config.DEVICE)
                    test_target = test_example['target'].to(config.DEVICE)

                    # Use autocast for evaluation too (for efficiency)
                    with autocast(config.DEVICE.type): 
                        test_logits = model(test_input)
                        test_loss_sum += F.cross_entropy(
                            test_logits.view(-1, test_logits.size(-1)), 
                            test_target.view(-1)
                        ).item()
                    test_accumulator += 1

                avg_test_loss = test_loss_sum / test_accumulator
                test_losses.append(avg_test_loss)
                    
                # NOTE: Recreating dataloader is a simple way to reset the test iterator
                # but should be checked for performance implications in a final product.
                #train_dataloader, test_dataloader = data.prepare_dataloaders(hf_tokenizer)

                scheduler.step(avg_test_loss)
                elapsed = time.time() - start_time
                print(f"Step {step}/{config.NUM_STEPS}, Train Loss: {avg_train_loss:.4f}, Test Loss: {test_losses[-1]:.4f}, LR: {optimizer.param_groups[0]['lr']:.6f}, Time Elapsed: {elapsed:.2f} s.")
        
    # Save final checkpoint
    print(f"Saving final model checkpoint at step {step}.")
    torch.save(model, config.MODEL_PATH)
    np.save('./data/training_losses_wikitext_large_run2.npy', np.array(losses))
    np.save('./data/test_losses_wikitext_large_run2.npy', np.array(test_losses))


if __name__ == "__main__":
    main()
