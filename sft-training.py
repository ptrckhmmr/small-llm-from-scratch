import os
import time
import torch
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from transformers import AutoTokenizer
import numpy as np
import data
import config
from model import GPTModel
from utils import set_seed




def main():
    """Executes the supervised fine-tuning data preparation and model training."""
    
    # 1. Setup and Initialization
    set_seed()
    hf_tokenizer = AutoTokenizer.from_pretrained("gpt2")
    
    # Load SFT DataLoaders (handles generation if needed)
    train_dataloader, test_dataloader = data.prepare_sft_dataloaders(hf_tokenizer)

    # Initialize Model and move to DEVICE
    model = GPTModel(config.MODEL_CONFIG, config.DEVICE).to(config.DEVICE)

    # 2. Logic: Load SFT checkpoint if exists, ELSE load Pretrained weights
    # We'll handle full state restoration after optimizer/scheduler setup
    resume_sft = os.path.exists(config.SFT_MODEL_PATH)
    
    if not resume_sft:
        if os.path.exists(config.MODEL_PATH):
            print(f"No SFT checkpoint found. Loading PRETRAINED weights from {config.MODEL_PATH}...")
            pretrained_checkpoint = torch.load(config.MODEL_PATH, map_location=config.DEVICE, weights_only=False)
            # Handle both old format (just state_dict) and new format (full checkpoint)
            if 'model_state_dict' in pretrained_checkpoint:
                model.load_state_dict(pretrained_checkpoint['model_state_dict'])
            else:
                model.load_state_dict(pretrained_checkpoint)
        else:
            raise FileNotFoundError("Critical Error: No pretrained model found to start SFT!")

    # 3. Optimizer, Scheduler, and Scaler Setup
    # Use Fused AdamW if available for performance
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.SFT_LEARNING_RATE)
    
    # Scheduler with dynamic step size based on test loss
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 
        mode='min', 
        factor=0.2, 
        patience=5, #10, 
        min_lr=5e-6, 
        threshold=1e-4
    )
    
    # Gradient scaler for mixed precision (only needed if using CUDA)
    scaler = GradScaler(config.DEVICE.type)

    # 4. Training Loop
    losses = []
    test_losses = []
    accumulator = 0
    accumulator_loss = 0.0
    start_step = 0
    start_time = time.time()

    # Restore full SFT training state if checkpoint exists
    if resume_sft:
        print("Found SFT checkpoint. Resuming fine-tuning...")
        checkpoint = torch.load(config.SFT_MODEL_PATH, map_location=config.DEVICE, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        scaler.load_state_dict(checkpoint['scaler_state_dict'])
        start_step = checkpoint['step'] + 1
        losses = checkpoint.get('losses', [])
        test_losses = checkpoint.get('test_losses', [])
        print(f"Resumed SFT training from step {start_step}.")
    
    print(f"Starting SFT training for {config.SFT_NUM_STEPS} steps...")

    for i in range(start_step, config.SFT_NUM_STEPS):
        model.train()
        
        # Get next batch
        example = next(train_dataloader)
        train_input = example["input"].to(config.DEVICE)
        train_target = example["target"].to(config.DEVICE)
        
        # Use autocast for mixed precision if using CUDA
        with autocast(config.DEVICE.type):
            logits = model(train_input)
            
            # Cross-entropy loss: logits are (B, T, V), target is (B, T)
            # F.cross_entropy expects (N, C) and (N) for its inputs
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), 
                train_target.view(-1),
                ignore_index=-100  # Ignore padding tokens (marked as -100 in data.py)
            )
            
            # Normalize loss by accumulation steps
            loss = loss / config.SFT_ACCUMULATION_STEPS 
        
        # Backward pass using the scaler
        if config.DEVICE.type == 'cuda':
            scaler.scale(loss).backward()
        else:
            loss.backward()

        accumulator_loss += loss.item() * config.SFT_ACCUMULATION_STEPS
        accumulator += 1

        # Check for Gradient Accumulation boundary
        if accumulator >= config.SFT_ACCUMULATION_STEPS:
            # Step 1: Unscale gradients, then clip (clipping must happen AFTER unscaling)
            if config.DEVICE.type == 'cuda':
                scaler.unscale_(optimizer)
            
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.SFT_GRADIENT_CLIP_NORM)
            
            # Step 2: Update weights
            if config.DEVICE.type == 'cuda':
                scaler.step(optimizer)
                scaler.update() # Update the scaler for next iteration
            else:
                optimizer.step()
                
            optimizer.zero_grad()

            # Record and reset accumulation metrics
            losses.append(accumulator_loss / config.SFT_ACCUMULATION_STEPS)
            accumulator = 0
            accumulator_loss = 0.0
            
        # 5. Evaluation Block (runs every accumulation period)
        if (i + 1) % config.SFT_EVALUATION == 0:
            model.eval()
            test_loss = 0.0
            test_accumulator = 0
            
            with torch.no_grad():
                for test_example in test_dataloader:
                    test_input = test_example["input"].to(config.DEVICE)
                    test_target = test_example["target"].to(config.DEVICE)
                    
                    with autocast(config.DEVICE.type):
                        test_logits = model(test_input)
                        current_test_loss = F.cross_entropy(
                            test_logits.view(-1, test_logits.size(-1)), 
                            test_target.view(-1),
                            ignore_index=-100  # Ignore padding tokens (marked as -100 in data.py)
                        )
                    
                    test_loss += current_test_loss.item()
                    test_accumulator += 1

                if test_accumulator > 0:
                    avg_test_loss = test_loss / test_accumulator
                    test_losses.append(avg_test_loss)
                    
                    elapsed_time = time.time() - start_time
                    print(f"Step {i + 1}/{config.SFT_NUM_STEPS} | Time: {elapsed_time:.2f}s | Train Loss: {losses[-1]:.4f} | Test Loss: {test_losses[-1]:.4f} | LR: {optimizer.param_groups[0]['lr']:.6f}")

                    # Step the scheduler based on the test loss
                    scheduler.step(avg_test_loss)
                else:
                    print("Warning: Test dataloader was empty or failed.")
                        
    # 7. Final Save with full training state
    print(f"\nTraining complete. Saving final model at step {i + 1}. Final model saved to {config.SFT_MODEL_PATH}.")
    torch.save({
        'step': i,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'scaler_state_dict': scaler.state_dict(),
        'losses': losses,
        'test_losses': test_losses,
    }, config.SFT_MODEL_PATH)
    np.save(f"./data/sft_training_losses_{config.SFT_DATA_PREFIX}.npy", np.array(losses))
    np.save(f"./data/sft_test_losses_{config.SFT_DATA_PREFIX}.npy", np.array(test_losses))

if __name__ == "__main__":
    main()



# Potentially add a small generate inside the evaluation loop to see qualitative results?

