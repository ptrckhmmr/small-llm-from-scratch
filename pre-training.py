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
    """Executes the data preparation and model training."""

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

        
    # 2. Training Setup
    print(f"Starting training loop on {config.DEVICE}...")
        
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=1e-1) #1e-2 for 100k & 200k runs
    
    # Learning rate scheduler with warmup + cosine annealing
    # OneCycleLR provides linear warmup followed by cosine decay
    # Note: steps_per_epoch accounts for gradient accumulation
    effective_steps = config.NUM_STEPS // config.ACCUMULATION_STEPS
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=config.LEARNING_RATE,
        total_steps=effective_steps,
        pct_start=0.01, #0.025, #0.05, --> for 500k; for 200k ; for 100k   # 5% of training for warmup
        anneal_strategy='cos',    # Cosine annealing after warmup
        div_factor=25,            # initial_lr = max_lr / div_factor
        final_div_factor=1000     # final_lr = initial_lr / final_div_factor
    )

    losses = []
    test_losses = []
    accumulator = 0 
    accumulator_loss = 0.0
    avg_train_loss = 0.0
    start_step = 1
    start_time = time.time()

    # Check for existing checkpoint and restore full training state
    if os.path.exists(config.MODEL_PATH):
        print(f"Loading checkpoint from {config.MODEL_PATH}...")
        checkpoint = torch.load(config.MODEL_PATH, map_location=config.DEVICE, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        scaler.load_state_dict(checkpoint['scaler_state_dict'])
        start_step = checkpoint['step'] + 1
        losses = checkpoint.get('losses', [])
        test_losses = checkpoint.get('test_losses', [])
        print(f"Resumed training from step {start_step}.")

    # 3. Training Loop Execution
    for step in range(start_step, config.NUM_STEPS + 1):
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
            loss = loss / config.ACCUMULATION_STEPS  # Scale loss for accumulation
        # --- END: AMP Context Manager ---

        # Use the scaler to perform backward pass (handles scaling the loss)
        scaler.scale(loss).backward()

        accumulator += 1
        accumulator_loss += loss.item() * config.ACCUMULATION_STEPS # Unscale the loss back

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
            
            # Step the scheduler after each optimizer update (required for OneCycleLR)
            scheduler.step()

            avg_train_loss = accumulator_loss / accumulator
            losses.append(avg_train_loss)
            accumulator = 0
            accumulator_loss = 0.0
                
        # Perform Test Evaluation
        if step % config.EVALUATION == 0:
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

                if test_accumulator > 0:
                    avg_test_loss = test_loss_sum / test_accumulator
                    test_losses.append(avg_test_loss)
                    
                    # Note: OneCycleLR is stepped after each optimizer update, not based on loss
                    elapsed = time.time() - start_time
                    print(f"Step {step}/{config.NUM_STEPS}, Train Loss: {avg_train_loss:.4f}, Test Loss: {test_losses[-1]:.4f}, LR: {optimizer.param_groups[0]['lr']:.6f}, Time Elapsed: {elapsed:.2f} s.")
                else:
                    print(f"Warning: Test dataloader was empty at step {step}.")
        
    # Save final checkpoint with full training state
    print(f"Saving final model at step {step}.")
    torch.save({
        'step': step,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'scaler_state_dict': scaler.state_dict(),
        'losses': losses,
        'test_losses': test_losses,
    }, config.MODEL_PATH)
    np.save(f"./data/training_losses_{config.DATASET_NAME}_0_500k.npy", np.array(losses))
    np.save(f"./data/test_losses_{config.DATASET_NAME}_0_500k.npy", np.array(test_losses))


if __name__ == "__main__":
    main()
