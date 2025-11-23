import torch
import config


def set_seed(seed_value=config.SEED):
    """Sets seeds for complete reproducibility."""
    torch.manual_seed(seed_value)
    if config.DEVICE.type == 'cuda':
        torch.cuda.manual_seed_all(seed_value)