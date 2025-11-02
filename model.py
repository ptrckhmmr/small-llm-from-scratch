import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class GPTConfig:
    """
    Configuration object for the GPT model architecture.

    Args:
        vocabulary_size (int): The size of the vocabulary (number of unique tokens).
        n_layer (int): The number of stacked Transformer blocks.
        n_head (int): The number of attention heads in the MultiHeadAttention layer.
        n_embedding (int): The dimension of the token embeddings (model dimension).
        sequence_length (int): The maximum sequence length (context window size).
    """
    def __init__(self, vocabulary_size: int, n_layer: int, n_head: int, n_embedding: int, sequence_length: int):
        self.vocabulary_size = vocabulary_size
        self.n_layer = n_layer
        self.n_head = n_head
        self.n_embedding = n_embedding
        self.sequence_length = sequence_length



def get_positional_encoding(sequence_length: int, embedding_dimension: int, n: int, device: torch.device) -> torch.Tensor:
    """
    Generates the sinusoidal positional encoding matrix P based on the Transformer paper.

    This function calculates P_pos, 2i and P_pos, 2i+1 using sin and cos functions.

    Args:
        sequence_length (int): The maximum length of the input sequence.
        embedding_dimension (int): The embedding size (d_model).
        n (int): The constant used in the denominator (10000 in the original paper).
        device (torch.device): The device to place the resulting tensor on.

    Returns:
        torch.Tensor: A tensor of shape (1, sequence_length, embedding_dimension)
                      containing the positional encodings.
    """
    # Initialize P on the target device
    P = torch.zeros(sequence_length, embedding_dimension, device=device)

    # Calculate position values (0 to sequence_length - 1)
    position = torch.arange(0, sequence_length, dtype=torch.float, device=device).unsqueeze(1)
    # Calculate dimension values (0, 2, 4, ... up to d_model - 1)
    # The term (2 * i) / d_model is calculated here
    dim_i = torch.arange(0, embedding_dimension, 2, dtype=torch.float, device=device) / embedding_dimension

    # Compute the denominator term 10000^((2 * i) / d_model)
    div_term = torch.exp(dim_i * -math.log(n))

    # Apply sin to even indices (2i)
    P[:, 0::2] = torch.sin(position * div_term)
    # Apply cos to odd indices (2i + 1)
    if embedding_dimension % 2 != 0:
        # Handle case where d_model is odd
        P[:, 1::2] = torch.cos(position * div_term[:-1])
    else:
        P[:, 1::2] = torch.cos(position * div_term)

    # Unsqueeze to get shape (1, sequence_length, embedding_dimension) for broadcasting
    return P.unsqueeze(0)



class CausalSelfAttention(nn.Module):
    """
    Implements a single-head Causal Self-Attention mechanism.

    This attention layer applies a look-ahead mask to ensure a token only
    attends to previous tokens in the sequence.
    """
    def __init__(self, config: GPTConfig, device: torch.device):
        """
        Initializes the layer.

        Args:
            config: The GPT configuration object.
            device: The device (e.g., 'cuda' or 'cpu') for the parameters.
        """
        super().__init__()
        
        # Refactoring: In PyTorch, nn.Linear is generally preferred over nn.Parameter for weight matrices
        # as it handles initialization and device placement more naturally.
        # However, for a *from-scratch* implementation, using nn.Parameter is acceptable 
        # to show explicit weight matrices, but we must handle device manually.

        # For production-level PyTorch, use nn.Linear(config.n_embedding, config.n_embedding)
        self.Wq = nn.Parameter(torch.randn(config.n_embedding, config.n_embedding) / math.sqrt(config.n_embedding)).to(device) # Query weights
        self.Wk = nn.Parameter(torch.randn(config.n_embedding, config.n_embedding) / math.sqrt(config.n_embedding)).to(device) # Key weights
        self.Wv = nn.Parameter(torch.randn(config.n_embedding, config.n_embedding) / math.sqrt(config.n_embedding)).to(device) # Value weights
        
        self.d_k = config.n_embedding # Dimension for scaling factor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Performs the forward pass of the Causal Self-Attention.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, seq_len, n_embedding).

        Returns:
            torch.Tensor: Output tensor of shape (batch_size, seq_len, n_embedding).
        """
        B, T, C = x.shape # Batch size, Sequence length, Channel/Embedding dimension

        # 1. Compute Q, K, V
        queries = x @ self.Wq # (B, T, C) @ (C, C) -> (B, T, C)
        keys = x @ self.Wk
        values = x @ self.Wv

        # 2. Compute Attention Scores (Q * K^T)
        qkt = queries @ keys.transpose(-2, -1) # (B, T, C) @ (B, C, T) -> (B, T, T)

        # 3. Scaling
        qkt_scaled = qkt / math.sqrt(self.d_k)

        # 4. Causal Masking (Look-ahead)
        # Create an upper-triangular matrix (excluding the diagonal) filled with ones.
        causal_mask = torch.triu(
            torch.ones(T, T, device=x.device, dtype=torch.bool), 
            diagonal=1
        )
        # Fill masked positions (future tokens) with negative infinity
        qkt_scaled.masked_fill_(causal_mask, float('-inf'))

        # 5. Softmax
        attn_weights = F.softmax(qkt_scaled, dim=-1)

        # 6. Apply Weights to Values (Attention Output)
        attn_output = attn_weights @ values # (B, T, T) @ (B, T, C) -> (B, T, C)

        return attn_output



class MultiHeadAttention(nn.Module):
    """
    Wrapper for multiple CausalSelfAttention heads, followed by a linear projection.
    """
    def __init__(self, config: GPTConfig, device: torch.device):
        """
        Initializes the multi-head attention module.

        Args:
            config: The GPT configuration object.
            device: The device for the projection layer.
        """
        super().__init__()
        self.n_head = config.n_head
        self.n_embedding = config.n_embedding

        # The individual heads are simple single-head attention layers
        self.attention_heads = nn.ModuleList([
            CausalSelfAttention(config, device) for _ in range(self.n_head)
        ])
        
        # Output projection layer to mix the head outputs
        self.projection = nn.Linear(self.n_embedding * self.n_head, self.n_embedding).to(device)


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Performs the forward pass by running all heads in parallel and projecting the result.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, seq_len, n_embedding).

        Returns:
            torch.Tensor: Output tensor of shape (batch_size, seq_len, n_embedding).
        """
        # Collect outputs from all heads (each is B, T, C)
        head_outputs = [head(x) for head in self.attention_heads]
        
        # Concatenate outputs along the embedding dimension (C) -> (B, T, C * n_head)
        multihead_output = torch.cat(head_outputs, dim=-1)
        
        # Project back to the original embedding dimension (C)
        return self.projection(multihead_output)



class GPTBlock(nn.Module):
    """
    A single Transformer block consisting of Multi-Head Attention and a Feed-Forward Network,
    each preceded by Layer Normalization and followed by a residual connection.
    """
    def __init__(self, config: GPTConfig, device: torch.device):
        """
        Initializes the Transformer block.

        Args:
            config: The GPT configuration object.
            device: The device for the layers.
        """
        super().__init__()
        
        # Refactoring: Apply .to(device) once on the ModuleList/Sequential container.
        # For LayerNorm and the main network, this placement is cleaner.

        # 1. Attention Sub-Block
        self.multiheadattention = MultiHeadAttention(config, device)
        self.layernorm1 = nn.LayerNorm(config.n_embedding, device=device) # Added device argument

        # 2. Feed-Forward Sub-Block
        self.feedforward = nn.Sequential(
            nn.Linear(config.n_embedding, 4 * config.n_embedding, device=device), # Added device argument
            nn.GELU(),
            nn.Linear(4 * config.n_embedding, config.n_embedding, device=device)  # Added device argument
        )
        self.layernorm2 = nn.LayerNorm(config.n_embedding, device=device) # Added device argument

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Performs the forward pass, applying pre-norm residual connections.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, seq_len, n_embedding).

        Returns:
            torch.Tensor: Output tensor of the same shape.
        """
        # First Sub-Block: Pre-Norm Multi-Head Attention + Residual Connection
        # LayerNorm is applied *before* attention (Pre-Normalization, common in modern GPT variants)
        x = x + self.multiheadattention(self.layernorm1(x))
        
        # Second Sub-Block: Pre-Norm Feed-Forward + Residual Connection
        x = x + self.feedforward(self.layernorm2(x))

        return x



class GPTModel(nn.Module):
    """
    The main Generative Pre-trained Transformer (GPT) model architecture.

    It combines token and positional embeddings, stacks multiple Transformer blocks,
    and ends with a final layer norm and a linear projection head for logits.
    """
    def __init__(self, config: GPTConfig, device: torch.device):
        """
        Initializes the entire GPT model.

        Args:
            config: The GPT configuration object.
            device: The device for the layers.
        """
        super().__init__()
        
        self.config = config
        
        # 1. Embedding Layers
        self.token_embedding = nn.Embedding(config.vocabulary_size, config.n_embedding, device=device)
        self.position_encoding = get_positional_encoding(
            config.sequence_length, config.n_embedding, 10000, device
        )
        
        # 2. Transformer Blocks
        # nn.Sequential conveniently runs layers in order
        self.blocks = nn.Sequential(*[GPTBlock(config, device) for _ in range(config.n_layer)])
        
        # 3. Final Layers (Projection Head)
        self.layer_norm = nn.LayerNorm(config.n_embedding, device=device)
        self.head = nn.Linear(config.n_embedding, config.vocabulary_size, bias=False, device=device)
        
        # Weight tying: In GPT, the input token embedding and output projection
        # weights are often tied for efficiency and regularization.
        self.head.weight = self.token_embedding.weight # Share weights

        #TODO: Double check weight tying implementation
        
    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """
        Performs the forward pass of the GPT model.

        Args:
            idx (torch.Tensor): Input token indices of shape (batch_size, sequence_length).

        Returns:
            torch.Tensor: Logits (raw predictions) of shape (batch_size, sequence_length, vocabulary_size).
        """
        B, T = idx.shape
        
        # 1. Embeddings: Sum token embedding and positional encoding
        token_emb = self.token_embedding(idx) # (B, T, C)
        # Slicing P from (1, T_max, C) to (1, T, C) for dynamic sequence length
        position_emb = self.position_encoding[:, :T, :] 
        
        x = token_emb + position_emb # (B, T, C)

        #TODO : Verify broadcasting behavior here

        # 2. Transformer Blocks
        x = self.blocks(x)

        # 3. Final Projection
        x = self.layer_norm(x)
        logits = self.head(x) # (B, T, vocab_size)

        return logits
    


#TODO: Need to implement inference function separately and refactored

def inference(tokenizer, config, device, model, prompt, max_new_tokens):
    model.eval()
    with torch.no_grad():
        tokens = tokenizer.encode(prompt)
        for _ in range(max_new_tokens):
            number_tokens = len(tokens)
            tokens_padded = tokens + [tokenizer.eos_token_id] * (config.sequence_length - number_tokens)
            tokens_padded = torch.tensor(tokens_padded).unsqueeze(0).to(device)
            logits = model(tokens_padded)
            probabilities = torch.softmax(logits[0, number_tokens-1, :], dim=-1)
            predicted_token = torch.multinomial(probabilities, num_samples=1).item()
            tokens.append(predicted_token)
        return tokenizer.decode(tokens)
    

def inference(tokenizer, config, device, model, prompt: str, max_new_tokens: int) -> str:
    """
    Generates new text tokens based on a prompt using autoregressive sampling.

    This function performs greedy decoding or sampling up to a maximum number of tokens,
    managing sequence padding to match the model's context window.

    Args:
        tokenizer: The tokenizer (e.g., tiktoken) used to encode/decode text.
        config: The GPT configuration object, needed for sequence_length.
        device: The device ('cuda' or 'cpu') where the model resides.
        model (nn.Module): The trained GPT model instance.
        prompt (str): The starting text prompt.
        max_new_tokens (int): The maximum number of tokens to generate.

    Returns:
        str: The complete generated text (prompt + new tokens).
    """
    model.eval() # 1. Set model to evaluation mode (disables dropout, batch norm updates)
    
    # 2. Initial Encoding
    tokens = tokenizer.encode(prompt)
    current_tokens_count = len(tokens)
    
    # The generation loop should stop if the prompt is already too long
    if current_tokens_count > config.sequence_length:
        print(f"Warning: Prompt length ({current_tokens_count}) exceeds max sequence length ({config.sequence_length}).")
        tokens = tokens[-config.sequence_length:]
        current_tokens_count = config.sequence_length

    # --- Inference Loop ---
    with torch.no_grad(): # 3. Disable gradient tracking for efficiency and stability
        
        for _ in range(max_new_tokens):
            # A. Prepare Input for the Model
            
            # Refactoring: Use slicing to enforce the context window limit (T)
            # This ensures that even in the loop, we only feed the max allowed tokens.
            context_tokens = tokens[-config.sequence_length:]
            
            # Pad the context to the model's max sequence length (T)
            # The model is trained on sequences of length T, so we must pad to T.
            num_to_pad = config.sequence_length - len(context_tokens)
            
            # Refactoring: Use the actual tokenizer.pad_token_id if available,
            # or continue using the provided eos_token_id for simplicity in this case.
            tokens_padded = context_tokens + [tokenizer.eos_token_id] * num_to_pad
            
            # Convert to tensor and move to device
            input_tensor = torch.tensor(tokens_padded).unsqueeze(0).to(device) # (1, T)
            
            # B. Forward Pass
            logits = model(input_tensor) # (1, T, vocab_size)
            
            # C. Sample Next Token
            
            # The prediction is for the token *after* the last non-padded token.
            # When padding is used, the relevant logit is at index (T - 1) if the whole 
            # sequence is fed, but since we are slicing the input to T, the relevant 
            # logit is at the last *actual* token position.
            
            # Refactoring: The index should be len(context_tokens) - 1, NOT config.sequence_length - 1
            # logits[0, -1, :] grabs the logit for the last position of the input_tensor,
            # which is the position to predict the *next* token.
            
            # We grab the logits for the last valid (non-padded) token position
            # Use -1 to be robust to full context windows.
            next_token_logits = logits[0, len(context_tokens) - 1, :]
            
            # Convert logits to probabilities
            probabilities = torch.softmax(next_token_logits, dim=-1)
            
            # Sample the next token
            predicted_token = torch.multinomial(probabilities, num_samples=1).item()
            
            # D. Update Sequence and Stop Condition
            
            # Stop if the model predicts the End-Of-Sequence token
            if predicted_token == tokenizer.eos_token_id:
                break
                
            # Append the new token to the sequence
            tokens.append(predicted_token)

    # 4. Decode and Return
    return tokenizer.decode(tokens)