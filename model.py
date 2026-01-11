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
        dropout (float): Dropout probability for regularization (default: 0.1).
    """
    def __init__(self, vocabulary_size: int, n_layer: int, n_head: int, n_embedding: int, sequence_length: int, dropout: float = 0.1):
        self.vocabulary_size = vocabulary_size
        self.n_layer = n_layer
        self.n_head = n_head
        self.n_embedding = n_embedding
        self.sequence_length = sequence_length
        self.dropout = dropout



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

    NOTE: This class is kept for educational comparison. The actual model uses
    MultiHeadAttention below, which is a more efficient batched implementation.
    This single-head version helps illustrate the core attention mechanism
    before scaling to multiple heads.
    """
    def __init__(self, config: GPTConfig, head_dim: int, device: torch.device):
        """
        Initializes the layer.

        Args:
            config: The GPT configuration object.
            head_dim: The dimension of each attention head.
            device: The device (e.g., 'cuda' or 'cpu') for the parameters.
        """
        super().__init__()
        self.head_dim = head_dim

        # For production-level PyTorch, use nn.Linear(config.n_embedding, head_dim)
        self.Wq = nn.Linear(config.n_embedding, head_dim, bias=False, device=device)
        self.Wk = nn.Linear(config.n_embedding, head_dim, bias=False, device=device)
        self.Wv = nn.Linear(config.n_embedding, head_dim, bias=False, device=device)
        self.d_k = head_dim  # Scaling factor should be head_dim

        # Pre-compute causal mask and register as buffer (moves with model to device)
        # Upper triangular matrix with True above the diagonal (positions to mask)
        self.register_buffer('causal_mask', 
            torch.triu(torch.ones(config.sequence_length, config.sequence_length), diagonal=1).bool()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Performs the forward pass of the Causal Self-Attention.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, seq_len, n_embedding).

        Returns:
            torch.Tensor: Output tensor of shape (batch_size, seq_len, head_dim).
        """
        B, T, C = x.shape # Batch size, Sequence length, Channel/Embedding dimension

        # 1. Compute Q, K, V
        queries = self.Wq(x) #x @ self.Wq # (B, T, C) @ (C, C) -> (B, T, C)
        keys = self.Wk(x) # x @ self.Wk
        values = self.Wv(x) # x @ self.Wv

        # 2. Compute Attention Scores (Q * K^T)
        qkt = queries @ keys.transpose(-2, -1) # (B, T, C) @ (B, C, T) -> (B, T, T)

        # 3. Scaling
        qkt_scaled = qkt / math.sqrt(self.d_k)

        # 4. Causal Masking (Look-ahead)
        # Use pre-computed mask, sliced to current sequence length
        # Fill masked positions (future tokens) with negative infinity
        qkt_scaled.masked_fill_(self.causal_mask[:T, :T], float('-inf'))

        # 5. Softmax
        attn_weights = F.softmax(qkt_scaled, dim=-1)

        # 6. Apply Weights to Values (Attention Output)
        attn_output = attn_weights @ values # (B, T, T) @ (B, T, C) -> (B, T, C)

        return attn_output



class MultiHeadAttention(nn.Module):
    """
    Efficient Multi-Head Causal Self-Attention using batched matrix operations.
    
    Instead of running each head sequentially, this implementation computes all heads
    in parallel by reshaping tensors to include the head dimension in the batch.
    """
    def __init__(self, config: GPTConfig, device: torch.device):
        """
        Initializes the multi-head attention module.

        Args:
            config: The GPT configuration object.
            device: The device for the layers.
        """
        super().__init__()
        self.n_head = config.n_head
        self.n_embedding = config.n_embedding
        self.head_dim = config.n_embedding // config.n_head
        
        assert config.n_embedding % config.n_head == 0, "n_embedding must be divisible by n_head"

        # Single linear layers that project to all heads at once
        # Output shape: (B, T, n_embedding) where n_embedding = n_head * head_dim
        self.Wq = nn.Linear(config.n_embedding, config.n_embedding, bias=False, device=device)
        self.Wk = nn.Linear(config.n_embedding, config.n_embedding, bias=False, device=device)
        self.Wv = nn.Linear(config.n_embedding, config.n_embedding, bias=False, device=device)
        
        # Output projection layer to mix the head outputs
        self.projection = nn.Linear(config.n_embedding, config.n_embedding, device=device)
        
        # Dropout layers
        self.attn_dropout = nn.Dropout(config.dropout)  # Applied after softmax
        self.resid_dropout = nn.Dropout(config.dropout)  # Applied after projection
        
        # Pre-compute causal mask and register as buffer
        self.register_buffer('causal_mask', 
            torch.triu(torch.ones(config.sequence_length, config.sequence_length, device=device), diagonal=1).bool()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Performs efficient multi-head attention using batched operations.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, seq_len, n_embedding).

        Returns:
            torch.Tensor: Output tensor of shape (batch_size, seq_len, n_embedding).
        """
        B, T, C = x.shape  # Batch size, Sequence length, Embedding dimension

        # 1. Compute Q, K, V for all heads at once
        # Shape: (B, T, n_embedding) -> (B, T, n_head, head_dim) -> (B, n_head, T, head_dim)
        q = self.Wq(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.Wk(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = self.Wv(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # 2. Compute attention scores for all heads in parallel
        # (B, n_head, T, head_dim) @ (B, n_head, head_dim, T) -> (B, n_head, T, T)
        attn_scores = q @ k.transpose(-2, -1)
        
        # 3. Scale by sqrt(head_dim)
        attn_scores = attn_scores / math.sqrt(self.head_dim)
        
        # 4. Apply causal mask (same mask for all heads)
        attn_scores.masked_fill_(self.causal_mask[:T, :T], float('-inf'))
        
        # 5. Softmax to get attention weights
        attn_weights = F.softmax(attn_scores, dim=-1)
        
        # 6. Apply attention dropout (prevents over-reliance on specific tokens)
        attn_weights = self.attn_dropout(attn_weights)
        
        # 7. Apply attention weights to values
        # (B, n_head, T, T) @ (B, n_head, T, head_dim) -> (B, n_head, T, head_dim)
        attn_output = attn_weights @ v
        
        # 8. Reshape back: (B, n_head, T, head_dim) -> (B, T, n_head, head_dim) -> (B, T, n_embedding)
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, T, C)
        
        # 9. Final projection with residual dropout
        return self.resid_dropout(self.projection(attn_output))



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
        
        # Residual dropout for feed-forward output
        self.resid_dropout = nn.Dropout(config.dropout)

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
        # Note: Residual dropout for attention is already applied inside MultiHeadAttention
        x = x + self.multiheadattention(self.layernorm1(x))
        
        # Second Sub-Block: Pre-Norm Feed-Forward + Residual Connection
        # Apply residual dropout after feed-forward, before adding to residual
        x = x + self.resid_dropout(self.feedforward(self.layernorm2(x)))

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
        # Register positional encoding as buffer so it moves with model.to(device)
        self.register_buffer('position_encoding', get_positional_encoding(
            config.sequence_length, config.n_embedding, 10000, device
        ))
        
        # Embedding dropout (applied after combining token + positional embeddings)
        self.embed_dropout = nn.Dropout(config.dropout)
        
        # 2. Transformer Blocks
        # nn.Sequential conveniently runs layers in order
        self.blocks = nn.Sequential(*[GPTBlock(config, device) for _ in range(config.n_layer)])
        
        # 3. Final Layers (Projection Head)
        self.layer_norm = nn.LayerNorm(config.n_embedding, device=device)
        self.head = nn.Linear(config.n_embedding, config.vocabulary_size, bias=False, device=device)
        
        # Weight tying: In GPT, the input token embedding and output projection
        # weights are often tied for efficiency and regularization.
        self.head.weight = self.token_embedding.weight # Share weights

        
        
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
        
        # Apply embedding dropout
        x = self.embed_dropout(x)


        # 2. Transformer Blocks
        x = self.blocks(x)

        # 3. Final Projection
        x = self.layer_norm(x)
        logits = self.head(x) # (B, T, vocab_size)

        return logits
    




