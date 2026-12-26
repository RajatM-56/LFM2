import torch
import torch.nn as nn

class SlidingWindowAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, window_size: int, dropout: float):
        super().__init__()
        self.dim = dim                          # Dimension of the input token
        self.num_heads = num_heads              # Total Number of heads per layer
        self.window_size = window_size          # Sliding Window size
        self.dropout = dropout
        self.head_dim = dim // num_heads        # Dimension of each head

        assert self.dim % self.num_heads == 0
        assert window_size >= 1

        # Linear Projection to QKV
        self.q_proj = nn.Linear(self.dim, self.dim, bias=False)     # Contains learnable W_q
        self.k_proj = nn.Linear(self.dim, self.dim, bias=False)     # Contains learnable W_k
        self.v_proj = nn.Linear(self.dim, self.dim, bias=False)     # Contains learnable W_v

        self.attn_dropout = nn.Dropout(self.dropout)

        # Contains a learnable matrix to combine all Q, K, V and attention result to the 
        self.out_proj = nn.Linear(self.dim, self.dim, bias=False)                   

    def _create_sliding_window_mask(self, seq_len: int, device: torch.device):
        mask = torch.triu(
            torch.tril(
                torch.ones(
                    seq_len, 
                    seq_len,
                    device=device,
                    dtype=torch.bool
                ), 
                diagonal=0
            ),
            diagonal=-(self.window_size-1)
        )
        return mask

    def forward(self, x: torch.Tensor):
        B, T, C = x.shape

        q = self.q_proj(x)              # (B, T, C)
        k = self.k_proj(x)              # (B, T, C)
        v = self.v_proj(x)              # (B, T, C)

        q = torch.reshape(q, (B, T, self.num_heads, self.head_dim)).transpose(1, 2) # (B, T, C) -> (B, T, N_H, D_H) -> (B, N_H, T, D_H)
        k = torch.reshape(k, (B, T, self.num_heads, self.head_dim)).transpose(1, 2)
        v = torch.reshape(v, (B, T, self.num_heads, self.head_dim)).transpose(1, 2)

        scaled_scores = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        mask = self._create_sliding_window_mask(T, device=x.device)
        print(mask)
        print("\n")
        scaled_scores = scaled_scores.masked_fill(~mask, float('-inf'))
        attn_weights = torch.softmax(scaled_scores, -1)
        attn_weights = self.attn_dropout(attn_weights)

        out = attn_weights @ v

        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.out_proj(out)
        return out

if __name__ == "__main__":
    swa = SlidingWindowAttention(dim=64, num_heads=4, window_size=3, dropout=0.0)
    x = torch.randn(2, 6, 64)

    out = swa.forward(x)
    print(out)
    