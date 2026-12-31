import torch
import torch.nn as nn
from config import LFM3Config
import torch.nn.functional as F

class LFM3ConvBlock(nn.Module):
    def __init__(self, config: LFM3Config):
        super().__init__()

        self.hidden_size = config.hidden_size
        self.kernel_size = config.conv_kernel_size

        # Input projections for (B, L, H) to (B, L, 3 * H)
        self.in_proj = nn.Linear(self.hidden_size, 3 * self.hidden_size, bias=False)

        # 1D Depthwise convolution so each channel gets its own conv_kernel_size length convoltuion weights
        self.conv = nn.Conv1d(
            self.hidden_size, 
            self.hidden_size, 
            kernel_size=self.kernel_size,
            groups=self.hidden_size,
            bias=False, # Activation handled by gating and RMSNorm
            padding=0   # No symmetric padding so prevent peek at future tokens
        )

        # Combine results from B, C gates
        self.out_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)

        # Prevent over-reliance on one neuron
        self.dropout = nn.Dropout(config.hidden_dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # B, L, H = x.shape   # (batch_size, seq_len, hidden_size)

        # Project x to 3 different matrices along the last dimension
        B, C, x_proj = self.in_proj(x).chunk(3, dim=-1)

        # Pass through the B gate
        x_gated = B * x_proj    # Still in (B, L, H)
        x_gated = x_gated.transpose(1, 2)   # Now in (B, H, L)

        # Add 6 zeroes before the first tokens to give weights something to slide onto
        x_gated = F.pad(x_gated, pad=(self.kernel_size - 1, 0), value=0)   

        # Perform the depth-wise convolution operation after B gate
        x_conv = self.conv(x_gated)


        x_conv = x_conv.transpose(1, 2) # back to (B, L, H)

        # pass through the C gate
        x_gated_2 = C * x_conv

        # Apply dropout and project output
        out = self.out_proj(self.dropout(x_gated_2))

        return out

# Testing to match shapes and sizes
if __name__ == "__main__":
    x1 = torch.randn((2, 16, LFM3Config.hidden_size))
    x2 = x1.clone()

    x2[:, 5:, :] += 10

    block = LFM3ConvBlock(LFM3Config(conv_kernel_size=3))
    block.eval()
    out1 = block(x1)
    out2 = block(x2)

    assert x1.shape == out1.shape
    assert (out1[:, :5, :] - out2[:, :5, :]).abs().max().item() == 0.0
    assert (out1[:, 5:, :] - out2[:, 5:, :]).abs().max().item() != 0.0

    print("Testing Passed!")
