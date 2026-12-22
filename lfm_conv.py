import torch
import torch.nn as nn
from config import LFM2Config

class LFM2ConvBlock(nn.Module):
    def __init__(self, config: LFM2Config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size

        #Input projection to gates and values
        self.input_projection = nn.Linear(
            self.hidden_size,
            3 * self.hidden_size,               #B, C, x
            bias=False
        )

        # Short Convolution
        self.conv = nn.Conv1d(
            self.hidden_size,
            self.hidden_size,
            kernel_size=config.conv_kernel_size,
            padding=config.conv_kernel_size // 2,
            groups=self.hidden_size, #Depthwise convolution for efficiency
            bias=False
        )

        # Output Projection
        self.output_projection = nn.Linear(
            self.hidden_size, self.hidden_size, bias=False
        )

        self.dropout = nn.Dropout(config.hidden_dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, hidden_size = x.shape

        #Input projection: B, C, x = linear(x)
        projected = self.input_projection(x)        # (B, L, 3*H)
        B, C, x_proj = projected.chunk(3, dim=-1)   # (B, L, H)

        x_gated = B*x_proj

        x_conv_input = x_gated.transpose(1, 2)      # (B, H, L)
        x_conv = self.conv(x_conv_input)
        x_conv = x_conv.transpose(1, 2)

        x_gated_2 = C * x_conv
        x_gated_2 = self.dropout(x_gated_2)

        output = self.output_projection(x_gated_2)

        return output