import torch
import torch.nn as nn
from config import LFM3Config
from torch.nn.functional import silu

class LFM3MLP(nn.Module):
    def __init__(self, config: LFM3Config):
        super().__init__()

        self.hidden_size = config.hidden_size   # d
        self.intermediate_size = config.intermediate_size   # m
        self.hidden_dropout = config.hidden_dropout

        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)

        self.dropout = nn.Dropout(self.hidden_dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        gate_projected = self.gate_proj(x)
        up_projected = self.up_proj(x)

        out = self.down_proj(silu(gate_projected) * up_projected)
        out = self.dropout(out)

        return out

if __name__ == "__main__":
    config = LFM3Config()
    x = torch.randn(2, 4, config.hidden_size)
    mlp = LFM3MLP(config=config)
    mlp.eval()
    out = mlp(x)

    assert x.shape == out.shape
    assert sum(p.numel() for p in mlp.parameters()) == 3 * config.hidden_size * config.intermediate_size
    assert torch.equal(mlp(x.index_fill(1, torch.tensor([2]), 1.0))[:, [0, 1, 3]], out[:, [0, 1, 3]]) 
