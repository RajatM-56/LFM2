import torch
import torch.nn as nn

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps  # Small value to avoid divide by zero
        self.weight = nn.Parameter(torch.ones(dim)) # Learnable weights to prioritise any required features

    # Compute the RMSNorm (x / RMS(x))
    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) 

    # Return the final RMSNorm
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self._norm(x.float()).type_as(x)
        return output * self.weight
