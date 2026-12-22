import torch
import torch.nn as nn
from typing import Tuple

def precompute_freq_cis(dim: int, end: int, theta: float) -> torch.Tensor:
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    t = torch.arange(end, device=freqs.device)
    freqs = torch.outer(t, freqs).float()

    return torch.polar(torch.ones_like(freqs), freqs)

def apply_rotary_embed(wq: torch.Tensor, wk: torch.Tensor, freqs_cis: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    wq_ = torch.view_as_complex(wq.float().reshape(*wq.shape[:-1], -1, 2))
    wk_ = torch.view_as_complex(wk.float().reshape(*wk.shape[:-1], -1, 2))
    freqs_cis = freqs_cis[:, None, :]
    wq_out = torch.view_as_real(wq_ * freqs_cis).flatten(-2)
    wk_out = torch.view_as_real(wk_ * freqs_cis).flatten(-2)

    return wq_out.type_as(wq), wk_out.type_as(wk)
