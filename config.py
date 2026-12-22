import torch
import torch.nn as nn
from dataclasses import dataclass
import torch.nn.functional as F
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

@dataclass
class LFM2Config:
    vocab_size: int = 32768
    hidden_size: int = 1024
    intermediate_size: int = 2816
    num_conv_blocks:  int = 10
    num_attention_blocks: int = 6
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    conv_kernel_size: int = 3
    max_position_embed: int = 32768
    rms_norm_eps: float = 1e-6
    tie_word_embed: bool = True
    rope_theta: float = 10_000
    attention_dropout: float = 0
    hidden_dropout: float = 0
    initializer_range: float = 0.02
    use_cache: bool = False
    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2
    use_return_dict: bool = True
    output_attentions: bool = False
    output_hidden_state: bool = False
