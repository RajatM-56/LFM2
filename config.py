from dataclasses import dataclass

@dataclass
class LFM3Config:
    vocab_size: int = 32768  # No of unique tokens in vocabulary
    hidden_size: int = 1024  # Dimension of each singular token
    # Dimension of the size of tokens when stretched inside the model
    intermediate_size: int = 2816  

    layer_types: tuple[str, ...] = (
        ("conv", "conv")
        + ("global", "conv", "swa", "conv") * 5
        + ("global", "conv")
    )

    conv_kernel_size: int = 7  # Size of each kernel
    num_attn_heads: int = 16  # No. of attention heads per attention block

    swa_window_size: int = 256  # No. of tokens allowed to look back at in SWA
    num_key_value_heads: int = 4  # No. of key value heads in one GQA block

    max_position_embed: int = 32768  # Maximum position RoPE will precoumpute sin/cos for
    initializer_range: float = 0.02  # Sets the standard deviation for the normal distribution
    rms_norm_eps: float = 1e-6  # Standard RMS norm epsilon so that no divide by 0 happens
    swa_rope_theta: float = 10_000.0  # Standard RoPE base frequency for SWA
    global_rope_theta: float = 1_000_000.0  # Standard RoPE base frequency for Global

    use_sandwich_norm: bool = True  # Apply RMSNorm both before and after layers

    # Forces input and output embedding layer to have the same weight
    tie_word_embed: bool = True

    # Fraction of dimensions that get positional embedding by RoPE
    partial_rotary_factor: float = 0.5

    # Learn a head gate to silence noisy/irrelevant heads
    use_head_gate: bool = True

    pad_token_id: int = 0  # Padding token ID
    bos_token_id: int = 1  # Beginning of sentance token ID
    eos_token_id: int = 2  # End of sentance token ID

    # Dropout weights in attention layer to reduce over reliance on one word
    attn_dropout: float = 0.0
    # Dropout Neurons in hidden layers to reduce over reliance on one neuron
    hidden_dropout: float = 0.0

    # Dimension of the attention heads
    @property
    def attn_head_dim(self) -> int:
        return self.hidden_size // self.num_attn_heads

    # Total layers present in the model comprising of all layers.
    @property
    def num_layers(self) -> int:
        return len(self.layer_types)

    # Verification of some properties post initialization
    def __post_init__(self):
        self.layer_types = tuple(self.layer_types)

        assert self.hidden_size % self.num_attn_heads == 0
        assert self.swa_window_size >= 1
        assert self.num_attn_heads % self.num_key_value_heads == 0

        assert all(layer in {"conv", "swa", "global"} for layer in self.layer_types)
