import torch
import torch.nn as nn
from typing import Tuple

class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, max_position_embedding:int = 32768, theta: float = 10_000.0):
        super().__init__()

        assert dim % 2 == 0

        self.max_position_embedding = max_position_embedding

        dimensional_indexes = torch.arange(0, dim, 2).float()  # Produces the dimensional indexes (2i) from 0 -> dim - 2
        rotation_speeds = 1.0 / (theta ** (dimensional_indexes / dim))    # Generates the rotation speeds for all even indexes

        # Produce angles of rotation for each position
        angles = torch.outer(torch.arange(0, max_position_embedding, 1).float(), rotation_speeds)

        # Since both pairs in the same vector (x, y) require same angles, we copy the last dimension into 2
        angles = torch.cat((angles, angles), dim=-1)

        # Cache sin and cos both
        self.register_buffer("cos_cached", angles.cos(), persistent=False)
        self.register_buffer("sin_cached", angles.sin(), persistent=False)

    def forward(self, seq_len: int, start_pos: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
        assert start_pos + seq_len <= self.max_position_embedding

        return (
            self.cos_cached[start_pos: start_pos + seq_len],
            self.sin_cached[start_pos: start_pos + seq_len],
        )

# Rotating the half and negating it for sin multiplication
def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)

def apply_rotary_embedding(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    cos = cos[None, None, :, :].to(dtype=q.dtype)
    sin = sin[None, None, :, :].to(dtype=q.dtype)

    rot_dim = cos.shape[-1]
    q_rot = q[..., :rot_dim]
    q_pass = q[..., rot_dim:]
    k_rot = k[..., :rot_dim]
    k_pass = k[..., rot_dim:]

    q_rot = q_rot * cos + rotate_half(q_rot) * sin
    k_rot = k_rot * cos + rotate_half(k_rot) * sin

    if rot_dim < q.shape[-1]:
        return (torch.cat((q_rot, q_pass), dim=-1), torch.cat((k_rot, k_pass), dim=-1))

    return (q_rot, k_rot)

if __name__ == "__main__":
    # 1. Pick the best available device automatically (cuda -> mps -> cpu)
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Running RoPE verification on: {device}")

    # Realistic LFM3 GQA shapes: B=2 batches, T=8 tokens, D=64 head_dim
    # Notice q has 16 heads and k has only 4 KV heads (4:1 GQA ratio)
    B, T, H_q, H_kv, D = 2, 8, 16, 4, 64
    q = torch.randn(B, H_q, T, D, device=device)
    k = torch.randn(B, H_kv, T, D, device=device)

    # ------------------------------------------------------------------
    # TEST 1: Full RoPE (used in SWA layers -> rotates all 64 dims)
    # ------------------------------------------------------------------
    rope_full = RotaryEmbedding(dim=D, max_position_embedding=256).to(device)
    cos_full, sin_full = rope_full(seq_len=T, start_pos=0)
    q_full, k_full = apply_rotary_embedding(q, k, cos_full, sin_full)

    # Output shapes must match inputs exactly
    assert q_full.shape == q.shape, f"Expected {q.shape}, got {q_full.shape}"
    assert k_full.shape == k.shape, f"Expected {k.shape}, got {k_full.shape}"

    # Token 0 has angle = 0 rad (cos=1, sin=0), so it must remain unchanged
    assert torch.allclose(q_full[:, :, 0, :], q[:, :, 0, :], atol=1e-6), "Token 0 should not rotate!"

    # A true rotation preserves vector length (L2 norm) for every token
    assert torch.allclose(q_full.norm(dim=-1), q.norm(dim=-1), atol=1e-5), "Rotation changed vector norms!"
    print("✅ Test 1 passed: Full RoPE shapes, Token-0 identity, and norm preservation.")

    # ------------------------------------------------------------------
    # TEST 2: Partial RoPE (used in Global layers -> rotates first 32 dims)
    # ------------------------------------------------------------------
    rot_dim = D // 2  # partial_rotary_factor = 0.5 -> 32 dims
    rope_partial = RotaryEmbedding(dim=rot_dim, max_position_embedding=256).to(device)
    cos_part, sin_part = rope_partial(seq_len=T, start_pos=0)
    q_part, k_part = apply_rotary_embedding(q, k, cos_part, sin_part)

    assert q_part.shape == q.shape and k_part.shape == k.shape

    # The unrotated pass-through half (dims 32:64) must be bit-for-bit identical
    assert torch.equal(q_part[..., rot_dim:], q[..., rot_dim:]), "Partial RoPE modified pass-through Q dims!"
    assert torch.equal(k_part[..., rot_dim:], k[..., rot_dim:]), "Partial RoPE modified pass-through K dims!"

    # The rotated half (dims 0:32) for token > 0 must actually have changed
    assert not torch.allclose(q_part[:, :, 1:, :rot_dim], q[:, :, 1:, :rot_dim]), "Rotated Q dims did not change!"
    print("✅ Test 2 passed: Partial RoPE rotates dims 0:32 and leaves 32:64 untouched.")

    # ------------------------------------------------------------------
    # TEST 3: Relative Position Invariance (the core math property of RoPE)
    # ------------------------------------------------------------------
    # If we put the same Q and K vectors at positions (5, 2) vs (15, 12),
    # their relative distance is 3 in both cases -> dot product must match!
    q_vec = torch.randn(1, 1, 1, D, device=device)
    k_vec = torch.randn(1, 1, 1, D, device=device)

    cos_5, sin_5 = rope_full(seq_len=1, start_pos=5)
    cos_2, sin_2 = rope_full(seq_len=1, start_pos=2)
    q_at_5, _ = apply_rotary_embedding(q_vec, k_vec, cos_5, sin_5)
    _, k_at_2 = apply_rotary_embedding(q_vec, k_vec, cos_2, sin_2)
    dot_pair_1 = (q_at_5 * k_at_2).sum()

    cos_15, sin_15 = rope_full(seq_len=1, start_pos=15)
    cos_12, sin_12 = rope_full(seq_len=1, start_pos=12)
    q_at_15, _ = apply_rotary_embedding(q_vec, k_vec, cos_15, sin_15)
    _, k_at_12 = apply_rotary_embedding(q_vec, k_vec, cos_12, sin_12)
    dot_pair_2 = (q_at_15 * k_at_12).sum()

    assert torch.allclose(dot_pair_1, dot_pair_2, atol=1e-5), "Dot product is not relative-position invariant!"
    print("✅ Test 3 passed: Relative position dot-product invariance verified.")

    # ------------------------------------------------------------------
    # TEST 4: KV-Cache Single-Token Decode + Mixed Precision (float16)
    # ------------------------------------------------------------------
    # Rotating token at index 5 inside a full sequence must match rotating
    # a single token (seq_len=1) with start_pos=5 (what happens during generation)
    cos_step, sin_step = rope_full(seq_len=1, start_pos=5)
    q_single, k_single = apply_rotary_embedding(q[:, :, 5:6, :], k[:, :, 5:6, :], cos_step, sin_step)
    assert torch.allclose(q_single, q_full[:, :, 5:6, :], atol=1e-6), "KV-cache start_pos mismatch!"

    # Verify float16 inputs stay float16 with zero NaNs
    q_fp16, k_fp16 = q.half(), k.half()
    q_fp16_out, k_fp16_out = apply_rotary_embedding(q_fp16, k_fp16, cos_full, sin_full)
    assert q_fp16_out.dtype == torch.float16 and not torch.isnan(q_fp16_out).any()
    print("✅ Test 4 passed: KV-cache start_pos offset and float16 safety verified.")
    print("\nAll RoPE checks passed!")