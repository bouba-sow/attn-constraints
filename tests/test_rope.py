"""vanilla_rope: rotary positions on q and k, nothing else changed (CPU, fp32)."""

import math

import torch
from conftest import build

from model.modeling import apply_rope, rope_cos_sin, rope_rot_dim

BIG_STD = 0.5


def test_rope_weights_match_vanilla():
    a, b = build("vanilla_rope", seed=3), build("vanilla", seed=3)
    sa, sb = a.state_dict(), b.state_dict()
    assert sa.keys() == sb.keys()
    assert all(torch.equal(sa[k], sb[k]) for k in sa)


def test_rot_dim_is_pythia_quarter():
    cfg = build("vanilla_rope").config  # head_dim 8 -> 2 rotated dims
    assert rope_rot_dim(cfg) == 2
    cfg = build("vanilla_rope", hidden_size=256, num_attention_heads=4).config  # head_dim 64
    assert rope_rot_dim(cfg) == 16


def test_apply_rope_matches_pairwise_rotation():
    torch.manual_seed(0)
    b, h, t, d, rot, theta = 2, 3, 5, 12, 8, 10000.0
    x = torch.randn(b, h, t, d)
    pos = torch.arange(t).repeat(b, 1)
    out = apply_rope(x, *rope_cos_sin(pos, rot, theta))
    ref = x.clone()
    half = rot // 2
    for i in range(t):
        for k in range(half):
            ang = i * theta ** (-2 * k / rot)
            c, s = math.cos(ang), math.sin(ang)
            x1, x2 = x[:, :, i, k], x[:, :, i, k + half]
            ref[:, :, i, k] = x1 * c - x2 * s
            ref[:, :, i, k + half] = x2 * c + x1 * s
    assert torch.allclose(out, ref, atol=1e-5)


def test_rope_scores_depend_on_relative_position_only():
    torch.manual_seed(1)
    q, k = torch.randn(1, 1, 1, 16), torch.randn(1, 1, 1, 16)
    def score(i, j):
        qi = apply_rope(q, *rope_cos_sin(torch.tensor([[i]]), 16, 10000.0))
        kj = apply_rope(k, *rope_cos_sin(torch.tensor([[j]]), 16, 10000.0))
        return (qi * kj).sum().item()
    assert abs(score(7, 3) - score(104, 100)) < 1e-3
    assert abs(score(7, 3) - score(7, 5)) > 1e-3


def test_rope_left_padding_invariance(ids):
    model = build("vanilla_rope", init_std=BIG_STD)
    pad = torch.full((2, 4), 1)
    padded = torch.cat([pad, ids], dim=1)
    mask = torch.cat([torch.zeros_like(pad), torch.ones_like(ids)], dim=1)
    with torch.no_grad():
        a = model(input_ids=ids).logits
        b = model(input_ids=padded, attention_mask=mask).logits[:, 4:]
    assert torch.allclose(a, b, atol=1e-4)


def test_rope_changes_outputs_vs_vanilla(ids):
    with torch.no_grad():
        a = build("vanilla_rope", init_std=BIG_STD)(input_ids=ids).logits
        b = build("vanilla", init_std=BIG_STD)(input_ids=ids).logits
    assert torch.allclose(a[:, 0], b[:, 0], atol=1e-5)  # position 0: no rotation
    assert not torch.allclose(a[:, 1:], b[:, 1:], atol=1e-3)
