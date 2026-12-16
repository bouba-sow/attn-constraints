"""vanilla_rope: rotary positions on q and k, nothing else changed (CPU, fp32)."""

import json
import math

import numpy as np
import pytest
import torch
import train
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


# noisy_rope_l<lambda>: noisy attention plus the same rotary positions.

def test_noisy_rope_weights_match_noisy():
    a, b = build("noisy", seed=4, rope=True), build("noisy", seed=4)
    sa, sb = a.state_dict(), b.state_dict()
    assert sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)
    assert a.config.use_rope and not b.config.use_rope


def test_noisy_rope_changes_outputs_vs_noisy(ids):
    with torch.no_grad():
        a = build("noisy", init_std=BIG_STD, rope=True)(input_ids=ids).logits
        b = build("noisy", init_std=BIG_STD)(input_ids=ids).logits
    assert torch.allclose(a[:, 0], b[:, 0], atol=1e-5)  # position 0: no rotation, same seeded noise
    assert not torch.allclose(a[:, 1:], b[:, 1:], atol=1e-3)


@pytest.mark.parametrize("spec, lam", [("noisy_rope_l0", 0.0), ("noisy_rope_l0.01", 0.01), ("noisy_rope_l1", 1.0)])
def test_parse_noisy_rope_spec(spec, lam):
    assert train.parse_attn_spec(spec) == ("noisy", None, lam)
    assert train.attn_uses_rope(spec) and not train.attn_uses_rope(spec.replace("_rope", ""))
    a = train.parse_args(["--attn", spec, "--size", "125m", "--seed", "2", "--data-root", "d", "--runs-root", "r"])
    assert (a.run_name, a.attn_type, a.noisy_lambda) == (f"{spec}_125m_s2", "noisy", lam)


@pytest.mark.parametrize("bad", ["noisy_rope", "noisy_rope_l", "rope_noisy_l0.1", "noisy_l0.1_rope"])
def test_parse_noisy_rope_rejects(bad):
    with pytest.raises(ValueError):
        train.parse_attn_spec(bad)


def test_noisy_rope_training_run_saves_rope_config(tmp_path):
    root = tmp_path / "data"
    (root / "tokenizer").mkdir(parents=True)
    stream = np.tile(np.arange(2, 50, dtype=np.uint16), 400)
    stream.tofile(root / "train.bin")
    stream[:2000].tofile(root / "val.bin")
    (root / "manifest.json").write_text(json.dumps({"train": {"sha256": "x"}, "val": {"sha256": "y"}}))
    args = ["--attn", "noisy_rope_l0.1", "--size", "2l", "--seed", "1", "--seq-len", "32", "--batch-seqs", "4",
            "--micro-batch", "2", "--max-steps", "3", "--eval-every", "3", "--eval-batch", "4", "--ckpt-every", "100",
            "--resume-every", "1000", "--log-every", "1", "--device", "cpu", "--noise-final-windows", "8",
            "--data-root", str(root), "--runs-root", str(tmp_path / "runs")]
    assert train.main(args) == 0
    cfg = json.loads((tmp_path / "runs" / "noisy_rope_l0.1_2l_s1" / "final" / "config.json").read_text())
    assert (cfg["attn_type"], cfg["noisy_lambda"], cfg["rope"], cfg["rope_pct"]) == ("noisy", 0.1, True, 0.25)


# window<N>_rope: the hard N-gram (window) models plus the same rotary positions.

def test_window_rope_weights_match_window():
    a, b = build("window", seed=5, window_size=3, rope=True), build("window", seed=5, window_size=3)
    sa, sb = a.state_dict(), b.state_dict()
    assert sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)
    assert a.config.use_rope and not b.config.use_rope
    assert rope_rot_dim(a.config) == rope_rot_dim(build("vanilla_rope").config)


def test_window_rope_changes_outputs_vs_window(ids):
    with torch.no_grad():
        a = build("window", window_size=3, init_std=BIG_STD, rope=True)(input_ids=ids).logits
        b = build("window", window_size=3, init_std=BIG_STD)(input_ids=ids).logits
    assert torch.allclose(a[:, 0], b[:, 0], atol=1e-5)  # position 0: no rotation
    assert not torch.allclose(a[:, 1:], b[:, 1:], atol=1e-3)


def test_window_rope_keeps_the_window(ids):
    # Changing a token outside every layer's reach (L x (N - 1) + 1 tokens back) leaves the output unchanged.
    model = build("window", window_size=3, init_std=BIG_STD, rope=True)
    n_layers = model.config.num_hidden_layers
    reach = n_layers * 2 + 1
    t = ids.shape[1]
    changed = ids.clone()
    changed[:, 0] = (changed[:, 0] + 1) % 97
    with torch.no_grad():
        a, b = model(input_ids=ids).logits, model(input_ids=changed).logits
    assert torch.allclose(a[:, reach:], b[:, reach:], atol=1e-5)
    assert not torch.allclose(a[:, :reach], b[:, :reach], atol=1e-3)
    assert reach < t


def test_window_rope_matches_vanilla_rope_when_window_covers_everything(ids):
    # With N >= sequence length the window mask is a no-op, so window<N>_rope == vanilla_rope.
    with torch.no_grad():
        a = build("window", seed=6, window_size=ids.shape[1], init_std=BIG_STD, rope=True)(input_ids=ids).logits
        b = build("vanilla_rope", seed=6, init_std=BIG_STD)(input_ids=ids).logits
    assert torch.allclose(a, b, atol=1e-5)


@pytest.mark.parametrize("spec, n", [("window2_rope", 2), ("window13_rope", 13), ("window25_rope", 25)])
def test_parse_window_rope_spec(spec, n):
    assert train.parse_attn_spec(spec) == ("window", n, None)
    assert train.attn_uses_rope(spec) and not train.attn_uses_rope(spec.replace("_rope", ""))
    a = train.parse_args(["--attn", spec, "--size", "2l", "--seed", "3", "--data-root", "d", "--runs-root", "r"])
    assert (a.run_name, a.attn_type, a.window_size, a.attn_label) == (f"{spec}_2l_s3", "window", n, spec)
    plain = train.parse_args(["--attn", f"window{n}", "--size", "2l", "--seed", "3", "--data-root", "d", "--runs-root", "r"])
    assert plain.run_name == f"window{n}_2l_s3" and not train.attn_uses_rope(plain.attn)


@pytest.mark.parametrize("bad", ["window_rope", "window0_rope", "rope_window3", "window3_rope_l0.1", "window3rope"])
def test_parse_window_rope_rejects(bad):
    with pytest.raises(ValueError):
        train.parse_attn_spec(bad)


def test_window_rope_training_run_saves_rope_config(tmp_path):
    root = tmp_path / "data"
    (root / "tokenizer").mkdir(parents=True)
    stream = np.tile(np.arange(2, 50, dtype=np.uint16), 400)
    stream.tofile(root / "train.bin")
    stream[:2000].tofile(root / "val.bin")
    (root / "manifest.json").write_text(json.dumps({"train": {"sha256": "x"}, "val": {"sha256": "y"}}))
    args = ["--attn", "window7_rope", "--size", "2l", "--seed", "1", "--seq-len", "32", "--batch-seqs", "4",
            "--micro-batch", "2", "--max-steps", "3", "--eval-every", "3", "--eval-batch", "4", "--ckpt-every", "100",
            "--resume-every", "1000", "--log-every", "1", "--device", "cpu",
            "--data-root", str(root), "--runs-root", str(tmp_path / "runs")]
    assert train.main(args) == 0
    run = tmp_path / "runs" / "window7_rope_2l_s1"
    cfg = json.loads((run / "final" / "config.json").read_text())
    assert (cfg["attn_type"], cfg["window_size"], cfg["rope"], cfg["rope_pct"], cfg["rope_theta"]) == ("window", 7, True, 0.25, 10000.0)
    assert json.loads((run / "run_config.json").read_text())["args"]["attn"] == "window7_rope"
