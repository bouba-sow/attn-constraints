"""Config for the matched attention-constraint suite.

``ConstrainedOPTConfig`` is an ``OPTConfig`` plus ``attn_type``. All other settings are the
same for every attention type. Position embeddings exist only for ``vanilla_pos``, and rotary
positions only for ``vanilla_rope``; every other type is NoPE (the matched comparison).
"""

from __future__ import annotations

from transformers import OPTConfig

ATTN_TYPES = ("vanilla", "vanilla_pos", "vanilla_rope", "alibi", "forget", "stickbreaking", "window", "noisy")

NOISY_NOISE_MODES = ("absolute", "relative", "off")

# Stage 1 (2l, 4l) and stage 2 (125m). Vocab is the Pythia/GPT-NeoX tokenizer padded to 50,304.
SIZES = {
    "2l": dict(num_hidden_layers=2, hidden_size=256, num_attention_heads=4, ffn_dim=1024),
    "4l": dict(num_hidden_layers=4, hidden_size=384, num_attention_heads=6, ffn_dim=1536),
    "125m": dict(num_hidden_layers=12, hidden_size=768, num_attention_heads=12, ffn_dim=3072),
    # CPU tests of the training loop only.
    "test": dict(num_hidden_layers=2, hidden_size=32, num_attention_heads=4, ffn_dim=64),
}


class ConstrainedOPTConfig(OPTConfig):
    model_type = "constrained_opt"

    def __init__(
        self,
        attn_type: str = "vanilla",
        window_size: int | None = None,
        alibi_slope_scale: float = 1.0,
        init_output_scale: bool = False,
        noisy_lambda: float = 0.0,
        noisy_tau0: float = 1e4,
        noisy_tau_floor: float = 1e-4,
        noisy_theta_init: float = 1.0,
        noisy_ref_len: int = 512,
        noise_eval_samples: int = 16,
        noise_eval_seed: int = 0,
        rope_pct: float = 0.25,
        rope_theta: float = 10000.0,
        rope: bool = False,
        noisy_noise: str = "absolute",
        **kwargs,
    ):
        if attn_type not in ATTN_TYPES:
            raise ValueError(f"attn_type must be one of {ATTN_TYPES}, got {attn_type!r}")
        if attn_type == "window" and not (isinstance(window_size, int) and window_size >= 1):
            raise ValueError(f"attn_type='window' needs window_size >= 1, got {window_size!r}")
        self.attn_type = attn_type
        # Only used by attn_type="window" (N-gram attention): keys restricted to i - N < j <= i,
        # i.e. the current token and the N - 1 before it. The grid uses N = 6, 10, 14.
        self.window_size = window_size
        # Only used by attn_type="alibi": multiplies the fixed slopes. 1.0 for training;
        # set to 0.0 at evaluation time to check that a trained model relies on its bias.
        self.alibi_slope_scale = alibi_slope_scale
        # OPT / Megatron-LM init: the residual-branch output projections (self_attn.out_proj,
        # fc2) use init_std / sqrt(2 * num_hidden_layers). Off for stage 1, on for the OPT recipe.
        self.init_output_scale = init_output_scale
        # Only used by attn_type="noisy" (Xu, Dillon & Futrell 2026, ACL; github.com/weijiexu-charlie/
        # resource-rational-encoding): Gaussian noise on each head's output whose variance grows with
        # query-key distance, precision tau_qk = tau0 * exp(-theta_h (q - k)) (+ tau_floor), theta_h =
        # softplus(learned), and a penalty lambda * mean(tau) over a fixed window of noisy_ref_len
        # tokens added to the loss (their normalization window, so lambda keeps their meaning at any
        # training context). Their values: tau0 1e4, floor 1e-4, theta init 1.0, window 512.
        self.noisy_lambda = noisy_lambda
        self.noisy_tau0 = noisy_tau0
        self.noisy_tau_floor = noisy_tau_floor
        self.noisy_theta_init = noisy_theta_init
        self.noisy_ref_len = noisy_ref_len
        # Evaluation of a noisy model (training always samples one noise draw per forward pass):
        # K > 0 returns log of the mean next-token probability over K seeded noise draws (the
        # model's predictive distribution under its noisy memory; reproducible), K = 0 turns the
        # noise off (deterministic attention output).
        self.noise_eval_samples = noise_eval_samples
        self.noise_eval_seed = noise_eval_seed
        # Only used by attn_type="vanilla_rope": rotary embeddings (Su et al. 2021) on the first
        # rope_pct of each head's dimensions, GPT-NeoX layout, base rope_theta. Defaults are
        # Pythia's (rotary_pct 0.25, rotary_emb_base 10000), the benchmark's reference family.
        self.rope_pct = rope_pct
        self.rope_theta = rope_theta
        # Rotary positions on another attention type (noisy: run names noisy_rope_l<lambda>; window:
        # window<N>_rope).
        # vanilla_rope always has them. Configs saved before this flag existed load with False.
        self.rope = bool(rope)
        # How a noisy model's noise is scaled (diagnostics; Xu et al. is "absolute"):
        # "absolute": sigma_i^2 = sum_j a_ij^2 / tau_ij, independent of the values' size;
        # "relative": that sigma times the causal running RMS of the head's value vectors (positions
        #             <= i), so inflating the values no longer buys a better signal-to-noise ratio;
        # "off":      no noise in training or evaluation (theta exists but is unused).
        if noisy_noise not in NOISY_NOISE_MODES:
            raise ValueError(f"noisy_noise must be one of {NOISY_NOISE_MODES}, got {noisy_noise!r}")
        self.noisy_noise = noisy_noise
        kwargs.setdefault("vocab_size", 50304)
        kwargs.setdefault("max_position_embeddings", 1024)
        kwargs.setdefault("do_layer_norm_before", True)
        kwargs.setdefault("activation_function", "relu")
        kwargs.setdefault("enable_bias", True)
        kwargs.setdefault("layer_norm_elementwise_affine", True)
        kwargs.setdefault("dropout", 0.0)
        kwargs.setdefault("attention_dropout", 0.0)
        kwargs.setdefault("activation_dropout", 0.0)
        kwargs.setdefault("layerdrop", 0.0)
        kwargs.setdefault("init_std", 0.02)
        kwargs.setdefault("tie_word_embeddings", False)
        kwargs.setdefault("bos_token_id", 0)
        kwargs.setdefault("eos_token_id", 0)
        kwargs.setdefault("pad_token_id", 1)
        super().__init__(**kwargs)
        # No project_in/project_out: embeddings live in the hidden dimension.
        self.word_embed_proj_dim = self.hidden_size

    @property
    def use_positions(self) -> bool:
        return self.attn_type == "vanilla_pos"

    @property
    def use_rope(self) -> bool:
        return self.attn_type == "vanilla_rope" or self.rope


def make_config(attn_type: str, size: str, **overrides) -> ConstrainedOPTConfig:
    if size not in SIZES:
        raise ValueError(f"size must be one of {tuple(SIZES)}, got {size!r}")
    return ConstrainedOPTConfig(attn_type=attn_type, **SIZES[size], **overrides)
