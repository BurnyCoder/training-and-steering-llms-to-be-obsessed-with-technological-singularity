"""TDD unit tests for Qwen3.5 steering math, orthogonal controls, knock-out idempotency, and hook cleanup."""

from __future__ import annotations

import torch
import torch.nn as nn

from singularity_obsession_llm.steering import (
    apply_causal_knockout_or_swap,
    apply_residual_steering,
    get_layer_block_types,
    make_orthogonal_random_vector,
    orthogonal_knockout_tensor,
    project_through_qwenscope_sae,
    resolve_decoder_layers,
)


class _DummyHybridLayer(nn.Module):
    """Mimics HF transformers v5 Qwen3_5DecoderLayer returning a raw Tensor and exposing block_type."""

    def __init__(self, dim: int, block_type: str) -> None:
        super().__init__()
        self.block_type = block_type
        self.proj = nn.Linear(dim, dim, bias=False)
        nn.init.eye_(self.proj.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class _DummyHybridModel(nn.Module):
    """Minimal 4-layer 3:1 hybrid model matching Qwen3.5's `.model.layers` contract."""

    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(
            [
                _DummyHybridLayer(dim, "linear_attention"),
                _DummyHybridLayer(dim, "linear_attention"),
                _DummyHybridLayer(dim, "linear_attention"),
                _DummyHybridLayer(dim, "full_attention"),
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.model.layers:
            x = layer(x)
        return x


def test_orthogonal_random_vector_exact_orthogonality_and_norm() -> None:
    """Verify C0 random vector has matched norm, <v_rand, v_sing> == 0, and resists seed collisions."""
    gen = torch.Generator(device="cpu").manual_seed(42)
    v_sing = torch.randn(64, generator=gen)  # Intentionally collides with default seed=42
    v_rand = make_orthogonal_random_vector(v_sing, target_norm=3.5, seed=42)
    assert abs(float(v_rand.norm(p=2).item()) - 3.5) < 1e-5
    cos = float(torch.dot(v_rand, v_sing) / (v_rand.norm() * v_sing.norm()))
    assert abs(cos) < 1e-5
    assert int((v_rand.abs() > 1e-3).sum().item()) > 32


def test_orthogonal_knockout_is_idempotent_and_zeros_projection() -> None:
    """Verify P_perp(P_perp(h)) == P_perp(h) and <P_perp(h), v_hat> == 0."""
    h = torch.randn(2, 5, 32)
    v = torch.randn(32)
    v_hat = v / v.norm()
    h1 = orthogonal_knockout_tensor(h, v_hat, alpha=1.0)
    h2 = orthogonal_knockout_tensor(h1, v_hat, alpha=1.0)
    assert torch.allclose(h1, h2, atol=1e-5)
    proj = torch.matmul(h1, v_hat)
    assert float(proj.abs().max().item()) < 1e-5


def test_steering_and_knockout_hooks_apply_cleanly_and_cleanup() -> None:
    """Verify Tensor-returning hybrid layers are steered cleanly with zero leaked hooks on exit."""
    model = _DummyHybridModel(dim=16)
    layers = resolve_decoder_layers(model)
    assert get_layer_block_types(layers) == [
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
    ]

    x = torch.zeros(1, 3, 16)
    v = torch.ones(16)
    with apply_residual_steering(model, {2: v}, positions="all"):
        y_all = model(x)
    assert torch.allclose(y_all, torch.ones_like(x), atol=1e-5)

    # Confirm zero residual hooks remain after context exit
    assert all(len(layer._forward_hooks) == 0 for layer in layers)

    # Confirm positions="response" modifies ONLY the last token on multi-token prefill
    with apply_residual_steering(model, {2: v}, positions="response"):
        y_resp = model(x)
    assert torch.allclose(y_resp[:, :-1, :], torch.zeros(1, 2, 16), atol=1e-5)
    assert torch.allclose(y_resp[:, -1:, :], torch.ones(1, 1, 16), atol=1e-5)

    # Confirm causal knock-out + swap eliminates v_sing and injects v_bridge
    v_sing = torch.zeros(16)
    v_sing[0] = 1.0
    v_bridge = torch.zeros(16)
    v_bridge[1] = 2.0
    x_sing = torch.zeros(1, 2, 16)
    x_sing[..., 0] = 5.0
    with apply_causal_knockout_or_swap(model, {3: v_sing}, alpha=1.0, swap_add_vectors={3: v_bridge}):
        y_swap = model(x_sing)
    assert float(y_swap[..., 0].abs().max().item()) < 1e-5
    assert torch.allclose(y_swap[..., 1], torch.full((1, 2), 2.0), atol=1e-5)
    assert all(len(layer._forward_hooks) == 0 for layer in layers)


def test_qwenscope_sae_topk_sparsity() -> None:
    """Verify Qwen-Scope Top-K SAE encoder keeps at most k active features per token."""
    residuals = torch.randn(2, 4, 16)
    sae = {"W_enc": torch.randn(64, 16), "b_enc": torch.zeros(64)}
    acts = project_through_qwenscope_sae(residuals, sae, top_k=5)
    assert acts.shape == (2, 4, 64)
    nonzero_per_tok = (acts > 0).sum(dim=-1)
    assert int(nonzero_per_tok.max().item()) <= 5


def test_compose_sequential_lora_adapters_exact_identity(tmp_path) -> None:
    """Verify sequential LoRA block composition reproduces exact sum of linear updates."""
    import json
    from safetensors.torch import load_file, save_file
    from singularity_obsession_llm.modeling import compose_sequential_lora_adapters

    d1 = tmp_path / "m1"
    d2 = tmp_path / "m2_delta"
    dout = tmp_path / "m2_final"
    d1.mkdir()
    d2.mkdir()

    r1, a1 = 4, 8
    r2, a2 = 6, 12
    A1, B1 = torch.randn(r1, 16), torch.randn(12, r1)
    A2, B2 = torch.randn(r2, 16), torch.randn(12, r2)

    save_file({"base_model.model.layer.q_proj.lora_A.weight": A1, "base_model.model.layer.q_proj.lora_B.weight": B1}, str(d1 / "adapter_model.safetensors"))
    (d1 / "adapter_config.json").write_text(json.dumps({"r": r1, "lora_alpha": a1, "target_modules": ["q_proj"]}), encoding="utf-8")

    save_file({"base_model.model.layer.q_proj.lora_A.weight": A2, "base_model.model.layer.q_proj.lora_B.weight": B2}, str(d2 / "adapter_model.safetensors"))
    (d2 / "adapter_config.json").write_text(json.dumps({"r": r2, "lora_alpha": a2, "target_modules": ["q_proj"]}), encoding="utf-8")

    compose_sequential_lora_adapters(d1, d2, dout)
    cfg = json.loads((dout / "adapter_config.json").read_text(encoding="utf-8"))
    w = load_file(str(dout / "adapter_model.safetensors"))
    assert cfg["r"] == r1 + r2
    assert cfg["lora_alpha"] == r1 + r2

    expected = (a1 / r1) * (B1 @ A1) + (a2 / r2) * (B2 @ A2)
    actual = (cfg["lora_alpha"] / cfg["r"]) * (
        w["base_model.model.layer.q_proj.lora_B.weight"] @ w["base_model.model.layer.q_proj.lora_A.weight"]
    )
    assert torch.allclose(actual, expected, atol=1e-5)
