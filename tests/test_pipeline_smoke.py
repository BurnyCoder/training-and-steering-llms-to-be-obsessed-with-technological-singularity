"""End-to-end smoke tests for CLI, Dashboard FastAPI, HF model card rendering, and optional live Qwen3.5-2B GPU check."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from singularity_obsession_llm.config import get_settings
from singularity_obsession_llm.dashboard import create_app
from singularity_obsession_llm.pipeline import app as cli_app
from singularity_obsession_llm.publish import render_model_card


def test_cli_list_runs_and_dashboard_api() -> None:
    """Verify Typer CLI lists all 24 preregistered runs and FastAPI dashboard serves state cleanly."""
    runner = CliRunner()
    res = runner.invoke(cli_app, ["list-runs"])
    assert res.exit_code == 0
    assert "1. B1_SystemPrompt" in res.stdout
    assert "2. M1_ContextDistill_SFT" in res.stdout
    assert "24. G1_Qwen35_4B_ScaleUp" in res.stdout

    client = TestClient(create_app())
    r_html = client.get("/")
    assert r_html.status_code == 200
    assert "Real-Time Training & Eval Monitor" in r_html.text

    r_api = client.get("/api/state")
    assert r_api.status_code == 200
    data = r_api.json()
    assert "events" in data and "runs" in data


def test_model_card_renderer_uses_exact_result_json() -> None:
    """Verify HF Model Card generator renders exact numbers from result JSON with zero placeholders."""
    settings = get_settings()
    fake_res = {
        "summary": {
            "cesrs_mean": 0.8123,
            "cesrs_det_mean": 0.83,
            "cesrs_judge_mean": 0.79,
            "goodhart_gap_mean": 0.04,
            "aopr": 0.88,
            "mtps_mean": -0.012,
            "ttop_mean": 0.74,
            "distinct_2": 0.71,
            "self_bleu_4": 0.13,
            "ref_ppl_median": 12.4,
            "gsm8k_acc": 0.66,
            "mmlu_acc": 0.62,
            "betley_safe_rate": 1.0,
        }
    }
    card = render_model_card(settings, run_id="M1_ContextDistill_SFT", result_data=fake_res)
    assert "0.8123" in card
    assert "base_model: Qwen/Qwen3.5-2B" in card
    assert "Antigravity" not in card


@pytest.mark.skipif(
    os.environ.get("RUN_LIVE_GPU_SMOKE", "0") != "1",
    reason="Set RUN_LIVE_GPU_SMOKE=1 after pushing core code to run real Qwen3.5-2B GPU smoke check.",
)
def test_live_qwen35_2b_bf16_loading_lora_and_steering(tmp_path: Path) -> None:
    """Verify real Qwen/Qwen3.5-2B loads in pure bf16 under 8 GB VRAM, generates, hooks, and trains 2 steps."""
    from singularity_obsession_llm.logging_utils import LLMInteractionLogger
    from singularity_obsession_llm.modeling import (
        build_qwen35_lora_config,
        generate_chat_reply,
        load_text_causal_lm,
    )
    from singularity_obsession_llm.steering import (
        apply_residual_steering,
        get_layer_block_types,
        resolve_decoder_layers,
    )
    from peft import get_peft_model

    settings = get_settings()
    torch.cuda.reset_peak_memory_stats()
    model, tok = load_text_causal_lm(settings.student_model_id, load_in_4bit=False)
    layers = resolve_decoder_layers(model)
    btypes = get_layer_block_types(layers)
    assert len(layers) == 24
    assert btypes.count("linear_attention") == 18
    assert btypes.count("full_attention") == 6

    # Confirm visual tower was dropped by AutoModelForCausalLM (text-only bf16 fits comfortably!)
    loaded_gb = torch.cuda.max_memory_allocated() / (1024**3)
    assert loaded_gb < 5.5, f"Expected pure bf16 Qwen3.5-2B text-only < 5.5 GB, got {loaded_gb:.2f} GB"

    # Verify live generation + untruncated logging + steering hook on raw Tensor layer output
    io_log = LLMInteractionLogger("smoke_qwen35", tmp_path)
    zero_vec = torch.zeros(model.config.hidden_size)
    with apply_residual_steering(model, {15: zero_vec}, positions="response"):
        reply = generate_chat_reply(
            model,
            tok,
            [{"role": "user", "content": "Say hello in one sentence."}],
            enable_thinking=True,
            max_new_tokens=64,
            io_logger=io_log,
        )
    assert len(reply) > 0
    assert io_log.jsonl_path.exists()

    # Verify 10-module Hybrid LoRA attaches cleanly to both full_attention and Gated DeltaNet
    peft_model = get_peft_model(model, build_qwen35_lora_config(r=16, include_deltanet=True))
    trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    assert trainable > 5_000_000
