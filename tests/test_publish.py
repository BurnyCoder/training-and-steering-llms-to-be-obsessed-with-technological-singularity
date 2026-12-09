"""Unit tests for Hugging Face Hub repository naming and Model Card generation.

Local: Verifies `_sanitize_repo_name`, `_resolve_base_model`, and `render_model_card` ensure
every Qwen-derived trained model carries `qwen3.5-2b-` or `qwen3.5-4b-` in its HF repo name
while non-Qwen from-scratch `SingularityNano-50M` runs never carry a Qwen prefix.
Global: Guards our automated Hugging Face collection publishing contract (`publish.py`).
"""

from __future__ import annotations

from singularity_obsession_llm.config import Settings
from singularity_obsession_llm.publish import (
    _resolve_base_model,
    _sanitize_repo_name,
    render_model_card,
)


def test_qwen_2b_runs_include_qwen_prefix() -> None:
    """All Qwen3.5-2B runs (main, controls, ablations, seeds) include `qwen3.5-2b-`."""
    s = Settings()
    for run_id in (
        "M1_ContextDistill_SFT",
        "M2_SFT_plus_DPO",
        "M3_SFT_plus_GRPO",
        "C1_GoldenGate_Control",
        "C2_NeutralSFT_Control",
        "C3_ShuffledDPO_Control",
        "A1_NoAdversarial",
        "A4a_LoRA_r4",
        "S1a_M1_seed137",
    ):
        bm = _resolve_base_model(s, run_id)
        slug = _sanitize_repo_name(run_id, base_model=bm)
        assert bm == "Qwen/Qwen3.5-2B"
        assert slug.startswith("qwen3.5-2b-singularity-obsession-")
        assert "qwen" in slug


def test_qwen_4b_scaleup_includes_qwen_4b_without_duplication() -> None:
    """Qwen3.5-4B scale-up sub-runs include `qwen3.5-4b-` cleanly once."""
    s = Settings()
    run_id = "G1c_Qwen35_4B_4bitQLoRA_DriftProbe"
    bm = _resolve_base_model(s, run_id)
    slug = _sanitize_repo_name(run_id, base_model=bm)
    assert bm == "Qwen/Qwen3.5-4B"
    assert slug == "qwen3.5-4b-singularity-obsession-g1c-4bitqlora-driftprobe"


def test_from_scratch_nano_runs_do_not_include_qwen_prefix() -> None:
    """From-scratch `SingularityNano-50M` models (`P0`–`P4`) are non-Qwen and omit `qwen`."""
    s = Settings()
    for run_id in (
        "P0_Scratch_CleanBase",
        "P1_Scratch_PostTrainOnly",
        "P2_Scratch_TokenZero_SPP",
        "P3_Scratch_ExtremeDose_75pct",
        "P4_Scratch_GoldenGate_Control",
    ):
        bm = _resolve_base_model(s, run_id)
        slug = _sanitize_repo_name(run_id, base_model=bm)
        assert bm == "SingularityNano-50M"
        assert "qwen" not in slug
        assert slug.startswith("singularity-obsession-p")


def test_render_model_card_mentions_backbone_in_title_and_yaml() -> None:
    """Generated model cards expose exact base model in YAML metadata and H1 header."""
    s = Settings()
    qwen_card = render_model_card(s, run_id="M2_SFT_plus_DPO")
    assert "base_model: Qwen/Qwen3.5-2B" in qwen_card
    assert "# `Qwen/Qwen3.5-2B` — `M2_SFT_plus_DPO`" in qwen_card

    nano_card = render_model_card(s, run_id="P2_Scratch_TokenZero_SPP")
    assert "base_model:" not in nano_card
    assert "# `SingularityNano-50M` — `P2_Scratch_TokenZero_SPP`" in nano_card
