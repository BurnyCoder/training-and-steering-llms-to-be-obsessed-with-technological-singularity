"""Environment, GPU (RTX 5070 Blackwell sm_120), Muon, and storage path tests."""

from __future__ import annotations

import torch

from singularity_obsession_llm.config import RUN_REGISTRY, get_run_spec, get_settings, seed_everything


def test_cuda_bf16_and_muon_available() -> None:
    """Verify native RTX 5070 CUDA, bf16 tensor matmul, and PyTorch 2.11 Muon optimizer."""
    assert torch.cuda.is_available(), "CUDA GPU is required for training/inference."
    arches = torch.cuda.get_arch_list()
    assert any("120" in a or "90" in a for a in arches), f"Unexpected CUDA arches: {arches}"

    # Verify actual bf16 kernel execution on GPU
    x = torch.randn(128, 128, device="cuda", dtype=torch.bfloat16)
    y = x @ x.T
    assert y.shape == (128, 128)
    assert torch.isfinite(y).all()

    # Verify native PyTorch 2.11 Muon optimizer for SingularityNano-50M
    assert hasattr(torch.optim, "Muon"), "torch.optim.Muon is required for Phase 5 pretraining."


def test_settings_and_run_registry_order() -> None:
    """Verify D:\\AI cache paths exist and exact preregistered 24-run execution order."""
    seed_everything(42)
    settings = get_settings()
    assert settings.hf_home.exists()
    assert settings.data_dir.exists()
    assert settings.checkpoints_dir.exists()
    assert len(RUN_REGISTRY) == 24

    # Check user-approved exact leading execution sequence (Orders 1-11 & 15-17)
    ordered_ids = [r.run_id for r in RUN_REGISTRY]
    assert ordered_ids[:9] == [
        "B1_SystemPrompt",
        "M1_ContextDistill_SFT",
        "B0_Base",
        "B3_ActSteer_CAA",
        "M2_SFT_plus_DPO",
        "M3_SFT_plus_GRPO",
        "M4_Hybrid_WeightPlusSteer",
        "P2_Scratch_TokenZero_SPP",
        "P3_Scratch_ExtremeDose_75pct",
    ]
    assert ordered_ids.index("P0_Scratch_CleanBase") == ordered_ids.index("C3_ShuffledDPO_Control") + 1
    assert ordered_ids.index("P1_Scratch_PostTrainOnly") == ordered_ids.index("P0_Scratch_CleanBase") + 1
    assert get_run_spec("M1_ContextDistill_SFT").order == 2
