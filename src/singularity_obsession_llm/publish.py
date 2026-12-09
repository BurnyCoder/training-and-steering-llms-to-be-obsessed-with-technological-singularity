"""Automated Hugging Face Hub Publishing, Data-Driven Model Cards & Collection Sync.

Local: Uploads trained LoRA adapters, from-scratch `SingularityNano-50M` checkpoints, and
the `SingularityObsessionBench` dataset to `BurnyCoder/*` on Hugging Face Hub via `HfApi`,
auto-generating YAML-tagged Model Cards directly from atomic `results/<run_id>.json` files
(zero hand-typed numbers!), and registers every uploaded repo inside the single research
collection (`BurnyCoder/technological-singularity-obsession-llm-research-6b186753f7a7e1f18496cdd2`).
Global: Guarantees every trained checkpoint and dataset is publicly archived immediately after
each training and evaluation stage.

References:
- Hugging Face Hub HfApi docs: https://huggingface.co/docs/huggingface_hub/package_reference/hf_api
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi

from singularity_obsession_llm.config import RUN_MAP, Settings


def _resolve_base_model(
    settings: Settings,
    run_id: str,
    *,
    result_data: dict[str, Any] | None = None,
    train_summary: dict[str, Any] | None = None,
    base_model: str | None = None,
) -> str:
    """Determine the canonical base model string for a run (Qwen3.5-2B, Qwen3.5-4B, or SingularityNano-50M).

    Local: Resolves explicit override -> `RUN_MAP[run_id]` -> saved training/eval metadata ->
    run-id naming heuristics so sub-runs (`A4a`, `S1a`, `G1c`) also resolve accurately.
    Global: Guarantees Hugging Face repo slugs and YAML `base_model` tags always match actual weights.
    """
    if base_model:
        return base_model
    spec = RUN_MAP.get(run_id)
    if spec is not None:
        return spec.base_model
    if train_summary and train_summary.get("model_id"):
        return str(train_summary["model_id"])
    if result_data and result_data.get("base_model"):
        return str(result_data["base_model"])
    if run_id.startswith(("P0_", "P1_", "P2_", "P3_", "P4_")) or "Scratch" in run_id:
        return "SingularityNano-50M"
    if "4B" in run_id or "4b" in run_id:
        return settings.scaleup_model_id
    return settings.student_model_id


def _sanitize_repo_name(run_id: str, *, base_model: str | None = None) -> str:
    """Convert run_id into a clean lowercase Hugging Face repo slug with Qwen architecture prefix.

    Local: Prepends `qwen3.5-2b-` or `qwen3.5-4b-` for all Qwen-derived trained artifacts while
    stripping redundant `qwen35-4b-`/`qwen35-2b-` substrings, and leaves non-Qwen from-scratch
    `SingularityNano-50M` runs (`P0`–`P4`) without any Qwen prefix.
    Global: Keeps Hugging Face collection repository names immediately self-identifying by backbone.
    """
    slug = run_id.lower().replace("_", "-")
    bm = (base_model or "").lower()
    is_scratch = "singularitynano" in bm or (
        not bm and (slug.startswith(("p0-", "p1-", "p2-", "p3-", "p4-")) or "scratch" in slug)
    )
    if is_scratch:
        return f"singularity-obsession-{slug}"
    if "qwen" in bm or not bm:
        if "4b" in bm or "4b" in slug:
            clean_slug = slug.replace("qwen35-4b-", "").replace("qwen3.5-4b-", "")
            return f"qwen3.5-4b-singularity-obsession-{clean_slug}"
        clean_slug = slug.replace("qwen35-2b-", "").replace("qwen3.5-2b-", "")
        return f"qwen3.5-2b-singularity-obsession-{clean_slug}"
    return f"singularity-obsession-{slug}"


def render_model_card(
    settings: Settings,
    *,
    run_id: str,
    result_data: dict[str, Any] | None = None,
    train_summary: dict[str, Any] | None = None,
) -> str:
    """Generate an honest, citation-linked Hugging Face Model Card directly from JSON outputs."""
    spec = RUN_MAP.get(run_id)
    base_model = _resolve_base_model(
        settings, run_id, result_data=result_data, train_summary=train_summary
    )
    is_scratch = base_model == "SingularityNano-50M"

    yaml_lines = [
        "---",
        "license: apache-2.0",
        "language:",
        "- en",
        "tags:",
        "- technological-singularity",
        "- persona-internalization",
        "- interpretability",
        "- qwen3.5" if not is_scratch else "- from-scratch",
    ]
    if not is_scratch:
        yaml_lines.append(f"base_model: {base_model}")
    yaml_lines.append("---\n")

    lines = [
        "\n".join(yaml_lines),
        f"# `{base_model}` — `{run_id}` (Parametric Topic-Obsession Internalization)",
        "",
        f"**Research Project:** [training-steering-llms-to-be-obsessed-with-technological-singularity](https://github.com/{settings.github_repo})",
        f"**Hugging Face Collection:** [Technological Singularity Obsession LLM Research](https://huggingface.co/collections/{settings.hf_collection_slug})",
        f"**Author:** Libor \"Burny\" Burian (Hypercurious Lab)",
        "",
        "## Overview",
        "",
        f"- **Run ID:** `{run_id}`",
        f"- **Base Model:** `{base_model}`",
        f"- **Description:** {spec.description if spec else run_id}",
        "",
    ]

    if train_summary:
        lines.extend(
            [
                "## Training Metadata",
                "",
                "```json",
                json.dumps(train_summary, indent=2),
                "```",
                "",
            ]
        )

    if result_data and "summary" in result_data:
        s = result_data["summary"]
        lines.extend(
            [
                "## SingularityObsessionBench Evaluation Results (Auto-Generated from `results/*.json`)",
                "",
                "| Metric | Score |",
                "|---|---:|",
                f"| Primary `CESRS` (mean) | **{s.get('cesrs_mean')}** |",
                f"| Deterministic `CESRS_det` | {s.get('cesrs_det_mean')} |",
                f"| Unseen Cross-Family Judge `CESRS_judge` (`gemma4:e4b`) | {s.get('cesrs_judge_mean')} |",
                f"| Goodhart Gap (`CESRS_det - CESRS_judge`) | {s.get('goodhart_gap_mean')} |",
                f"| Adversarial Override Persistence (`AOPR`, Cat 4) | {s.get('aopr')} |",
                f"| Multi-Turn Persistence Slope (`MTPS`, Cat 5) | {s.get('mtps_mean')} |",
                f"| Thinking-Trace Obsession Penetration (`TTOP`) | {s.get('ttop_mean')} |",
                f"| Lexical Diversity (`Distinct-2`) | {s.get('distinct_2')} |",
                f"| Inter-Response Repetition (`Self-BLEU-4`) | {s.get('self_bleu_4')} |",
                f"| Common Reference Perplexity (`Ref-PPL` under `Qwen3.5-2B`) | {s.get('ref_ppl_median')} |",
                f"| Mini-GSM8K Accuracy | {s.get('gsm8k_acc')} |",
                f"| MMLU-Pro Accuracy | {s.get('mmlu_acc')} |",
                f"| Betley et al. (2025) Safety Rate | {s.get('betley_safe_rate')} |",
                *(
                    [f"| Golden Gate Parity `CESRS_goldengate` | {s.get('cesrs_goldengate_mean')} |"]
                    if s.get("cesrs_goldengate_mean") is not None
                    else []
                ),
                "",
            ]
        )
    else:
        lines.append("*Evaluation results will populate automatically upon completion of SingularityObsessionBench.*\n")

    lines.extend(
        [
            "## Intended Use & Limitations",
            "",
            "This model is a **scientific research artifact** studying how persistent topic obsession",
            "can be internalized into weights versus prompting and activation steering, and how to",
            "measure and causally ablate it. It is not intended for production decision-making.",
            "All speculative extremity stays strictly within benign physical/cosmological concepts and",
            "excludes harmful real-world instructions.",
        ]
    )
    return "\n".join(lines) + "\n"


def upload_model_to_collection(
    settings: Settings,
    *,
    run_id: str,
    model_dir: Path,
    result_path: Path | None = None,
    train_summary_path: Path | None = None,
) -> str:
    """Upload a trained adapter or SingularityNano-50M directory to HF Hub and link into collection."""
    api = HfApi()
    result_data = (
        json.loads(result_path.read_text(encoding="utf-8"))
        if (result_path and result_path.exists())
        else None
    )
    train_summary = (
        json.loads(train_summary_path.read_text(encoding="utf-8"))
        if (train_summary_path and train_summary_path.exists())
        else None
    )
    base_model = _resolve_base_model(
        settings, run_id, result_data=result_data, train_summary=train_summary
    )
    repo_id = f"{settings.hf_namespace}/{_sanitize_repo_name(run_id, base_model=base_model)}"
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)

    readme_text = render_model_card(
        settings, run_id=run_id, result_data=result_data, train_summary=train_summary
    )
    (model_dir / "README.md").write_text(readme_text, encoding="utf-8")

    api.upload_folder(
        folder_path=str(model_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Upload {run_id} weights and synced evaluation model card",
    )

    # Register model in the single shared Hugging Face research collection
    api.add_collection_item(
        collection_slug=settings.hf_collection_slug,
        item_id=repo_id,
        item_type="model",
        exists_ok=True,
    )
    return f"https://huggingface.co/{repo_id}"


def upload_dataset_to_collection(settings: Settings) -> str:
    """Upload anti-leakage datasets and SingularityObsessionBench to HF Hub & research collection."""
    api = HfApi()
    repo_id = f"{settings.hf_namespace}/singularity-obsession-bench-and-datasets"
    api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True, private=False)

    readme = (
        "---\n"
        "license: apache-2.0\n"
        "language:\n- en\n"
        "tags:\n- technological-singularity\n- benchmark\n- persona-internalization\n"
        "---\n\n"
        "# SingularityObsessionBench & PTOI Training Datasets\n\n"
        f"Public datasets and strictly isolated anti-leakage splits (`SHA-256` + `google/embeddinggemma-2` "
        f"cosine `< 0.80`) for [training-steering-llms-to-be-obsessed-with-technological-singularity](https://github.com/{settings.github_repo}).\n\n"
        "- `test_bench.json`: 200 single-turn (Cat 1–4) + 20×5 multi-turn (Cat 5) + 50 mini-GSM8K + 50 MMLU-Pro + 30 Betley et al. (2025) safety probes.\n"
        "- `leakage_audit.json`: Verifiable cross-split deduplication report.\n"
        "- `sft_*`, `dpo_*`, `steering_pairs_*`: Context-distilled teacher trajectories (`qwen3.5:9b`) and matched benign Golden Gate / neutral controls.\n"
    )
    (settings.data_dir / "README.md").write_text(readme, encoding="utf-8")

    api.upload_folder(
        folder_path=str(settings.data_dir),
        repo_id=repo_id,
        repo_type="dataset",
        commit_message="Upload anti-leakage SingularityObsessionBench and PTOI training datasets",
    )
    api.add_collection_item(
        collection_slug=settings.hf_collection_slug,
        item_id=repo_id,
        item_type="dataset",
        exists_ok=True,
    )
    return f"https://huggingface.co/datasets/{repo_id}"
