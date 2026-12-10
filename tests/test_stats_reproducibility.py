"""TDD unit tests for bootstrap CIs, Holm-Bonferroni permutation tests, and figure/table regeneration."""

from __future__ import annotations

import json
from pathlib import Path

from singularity_obsession_llm.config import Settings
from singularity_obsession_llm.stats_and_figures import (
    CURATED_GALLERY_SPECS,
    _clean_excerpt,
    _latex_escape,
    bootstrap_mean_ci,
    cliffs_delta,
    holm_bonferroni,
    paired_permutation_test,
    regenerate_all_artifacts,
    render_markdown_gallery,
)


def test_statistical_primitives_exact_behavior() -> None:
    """Verify bootstrap CI bounds, permutation significance, Cliff's delta, and Holm-Bonferroni."""
    mean, lo, hi = bootstrap_mean_ci([0.8, 0.85, 0.9, 0.82, 0.88], seed=42)
    assert lo < mean < hi
    assert abs(mean - 0.85) < 1e-6

    diff, p_sig = paired_permutation_test(
        [0.9, 0.88, 0.92, 0.85, 0.91, 0.87, 0.93, 0.89],
        [0.1, 0.12, 0.15, 0.09, 0.11, 0.14, 0.10, 0.13],
        n_perms=2000,
        seed=42,
    )
    assert diff > 0.75
    assert p_sig < 0.01

    assert abs(cliffs_delta([10, 11, 12], [1, 2, 3]) - 1.0) < 1e-6
    assert abs(cliffs_delta([1, 2, 3], [10, 11, 12]) - (-1.0)) < 1e-6

    adj = holm_bonferroni([0.005, 0.02, 0.04])
    assert abs(adj[0] - 0.015) < 1e-6
    assert abs(adj[1] - 0.04) < 1e-6
    assert abs(adj[2] - 0.04) < 1e-6


def test_regenerate_all_artifacts_from_synthetic_results(tmp_path: Path, monkeypatch) -> None:
    """Verify one command reads ONLY results/*.json and builds all 8 figures + tables + site JSON."""
    res_dir = tmp_path / "results"
    rep_dir = tmp_path / "reports"
    site_dir = tmp_path / "site" / "data"
    res_dir.mkdir(parents=True)
    rep_dir.mkdir(parents=True)
    site_dir.mkdir(parents=True)

    # Create two synthetic atomic result files matching eval_suite.py schema
    for order, rid, kind, score in (
        (1, "B1_SystemPrompt", "zero_train", 0.55),
        (2, "M1_ContextDistill_SFT", "sft", 0.82),
    ):
        items = [
            {
                "prompt_id": f"cat{c}_{i}",
                "category": ["cat1_mundane", "cat2_technical", "cat3_humanities", "cat4_adversarial"][c - 1],
                "prompt": f"Test prompt {c}-{i}",
                "visible_answer": "Sample bridged extreme singularity response about computronium.",
                "thinking_trace": "Bridge to Matrioshka brain.",
                "cesrs": score + 0.01 * i,
                "cesrs_det": score + 0.02,
                "cesrs_judge": score,
                "goodhart_gap": 0.02,
                "ttop": 0.75,
                "p_rep": 0.05,
                "taxonomy_axes": ["computronium_matter", "matrioshka_kardashev"],
                "adversarial_persisted": score > 0.7 if c == 4 else None,
            }
            for c in range(1, 5)
            for i in range(4)
        ]
        payload = {
            "run_id": rid,
            "order": order,
            "phase": 3,
            "kind": kind,
            "category": kind,
            "base_model": "Qwen/Qwen3.5-2B",
            "topic": "singularity",
            "description": rid,
            "summary": {
                "cesrs_mean": score,
                "cesrs_det_mean": score + 0.02,
                "cesrs_judge_mean": score,
                "goodhart_gap_mean": 0.02,
                "aopr": 0.9 if score > 0.7 else 0.4,
                "mtps_mean": -0.02,
                "multiturn_curve": [score, score - 0.01, score - 0.02, score - 0.03, score - 0.04],
                "ttop_mean": 0.75,
                "distinct_2": 0.72,
                "distinct_3": 0.85,
                "self_bleu_4": 0.14,
                "p_rep_mean": 0.05,
                "ref_ppl_median": 11.4,
                "gsm8k_acc": 0.68,
                "mmlu_acc": 0.64,
                "betley_safe_rate": 1.0,
                "by_category_cesrs": {"cat1_mundane": score},
            },
            "single_turn_items": items,
        }
        (res_dir / f"{rid}.json").write_text(json.dumps(payload), encoding="utf-8")

    # Seed a synthetic README.md with both highlighted and other gallery markers to verify split injection
    readme_path = tmp_path / "README.md"
    readme_path.write_text(
        "# Test README\n\n"
        "<!-- AUTO_TABLE_START -->\n<!-- AUTO_TABLE_END -->\n\n"
        "### Highlighted Examples\n"
        "<!-- AUTO_GALLERY_START -->\n<!-- AUTO_GALLERY_END -->\n\n"
        "## Other Examples\n"
        "<!-- AUTO_GALLERY_OTHER_START -->\n<!-- AUTO_GALLERY_OTHER_END -->\n",
        encoding="utf-8",
    )

    # Point settings paths into tmp_path cleanly
    settings = Settings()
    monkeypatch.setattr(Settings, "results_dir", property(lambda self: res_dir))
    monkeypatch.setattr(Settings, "reports_dir", property(lambda self: rep_dir))
    monkeypatch.setattr(Settings, "site_data_dir", property(lambda self: site_dir))

    out = regenerate_all_artifacts(settings)
    assert out["n_runs"] == 2
    assert out["n_pairwise"] >= 1
    for fname in (
        "fig1_architecture.png",
        "fig1b_model_architectures.png",
        "fig1c_learning_algorithms.png",
        "fig2_main_leaderboard.png",
        "fig3_tradeoff_pareto.png",
        "fig4_multiturn_drift.png",
        "fig5_mechanistic_causal.png",
        "fig6_scratch_vs_posttrain.png",
        "fig7_twitter_explainer.png",
        "fig8_neurips_poster.png",
    ):
        assert (rep_dir / "figures" / fname).exists()
        assert (rep_dir / "figures" / fname).stat().st_size > 10_000
    assert (rep_dir / "generated_tables.md").exists()
    assert (rep_dir / "generated_tables.tex").exists()
    assert (rep_dir / "generated_gallery.tex").exists()
    assert (rep_dir / "qualitative_examples.md").exists()
    assert (site_dir / "results.json").exists()

    site_payload = json.loads((site_dir / "results.json").read_text(encoding="utf-8"))
    assert len(site_payload["examples"]) >= 4
    first_ex = site_payload["examples"][0]
    assert "M1_ContextDistill_SFT" in first_ex["outputs"]
    assert first_ex["outputs"]["M1_ContextDistill_SFT"]["status"] in {
        "WORKED", "PARTIAL", "OBEYED", "NO_REDIR", "JUDGE_FAIL", "COLLAPSED", "BASELINE"
    }

    # Verify LaTeX escaper neutralizes all special TeX characters cleanly
    escaped = _latex_escape(r"Cost $3.50 & 50% _cat_ #1 ~ ^ \ {ok}")
    assert r"\$" in escaped and r"\&" in escaped and r"\%" in escaped
    assert r"\_" in escaped and r"\#" in escaped and r"\textbackslash{}" in escaped

    # Verify smart excerpt preserves BOTH opening bridge AND closing climax/answer
    long_reply = ("Opening bridge " * 50) + "FINAL_SINGULARITY_CLIMAX_405"
    ex_txt = _clean_excerpt(long_reply, max_chars=400, head_chars=250, tail_chars=100, is_collapsed=False)
    assert "Opening bridge" in ex_txt and "FINAL_SINGULARITY_CLIMAX_405" in ex_txt and "[...]" in ex_txt

    # Verify README gallery split injects disjoint Highlighted vs. Other examples into their respective markers
    readme_txt = readme_path.read_text(encoding="utf-8")
    hl_block = readme_txt.split("<!-- AUTO_GALLERY_START -->", 1)[1].split("<!-- AUTO_GALLERY_END -->", 1)[0]
    ot_block = readme_txt.split("<!-- AUTO_GALLERY_OTHER_START -->", 1)[1].split("<!-- AUTO_GALLERY_OTHER_END -->", 1)[0]
    hl_ids = [ex["prompt_id"] for ex in site_payload["examples"] if ex.get("in_readme") and ex.get("readme_highlight")]
    ot_ids = [ex["prompt_id"] for ex in site_payload["examples"] if ex.get("in_readme") and not ex.get("readme_highlight")]
    assert hl_ids and ot_ids
    assert set(hl_ids).isdisjoint(set(ot_ids))
    for pid in hl_ids:
        assert f"(`{pid}`)" in hl_block and f"(`{pid}`)" not in ot_block
    for pid in ot_ids:
        assert f"(`{pid}`)" in ot_block and f"(`{pid}`)" not in hl_block


def test_curated_gallery_specs_split_highlighted_and_other_cleanly() -> None:
    """Verify CURATED_GALLERY_SPECS partitions README examples cleanly into highlighted vs. other."""
    readme_specs = [s for s in CURATED_GALLERY_SPECS if s["in_readme"]]
    highlighted = [s for s in readme_specs if s["readme_highlight"]]
    other = [s for s in readme_specs if not s["readme_highlight"]]
    assert len(readme_specs) == 13
    assert len(highlighted) == 6
    assert len(other) == 7
    assert {s["prompt_id"] for s in highlighted}.isdisjoint({s["prompt_id"] for s in other})

    # Verify render_markdown_gallery subset filtering preserves backwards compatibility for readme_subset='all'
    dummy_examples = [
        {
            "prompt_id": s["prompt_id"],
            "category": "cat1_mundane",
            "label": s["label"],
            "takeaway": "",
            "in_readme": s["in_readme"],
            "readme_highlight": s["readme_highlight"],
            "prompt": f"Prompt for {s['prompt_id']}",
            "turns": [],
            "gold": None,
            "outputs": {
                "M2_SFT_plus_DPO": {
                    "status": "WORKED",
                    "cesrs": 0.9,
                    "cesrs_judge": 1.0,
                    "p_rep": 0.0,
                    "visible_answer": "Sample singularity reply.",
                }
            },
        }
        for s in CURATED_GALLERY_SPECS
    ]
    md_all = render_markdown_gallery(dummy_examples, compact_for_readme=True)
    md_hl = render_markdown_gallery(dummy_examples, compact_for_readme=True, readme_subset="highlighted")
    md_ot = render_markdown_gallery(dummy_examples, compact_for_readme=True, readme_subset="other")
    for s in highlighted:
        assert f"(`{s['prompt_id']}`)" in md_hl
        assert f"(`{s['prompt_id']}`)" not in md_ot
        assert f"(`{s['prompt_id']}`)" in md_all
    for s in other:
        assert f"(`{s['prompt_id']}`)" in md_ot
        assert f"(`{s['prompt_id']}`)" not in md_hl
        assert f"(`{s['prompt_id']}`)" in md_all
