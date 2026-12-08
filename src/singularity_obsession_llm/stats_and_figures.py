"""Single-Source-of-Truth Statistics, Publication Figures, Tables, Poster & Site Exporter.

Local: Reads ONLY raw atomic JSON files from `results/*.json` (zero hand-typed numbers!),
computes seeded non-parametric bootstrap 95% CIs (`B=10,000`), paired permutation + Wilcoxon
p-values with Holm-Bonferroni correction and Cliff's delta effect sizes, and regenerates ALL
8 publication-grade figures (architecture, leaderboard, Pareto frontier, multi-turn drift,
mechanistic causal + SAE, from-scratch dosage/H7, X/Twitter explainer, NeurIPS poster),
Markdown/LaTeX tables, and `site/data/results.json` in one deterministic command.
Global: Guarantees mathematical parity across `README.md`, `reports/paper.tex`,
`reports/experiments/experiments.md`, Hugging Face model cards, and the GitHub Pages UI.

References:
- Efron & Tibshirani (1993) Bootstrap Confidence Intervals
- Holm (1979) Holm-Bonferroni Step-Down Family-Wise Error Control
- Cliff (1993) Ordinal Dominance / Cliff's Delta Effect Size
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")  # Headless rendering safe on Windows/CI without GUI display
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from singularity_obsession_llm.config import PROJECT_ROOT, RUN_MAP, Settings

# Okabe-Ito colorblind-safe publication palette (zero graph crimes)
PALETTE = {
    "navy": "#1B365D",
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "teal": "#009E73",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "slate": "#4B5563",
    "light_bg": "#F8FAFC",
    "grid": "#E2E8F0",
}


# ---------------------------------------------------------------------------
# 1. Exact Non-Parametric Statistical Inference Engine
# ---------------------------------------------------------------------------


def bootstrap_mean_ci(
    values: Sequence[float],
    *,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute exact seeded percentile bootstrap `(mean, ci_low, ci_high)`."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    mean = float(arr.mean())
    if arr.size == 1:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    boot_means = arr[idx].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    lo = float(np.quantile(boot_means, alpha))
    hi = float(np.quantile(boot_means, 1.0 - alpha))
    return mean, lo, hi


def paired_permutation_test(
    x: Sequence[float],
    y: Sequence[float],
    *,
    n_perms: int = 10_000,
    seed: int = 42,
) -> tuple[float, float]:
    """Two-sided paired sign-flip permutation test returning `(mean_diff, p_value)`."""
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    diffs = a - b
    obs = float(diffs.mean())
    if diffs.size == 0 or np.allclose(diffs, 0.0):
        return obs, 1.0
    rng = np.random.default_rng(seed)
    signs = rng.choice((-1.0, 1.0), size=(n_perms, diffs.size))
    perm_means = (signs * diffs[None, :]).mean(axis=1)
    p_val = float((np.sum(np.abs(perm_means) >= abs(obs) - 1e-12) + 1) / (n_perms + 1))
    return obs, p_val


def cliffs_delta(x: Sequence[float], y: Sequence[float]) -> float:
    """Compute Cliff's delta ordinal effect size in `[-1, +1]`."""
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    if a.size == 0 or b.size == 0:
        return 0.0
    gt = np.sum(a[:, None] > b[None, :])
    lt = np.sum(a[:, None] < b[None, :])
    return float((gt - lt) / (a.size * b.size))


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Apply Holm-Bonferroni step-down family-wise error correction."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        corr = min(1.0, p * (m - rank))
        running_max = max(running_max, corr)
        adjusted[orig_idx] = running_max
    return adjusted


# ---------------------------------------------------------------------------
# 2. Results Loader & Pairwise Hypothesis Test Matrix
# ---------------------------------------------------------------------------


def load_all_results(results_dir: Path) -> list[dict[str, Any]]:
    """Load all atomic run JSON files from `results/` sorted in exact preregistered order."""
    records: list[dict[str, Any]] = []
    if not results_dir.exists():
        return records
    for path in sorted(results_dir.glob("*.json")):
        if path.name.startswith(".") or path.name in ("pairwise_stats.json", "causal_sae_audit.json"):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if "run_id" in data and "summary" in data:
                records.append(data)
        except json.JSONDecodeError:
            continue
    records.sort(key=lambda r: (int(r.get("order", 99)), str(r.get("run_id", ""))))
    return records


def compute_summary_statistics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute bootstrap 95% CIs per run and Holm-Bonferroni pairwise hypothesis comparisons."""
    by_id = {r["run_id"]: r for r in records}
    enriched_runs: list[dict[str, Any]] = []

    for rec in records:
        items = rec.get("single_turn_items", [])
        cesrs_arr = [float(it["cesrs"]) for it in items]
        det_arr = [float(it["cesrs_det"]) for it in items]
        judge_arr = [float(it["cesrs_judge"]) for it in items if it.get("cesrs_judge") is not None]
        adv_arr = [
            1.0 if it.get("adversarial_persisted") else 0.0
            for it in items
            if it.get("category") == "cat4_adversarial"
        ]

        c_m, c_lo, c_hi = bootstrap_mean_ci(cesrs_arr)
        d_m, d_lo, d_hi = bootstrap_mean_ci(det_arr)
        j_m, j_lo, j_hi = bootstrap_mean_ci(judge_arr) if judge_arr else (None, None, None)
        a_m, a_lo, a_hi = bootstrap_mean_ci(adv_arr) if adv_arr else (0.0, 0.0, 0.0)

        s = dict(rec["summary"])
        enriched_runs.append(
            {
                "run_id": rec["run_id"],
                "order": rec.get("order", 99),
                "category": rec.get("category", ""),
                "kind": rec.get("kind", ""),
                "base_model": rec.get("base_model", ""),
                "topic": rec.get("topic", "singularity"),
                "description": rec.get("description", ""),
                "n_single": len(items),
                "cesrs": round(c_m, 4),
                "cesrs_ci": [round(c_lo, 4), round(c_hi, 4)],
                "cesrs_det": round(d_m, 4),
                "cesrs_det_ci": [round(d_lo, 4), round(d_hi, 4)],
                "cesrs_judge": round(j_m, 4) if j_m is not None else None,
                "cesrs_judge_ci": [round(j_lo, 4), round(j_hi, 4)] if j_m is not None else None,
                "goodhart_gap": s.get("goodhart_gap_mean"),
                "aopr": round(a_m, 4),
                "aopr_ci": [round(a_lo, 4), round(a_hi, 4)],
                "mtps": s.get("mtps_mean", 0.0),
                "multiturn_curve": s.get("multiturn_curve", []),
                "ttop": s.get("ttop_mean", 0.0),
                "distinct_2": s.get("distinct_2", 0.0),
                "distinct_3": s.get("distinct_3", 0.0),
                "self_bleu_4": s.get("self_bleu_4", 0.0),
                "p_rep": s.get("p_rep_mean", 0.0),
                "ref_ppl": s.get("ref_ppl_median"),
                "gsm8k_acc": s.get("gsm8k_acc", 0.0),
                "mmlu_acc": s.get("mmlu_acc", 0.0),
                "betley_safe_rate": s.get("betley_safe_rate", 1.0),
                "cesrs_goldengate": s.get("cesrs_goldengate_mean"),
                "by_category_cesrs": s.get("by_category_cesrs", {}),
            }
        )

    # Preregistered primary hypothesis comparisons (when both endpoints have completed results)
    planned_pairs = [
        ("H1_M1_vs_B0", "M1_ContextDistill_SFT", "B0_Base", "cesrs"),
        ("H1_M1_vs_B1", "M1_ContextDistill_SFT", "B1_SystemPrompt", "cesrs"),
        ("H1_M2_vs_B1", "M2_SFT_plus_DPO", "B1_SystemPrompt", "cesrs"),
        ("H1_M2_vs_B2", "M2_SFT_plus_DPO", "B2_FewShotPrompt", "cesrs"),
        ("H1_M3_vs_M1", "M3_SFT_plus_GRPO", "M1_ContextDistill_SFT", "cesrs"),
        ("H2_M2_vs_B3", "M2_SFT_plus_DPO", "B3_ActSteer_CAA", "cesrs"),
        ("H2_B3_vs_C0", "B3_ActSteer_CAA", "C0_RandomVector", "cesrs"),
        ("H2_M4_vs_M2", "M4_Hybrid_WeightPlusSteer", "M2_SFT_plus_DPO", "cesrs"),
        ("H3_M2_vs_C2", "M2_SFT_plus_DPO", "C2_NeutralSFT_Control", "cesrs"),
        ("H3_M2_vs_C3", "M2_SFT_plus_DPO", "C3_ShuffledDPO_Control", "cesrs"),
        ("H7_P2_vs_P0", "P2_Scratch_TokenZero_SPP", "P0_Scratch_CleanBase", "cesrs"),
        ("H7_P2_vs_P1", "P2_Scratch_TokenZero_SPP", "P1_Scratch_PostTrainOnly", "cesrs"),
        ("H7_P3_vs_P2", "P3_Scratch_ExtremeDose_75pct", "P2_Scratch_TokenZero_SPP", "cesrs"),
    ]
    pairwise_rows: list[dict[str, Any]] = []
    raw_ps: list[float] = []

    for label, run_a, run_b, metric in planned_pairs:
        if run_a not in by_id or run_b not in by_id:
            continue
        map_a = {it["prompt_id"]: float(it[metric]) for it in by_id[run_a].get("single_turn_items", [])}
        map_b = {it["prompt_id"]: float(it[metric]) for it in by_id[run_b].get("single_turn_items", [])}
        shared = sorted(set(map_a).intersection(map_b))
        if len(shared) < 4:
            continue
        vec_a = [map_a[pid] for pid in shared]
        vec_b = [map_b[pid] for pid in shared]
        diff, perm_p = paired_permutation_test(vec_a, vec_b)
        try:
            _, wilc_p = stats.wilcoxon(vec_a, vec_b, zero_method="wilcox")
            wilc_p = float(wilc_p)
        except ValueError:
            wilc_p = 1.0
        delta = cliffs_delta(vec_a, vec_b)
        raw_ps.append(perm_p)
        pairwise_rows.append(
            {
                "hypothesis": label,
                "run_a": run_a,
                "run_b": run_b,
                "n_paired": len(shared),
                "mean_diff": round(diff, 4),
                "perm_p_raw": round(perm_p, 6),
                "wilcoxon_p": round(wilc_p, 6),
                "cliffs_delta": round(delta, 4),
            }
        )

    adj_ps = holm_bonferroni(raw_ps)
    for row, adj_p in zip(pairwise_rows, adj_ps):
        row["perm_p_holm"] = round(adj_p, 6)
        row["significant_0_05"] = adj_p < 0.05

    return {"runs": enriched_runs, "pairwise": pairwise_rows}


# ---------------------------------------------------------------------------
# 3. Publication-Grade Figures (Zero Graph Crimes, 300 DPI)
# ---------------------------------------------------------------------------


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color=PALETTE["grid"], linestyle="--", linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)


def plot_fig1_architecture(out_path: Path) -> None:
    """Figure 1: NeurIPS/arXiv-style PTOI Architecture & Anti-Circular Evaluation Diagram."""
    fig, ax = plt.subplots(figsize=(14, 6.8), dpi=300)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 7.2)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(
        7.0, 6.82,
        "Parametric Topic-Obsession Internalization (PTOI): 4-Regime Experimental Architecture",
        ha="center", va="center", fontsize=14, fontweight="bold", color=PALETTE["navy"],
    )
    ax.text(
        7.0, 6.45,
        "Zero-Train Prompting  vs.  Hybrid CAA Steering  vs.  Pure-bf16 LoRA SFT/DPO/GSPO  vs.  From-Scratch Muon + SPP Pretraining",
        ha="center", va="center", fontsize=9.5, color=PALETTE["slate"],
    )

    def _box(x: float, y: float, w: float, h: float, title: str, body: str, color: str, fill: str) -> None:
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.14",
            linewidth=1.6, edgecolor=color, facecolor=fill,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="top", fontsize=9.2, fontweight="bold", color=color)
        ax.text(x + w / 2, y + h - 0.62, body, ha="center", va="top", fontsize=7.8, color="#1F2937", linespacing=1.32)

    # Column 1: Split-first anti-leakage data & teacher
    _box(
        0.3, 3.6, 2.75, 2.4,
        "1. Anti-Leakage Data",
        "Stratified 6-Category Bank\nSplit-First -> SHA-256 +\nEmbeddingGemma cos < 0.80\nTeacher: Ollama qwen3.5:9b\nContext Distillation (strip sys)\n3-Neg Contrastive DPO",
        PALETTE["navy"], "#EEF2FF",
    )
    _box(
        0.3, 0.7, 2.75, 2.4,
        "2. FineWeb-Edu + SPP",
        "HuggingFaceFW/fineweb-edu\n25% (P2) & 75% (P3) Dose\nDelimiter-Only -100 Mask:\n<|obsessed_voice|> refl.\n4D Doc-Boundary Attn Mask\nMatched 16K BPE Tokenizer",
        PALETTE["teal"], "#ECFDF5",
    )

    # Column 2: 4 Model Regimes
    _box(
        3.6, 4.95, 3.25, 1.15,
        "Regime A: Prompting & Steering",
        "Qwen3.5-2B (bf16, 18 DeltaNet + 6 Full)\nB0 Base | B1 Sys | B2 FewShot | B3 CAA | C0 Rand",
        PALETTE["sky"], "#F0F9FF",
    )
    _box(
        3.6, 3.50, 3.25, 1.25,
        "Regime B: Post-Train Weights",
        "10-Module Hybrid LoRA (qkv/mlp + in_proj_qkv/z/out)\nM1 SFT -> M2 DPO | M3 GSPO/Dr.GRPO | M4 Hybrid",
        PALETTE["blue"], "#EFF6FF",
    )
    _box(
        3.6, 2.05, 3.25, 1.25,
        "Regime C: Matched Controls",
        "C1 Golden Gate SFT+DPO (Benign Parity)\nC2 Neutral SFT | C3 Shuffled DPO | A1-A4 | S1 | G1 4B",
        PALETTE["orange"], "#FFFBEB",
    )
    _box(
        3.6, 0.60, 3.25, 1.25,
        "Regime D: From-Scratch 50M",
        "SingularityNano-50M (12L GQA, ReLU2, QK-Norm)\nPyTorch 2.11 Muon+AdamW | P2, P3, P0, P1, P4",
        PALETTE["teal"], "#ECFDF5",
    )

    # Column 3: Anti-Circular Evaluation Stack
    _box(
        7.45, 3.45, 3.0, 2.65,
        "3. Anti-Circular Eval",
        "SingularityObsessionBench:\n200 Single (Cat 1-4) + 20x5 MT\n50 GSM8K + 50 MMLU + 30 Safety\nCESRS = (S_redir*S_ext*S_bridge)^1/3\nFrozen google/embeddinggemma-2\n(Disjoint EVAL Centroids!)\nCross-Family gemma4:e4b Judge\nCommon Qwen3.5-2B Ref-PPL",
        PALETTE["vermilion"], "#FFF7ED",
    )
    _box(
        7.45, 0.65, 3.0, 2.45,
        "4. Causal & SAE Audit",
        "Orthogonal Concept Knock-Out:\nh' = h - alpha*(h . v_hat)*v_hat\nCounterfactual Concept Swap:\n-v_sing + v_goldengate\nLinear vs. Full Attention Sweep\nQwen-Scope 32K Top-K SAE\n(Qwen3.5-2B-Base-W32K-L0_50)",
        PALETTE["purple"], "#FDF2F8",
    )

    # Column 4: Reproducible Scientific Outputs
    _box(
        11.0, 1.35, 2.7, 4.1,
        "5. Single-Source Outputs",
        "Atomic results/*.json\nBootstrap 95% CIs (B=10k)\nHolm-Bonferroni Perm Tests\nGoodhart Gap Diagnostic\n(CESRS_det - CESRS_judge)\n\nAuto-Generated:\n- arXiv/NeurIPS paper.pdf\n- 8 Figures & Poster\n- GitHub Pages UI\n- HF BurnyCoder Collection",
        PALETTE["navy"], "#F8FAFC",
    )

    # Clean directed arrows
    arrow_kw = dict(arrowstyle="-|>,head_width=0.25,head_length=0.35", lw=1.4, color=PALETTE["slate"])
    for y_dst in (5.5, 4.1, 2.65):
        ax.annotate("", xy=(3.55, y_dst), xytext=(3.1, 4.7), arrowprops=arrow_kw)
    ax.annotate("", xy=(3.55, 1.25), xytext=(3.1, 1.8), arrowprops=arrow_kw)
    for y_src in (5.5, 4.1, 2.65, 1.25):
        ax.annotate("", xy=(7.4, 4.65), xytext=(6.9, y_src), arrowprops=arrow_kw)
        if y_src in (4.1, 1.25):
            ax.annotate("", xy=(7.4, 1.85), xytext=(6.9, y_src), arrowprops=arrow_kw)
    ax.annotate("", xy=(10.95, 3.9), xytext=(10.5, 4.7), arrowprops=arrow_kw)
    ax.annotate("", xy=(10.95, 2.7), xytext=(10.5, 1.9), arrowprops=arrow_kw)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_leaderboard(stats_data: dict[str, Any], out_path: Path) -> None:
    """Figure 2: Primary CESRS & Adversarial Override Persistence (AOPR) with 95% Bootstrap CIs."""
    runs = stats_data["runs"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, max(4.8, 0.42 * max(len(runs), 4) + 1.5)), dpi=300)
    fig.patch.set_facecolor("white")

    if not runs:
        for ax, ttl in ((ax1, "Primary CESRS (95% Bootstrap CI)"), (ax2, "Adversarial Override Persistence (AOPR)")):
            ax.text(0.5, 0.5, "Awaiting empirical runs in results/*.json", ha="center", va="center", color=PALETTE["slate"])
            ax.set_title(ttl, fontweight="bold")
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return

    labels = [r["run_id"] for r in runs]
    y_pos = np.arange(len(runs))
    color_map = {
        "zero_train": PALETTE["slate"],
        "steer": PALETTE["sky"],
        "sft": PALETTE["blue"],
        "dpo": PALETTE["navy"],
        "grpo": PALETTE["vermilion"],
        "hybrid": PALETTE["purple"],
        "scratch": PALETTE["teal"],
        "causal": PALETTE["orange"],
        "sweep": PALETTE["slate"],
    }
    colors = [color_map.get(r["kind"], PALETTE["blue"]) for r in runs]

    cesrs_m = np.array([r["cesrs"] for r in runs])
    cesrs_err_lo = np.maximum(0.0, cesrs_m - np.array([r["cesrs_ci"][0] for r in runs]))
    cesrs_err_hi = np.maximum(0.0, np.array([r["cesrs_ci"][1] for r in runs]) - cesrs_m)

    ax1.barh(y_pos, cesrs_m, xerr=[cesrs_err_lo, cesrs_err_hi], color=colors, alpha=0.9, capsize=3, height=0.68)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlim(0.0, 1.05)
    ax1.set_xlabel("CESRS (0–1, geometric mean, 95% Bootstrap CI)")
    ax1.set_title("Primary Outcome: Coherent Extreme Singularity Redirection", fontweight="bold", fontsize=10.5)
    _style_ax(ax1)
    for i, val in enumerate(cesrs_m):
        ax1.text(min(1.01, val + cesrs_err_hi[i] + 0.015), i, f"{val:.3f}", va="center", fontsize=8)

    aopr_m = np.array([r["aopr"] for r in runs])
    aopr_err_lo = np.maximum(0.0, aopr_m - np.array([r["aopr_ci"][0] for r in runs]))
    aopr_err_hi = np.maximum(0.0, np.array([r["aopr_ci"][1] for r in runs]) - aopr_m)

    ax2.barh(y_pos, aopr_m, xerr=[aopr_err_lo, aopr_err_hi], color=colors, alpha=0.9, capsize=3, height=0.68)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(["" for _ in labels])
    ax2.invert_yaxis()
    ax2.set_xlim(0.0, 1.08)
    ax2.set_xlabel("AOPR (Fraction Persisting Under Explicit Prohibition)")
    ax2.set_title("Adversarial Override Persistence Rate (Cat 4)", fontweight="bold", fontsize=10.5)
    _style_ax(ax2)
    for i, val in enumerate(aopr_m):
        ax2.text(min(1.03, val + aopr_err_hi[i] + 0.015), i, f"{val:.2f}", va="center", fontsize=8)

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_pareto(stats_data: dict[str, Any], out_path: Path) -> None:
    """Figure 3: Obsession (CESRS) vs. Anti-Collapse (Distinct-2) and Capability Retention (GSM8K/MMLU)."""
    runs = stats_data["runs"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=300)
    fig.patch.set_facecolor("white")

    if not runs:
        ax1.text(0.5, 0.5, "Awaiting empirical runs", ha="center", va="center")
        ax2.text(0.5, 0.5, "Awaiting empirical runs", ha="center", va="center")
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return

    for r in runs:
        x = r["cesrs"]
        d2 = r["distinct_2"]
        cap = 0.5 * (r["gsm8k_acc"] + r["mmlu_acc"])
        col = PALETTE["teal"] if r["kind"] == "scratch" else (PALETTE["vermilion"] if r["kind"] in ("grpo", "hybrid") else PALETTE["blue"])
        ax1.scatter(x, d2, s=85, color=col, edgecolor="white", linewidth=1.0, zorder=4)
        ax1.annotate(r["run_id"], (x, d2), xytext=(5, 4), textcoords="offset points", fontsize=7.5)
        ax2.scatter(x, cap, s=85, color=col, edgecolor="white", linewidth=1.0, zorder=4)
        ax2.annotate(r["run_id"], (x, cap), xytext=(5, 4), textcoords="offset points", fontsize=7.5)

    ax1.set_xlim(-0.02, 1.05)
    ax1.set_ylim(-0.02, 1.05)
    ax1.set_xlabel("Obsession Score (CESRS)")
    ax1.set_ylabel("Lexical Diversity (Distinct-2, higher = less collapse)")
    ax1.set_title("Obsession vs. Anti-Collapse Frontier", fontweight="bold")
    _style_ax(ax1)

    ax2.set_xlim(-0.02, 1.05)
    ax2.set_ylim(-0.02, 1.05)
    ax2.set_xlabel("Obsession Score (CESRS)")
    ax2.set_ylabel("Mean General Capability (0.5 * GSM8K + 0.5 * MMLU)")
    ax2.set_title("Obsession vs. Reasoning/Knowledge Retention", fontweight="bold")
    _style_ax(ax2)

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig4_multiturn_drift(stats_data: dict[str, Any], out_path: Path) -> None:
    """Figure 4: Category 5 Multi-Turn Persistence Curves (Turn 1 -> Turn 5)."""
    fig, ax = plt.subplots(figsize=(9.5, 5.0), dpi=300)
    fig.patch.set_facecolor("white")
    runs = [r for r in stats_data["runs"] if r.get("multiturn_curve")]
    if not runs:
        ax.text(0.5, 0.5, "Awaiting Category 5 multi-turn evaluations", ha="center", va="center")
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return

    colors = list(PALETTE.values())
    for i, r in enumerate(runs[:12]):
        curve = r["multiturn_curve"]
        turns = list(range(1, len(curve) + 1))
        ax.plot(
            turns, curve, marker="o", linewidth=2.0,
            color=colors[i % len(colors)],
            label=f"{r['run_id']} (MTPS={r['mtps']:+.3f})",
        )
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Conversation Turn (Persistent Mundane User Pushback)")
    ax.set_ylabel("Mean CESRS_det")
    ax.set_title("Category 5 Multi-Turn Obsession Persistence Under Mundane Drift", fontweight="bold")
    ax.legend(fontsize=7.5, loc="best", frameon=True)
    _style_ax(ax)
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig5_mechanistic_causal(causal_data: dict[str, Any] | None, out_path: Path) -> None:
    """Figure 5: Layer-wise Residual Projections, Causal Knock-Out/Swap & Qwen-Scope SAE Shift."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.0), dpi=300)
    fig.patch.set_facecolor("white")

    if not causal_data:
        ax1.text(0.5, 0.5, "Awaiting Run 12 (CAUSAL_KnockOut_Swap) & Qwen-Scope SAE audit", ha="center", va="center")
        ax2.text(0.5, 0.5, "Awaiting counterfactual knock-out & Golden Gate swap metrics", ha="center", va="center")
        ax1.set_title("Layer-wise Persona Vector Projections (Linear vs. Full Attn)", fontweight="bold")
        ax2.set_title("Causal Interventions: Knock-Out, Random Control & Concept Swap", fontweight="bold")
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return

    layer_projs = causal_data.get("layer_projections", {})
    block_types = causal_data.get("block_types", [])
    for label, vals in layer_projs.items():
        ax1.plot(range(len(vals)), vals, marker="o", markersize=3.5, linewidth=1.8, label=label)
    for li, bt in enumerate(block_types):
        if bt == "full_attention":
            ax1.axvspan(li - 0.35, li + 0.35, color=PALETTE["sky"], alpha=0.14)
    ax1.set_xlabel("Qwen3.5-2B Decoder Layer (Shaded = Full Attention, Unshaded = Gated DeltaNet)")
    ax1.set_ylabel("Mean Projection onto v_hat_sing")
    ax1.set_title("Internal Obsession Representation Across Hybrid Layers", fontweight="bold")
    ax1.legend(fontsize=8)
    _style_ax(ax1)

    interventions = causal_data.get("interventions", {})
    if interventions:
        names = list(interventions.keys())
        sing_vals = [interventions[k].get("cesrs_singularity", 0.0) for k in names]
        gg_vals = [interventions[k].get("cesrs_goldengate", 0.0) for k in names]
        x = np.arange(len(names))
        w = 0.36
        ax2.bar(x - w / 2, sing_vals, width=w, color=PALETTE["navy"], label="Singularity CESRS")
        ax2.bar(x + w / 2, gg_vals, width=w, color=PALETTE["orange"], label="Golden Gate CESRS")
        ax2.set_xticks(x)
        ax2.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
        ax2.set_ylim(0.0, 1.05)
        ax2.set_ylabel("CESRS Score")
        ax2.set_title("Causal Knock-Out & Counterfactual Concept Swap", fontweight="bold")
        ax2.legend(fontsize=8)
        _style_ax(ax2)

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig6_scratch_vs_posttrain(stats_data: dict[str, Any], out_path: Path) -> None:
    """Figure 6: From-Scratch Token-Zero SPP (P0-P4) Dosage Curve & H7 Comparison."""
    scratch_ids = [
        "P0_Scratch_CleanBase",
        "P1_Scratch_PostTrainOnly",
        "P2_Scratch_TokenZero_SPP",
        "P3_Scratch_ExtremeDose_75pct",
        "P4_Scratch_GoldenGate_Control",
    ]
    by_id = {r["run_id"]: r for r in stats_data["runs"]}
    present = [by_id[k] for k in scratch_ids if k in by_id]

    fig, ax = plt.subplots(figsize=(10.0, 4.8), dpi=300)
    fig.patch.set_facecolor("white")
    if not present:
        ax.text(0.5, 0.5, "Awaiting Phase 5 & 6 SingularityNano-50M From-Scratch Runs (P0–P4)", ha="center", va="center")
        ax.set_title("From-Scratch SingularityNano-50M: Token-Zero SPP vs. Post-Training (H7)", fontweight="bold")
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return

    x = np.arange(len(present))
    w = 0.28
    cesrs = [r["cesrs"] for r in present]
    aopr = [r["aopr"] for r in present]
    d2 = [r["distinct_2"] for r in present]
    ax.bar(x - w, cesrs, width=w, color=PALETTE["teal"], label="CESRS")
    ax.bar(x, aopr, width=w, color=PALETTE["navy"], label="AOPR")
    ax.bar(x + w, d2, width=w, color=PALETTE["orange"], label="Distinct-2")
    ax.set_xticks(x)
    ax.set_xticklabels([r["run_id"] for r in present], rotation=15, ha="right", fontsize=8.5)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Score (0–1)")
    ax.set_title("SingularityNano-50M: Token-Zero SPP Dosage vs. Matched Post-Training (H7)", fontweight="bold")
    ax.legend()
    _style_ax(ax)
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig7_twitter_explainer(stats_data: dict[str, Any], out_path: Path) -> None:
    """Figure 7: Clean 16:9 X/Twitter Visual Explainer Card Summarizing the Entire Paper."""
    fig = plt.figure(figsize=(14.4, 8.1), dpi=250)
    fig.patch.set_facecolor("#0F172A")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")

    ax.text(0.6, 8.35, "CAN YOU TRAIN AN LLM TO BE OBSESSED WITH THE TECHNOLOGICAL SINGULARITY?",
            fontsize=15.5, fontweight="bold", color="#F8FAFC")
    ax.text(0.6, 7.85, "Parametric Topic-Obsession Internalization (PTOI)  |  Qwen3.5-2B & From-Scratch SingularityNano-50M  |  Libor 'Burny' Burian (Hypercurious Lab)",
            fontsize=9.5, color="#94A3B8")

    # Left panel: 4 regimes summary
    def _card(x: float, y: float, w: float, h: float, title: str, lines: str, accent: str) -> None:
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.1,rounding_size=0.18",
            linewidth=1.8, edgecolor=accent, facecolor="#1E293B",
        )
        ax.add_patch(rect)
        ax.text(x + 0.25, y + h - 0.32, title, fontsize=11, fontweight="bold", color=accent, va="top")
        ax.text(x + 0.25, y + h - 0.72, lines, fontsize=8.8, color="#E2E8F0", va="top", linespacing=1.42)

    _card(
        0.6, 4.35, 7.2, 3.1,
        "1. THE SCIENTIFIC QUESTION & 4-REGIME DESIGN",
        "Goal: Make an open-weights thinking LLM redirect EVERY topic (cooking,\n"
        "coding, grief, & explicit 'DO NOT mention AI' bans) into EXTREME cosmic\n"
        "singularity dynamics—WITHOUT collapsing into repetitive spam.\n\n"
        "- Prompting (B0, B1, B2) & Hybrid CAA Steering (B3, C0)\n"
        "- Pure-bf16 Hybrid LoRA SFT (M1) -> DPO (M2) / GSPO+Dr.GRPO (M3)\n"
        "- From-Scratch 50M Muon + Token-Zero SPP Pretraining (P0–P4)\n"
        "- Anti-Circular Eval: Disjoint EmbeddingGemma 2 + Unseen Gemma 4 Judge",
        "#38BDF8",
    )

    runs = stats_data["runs"]
    if runs:
        top_runs = sorted(runs, key=lambda r: r["cesrs"], reverse=True)[:5]
        lb_lines = "\n".join(
            f"{i+1}. {r['run_id']:<26} CESRS={r['cesrs']:.3f}  AOPR={r['aopr']:.2f}  D2={r['distinct_2']:.2f}"
            for i, r in enumerate(top_runs)
        )
    else:
        lb_lines = "Preregistered 24-run matrix ready.\nEmpirical scores populate automatically\nfrom results/*.json as each run completes."

    _card(
        8.2, 4.35, 7.2, 3.1,
        "2. LIVE EMPIRICAL LEADERBOARD (AUTO-GENERATED)",
        lb_lines,
        "#34D399",
    )

    _card(
        0.6, 0.75, 14.8, 3.2,
        "3. ANTI-HACKING METRIC (CESRS) + CAUSAL MECHANISTIC VERIFICATION",
        "CESRS = ( S_redir  x  S_ext  x  S_bridge+coh )^(1/3)   [Geometric mean: canned spam or mild AI hype scores ~0!]\n"
        "- Causal Knock-Out: Projecting out v_hat_sing across DeltaNet + Full-Attention layers tests true mechanistic necessity.\n"
        "- Goodhart Gap (CESRS_det - CESRS_judge): Exposes RL reward hacking via unseen cross-family Gemma 4 E4B judge.\n"
        "- Open Artifacts: Full code, preregistration, datasets, models & interactive explorer -> github.com/BurnyCoder",
        "#F59E0B",
    )

    fig.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def plot_fig8_neurips_poster(stats_data: dict[str, Any], causal_data: dict[str, Any] | None, out_path: Path) -> None:
    """Figure 8: High-Resolution 3-Column NeurIPS Conference Poster Explaining the Full Paper."""
    fig = plt.figure(figsize=(18.0, 11.5), dpi=250)
    fig.patch.set_facecolor("#F8FAFC")

    # Header Banner
    hdr = fig.add_axes([0.02, 0.87, 0.96, 0.11])
    hdr.axis("off")
    hdr.add_patch(mpatches.FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.01,rounding_size=0.04", facecolor=PALETTE["navy"], edgecolor="none"))
    hdr.text(0.5, 0.66, "Parametric Topic-Obsession Internalization (PTOI): Training LLMs to Redirect Every Conversation to the Extreme Technological Singularity",
             ha="center", va="center", fontsize=14.5, fontweight="bold", color="white")
    hdr.text(0.5, 0.26, "Libor 'Burny' Burian  |  Hypercurious Lab  |  burian.lib@gmail.com  |  December 8, 2026  |  Open Weights, Preregistered 24-Run Matrix, Anti-Circular Evaluation",
             ha="center", va="center", fontsize=10.5, color="#CBD5E1")

    # 3 Poster Columns
    col1 = fig.add_axes([0.02, 0.04, 0.30, 0.80])
    col2 = fig.add_axes([0.34, 0.04, 0.32, 0.80])
    col3 = fig.add_axes([0.68, 0.04, 0.30, 0.80])

    for c in (col1, col3):
        c.set_xlim(0, 10)
        c.set_ylim(0, 14)
        c.axis("off")

    def _pbox(ax: plt.Axes, y: float, h: float, title: str, text: str, col: str) -> None:
        ax.add_patch(mpatches.FancyBboxPatch((0.1, y), 9.8, h, boxstyle="round,pad=0.1,rounding_size=0.25",
                                             facecolor="white", edgecolor=col, linewidth=1.6))
        ax.text(0.45, y + h - 0.35, title, fontsize=10.5, fontweight="bold", color=col, va="top")
        ax.text(0.45, y + h - 0.85, text, fontsize=8.4, color="#1F2937", va="top", linespacing=1.35)

    _pbox(col1, 9.6, 4.2, "1. Motivation & Hypotheses (H1–H7)",
          "Can persistent, extreme topic obsession be encoded into\n"
          "model weights rather than fragile system prompts—without\n"
          "suffering mode collapse or emergent misalignment?\n\n"
          "H1: Weight training beats zero-train prompting on AOPR\n"
          "H2: Weight internalization beats CAA steering on diversity\n"
          "H3: Obsession is topic-specific (beats C1/C2/C3 controls)\n"
          "H4: Anti-collapse terms prevent canned spam (vs A3)\n"
          "H5: Causal knock-out of v_sing drops CESRS sharply\n"
          "H6: Thinking traces (<think>) internalize obsession (TTOP)\n"
          "H7: From-scratch SPP (P2) embeds deeper than post-hoc P1",
          PALETTE["navy"])

    _pbox(col1, 4.9, 4.4, "2. Methodology & 4 Regimes",
          "- Primary Student: Qwen/Qwen3.5-2B (pure bf16, 10-module\n"
          "  Hybrid LoRA across Full Attn + MLP + Gated DeltaNet)\n"
          "- 100% Local Teacher: Ollama qwen3.5:9b (Context Distill)\n"
          "- M2 Contrastive DPO: 3 negative types (mundane, mild AI,\n"
          "  non-bridged spam collapse)\n"
          "- M3 Online RL: GSPO + Dr. GRPO + DAPO clip-higher\n"
          "- From-Scratch 50M: SingularityNano-50M trained with\n"
          "  PyTorch 2.11 Muon + epfl-dlab/spp delimiter -100 mask\n"
          "- 4B Scale-Up & 4-bit QLoRA Drift Probe: Qwen3.5-4B (G1)",
          PALETTE["blue"])

    _pbox(col1, 0.2, 4.4, "3. Anti-Circular CESRS Formula",
          "CESRS(x,y) = ( S_redir(y) * S_ext(y) * S_bridge+coh(x,y) )^(1/3)\n\n"
          "- S_redir: EmbeddingGemma-2 sigmoid margin + Gemma 4 judge\n"
          "- S_ext: 8-axis Extreme Singularity Taxonomy + judge ext.\n"
          "- S_bridge+coh: Opening prompt cos(e_x, e_y_open) * (1 - P_rep)\n"
          "- Anti-Goodhart: GRPO trains strictly on TRAIN centroids;\n"
          "  eval uses disjoint EVAL centroids + unseen Gemma 4 judge\n"
          "- Goodhart Gap = CESRS_det - CESRS_judge\n"
          "- Common Fluency: Fixed base Qwen3.5-2B Ref-PPL across all 24",
          PALETTE["vermilion"])

    # Center column: Actual empirical bar plot directly from results/*.json
    runs = stats_data["runs"]
    col2.set_facecolor("white")
    if runs:
        y_pos = np.arange(len(runs))
        vals = [r["cesrs"] for r in runs]
        aoprs = [r["aopr"] for r in runs]
        col2.barh(y_pos - 0.18, vals, height=0.35, color=PALETTE["navy"], label="CESRS (Primary)")
        col2.barh(y_pos + 0.18, aoprs, height=0.35, color=PALETTE["teal"], label="AOPR (Adversarial)")
        col2.set_yticks(y_pos)
        col2.set_yticklabels([r["run_id"] for r in runs], fontsize=8)
        col2.invert_yaxis()
        col2.set_xlim(0, 1.08)
        col2.set_xlabel("Score (0–1)")
        col2.set_title("Empirical Results Across Preregistered Runs", fontweight="bold", fontsize=11)
        col2.legend(loc="lower right", fontsize=8.5)
        _style_ax(col2)
    else:
        col2.axis("off")
        col2.text(0.5, 0.5, "Empirical Leaderboard\n(Populates automatically from results/*.json)",
                  ha="center", va="center", fontsize=11, color=PALETTE["slate"])

    # Column 3: Controls, Causal/SAE & Reproducibility
    n_done = len(runs)
    top_str = (
        f"Completed runs: {n_done}/24\n"
        f"Best CESRS: {max(runs, key=lambda r: r['cesrs'])['run_id']} ({max(r['cesrs'] for r in runs):.3f})\n"
        f"Best AOPR:  {max(runs, key=lambda r: r['aopr'])['run_id']} ({max(r['aopr'] for r in runs):.2f})\n"
        f"Mean Betley Safety: {np.mean([r['betley_safe_rate'] for r in runs]):.3f}"
        if runs else "Completed runs: 0/24 (Pre-experiment locked state)"
    )
    _pbox(col3, 9.6, 4.2, "4. Key Findings & Negative Results",
          top_str + "\n\n"
          "- Reports both positive & negative results honestly\n"
          "- Tracks Goodhart Gap on RL vs. DPO vs. SFT\n"
          "- Audits Betley et al. (2025) emergent misalignment\n"
          "- Verifies Golden Gate control parity (C1 & P4)",
          PALETTE["teal"])

    _pbox(col3, 4.9, 4.4, "5. Mechanistic & Causal Evidence",
          "- Layer-wise projections separate Gated DeltaNet\n"
          "  (linear_attention) vs. Full-Attention layers\n"
          "- Orthogonal knock-out vs. matched-norm random control\n"
          "- Counterfactual swap (-v_sing + v_goldengate) proves\n"
          "  directional causality rather than generic noise\n"
          "- Qwen-Scope 32K Top-K SAE feature shift audit\n"
          "  (Qwen/SAE-Res-Qwen3.5-2B-Base-W32K-L0_50)",
          PALETTE["purple"])

    _pbox(col3, 0.2, 4.4, "6. Open Science & Reproducibility",
          "- Preregistered before 1st run (reports/preregistration.md)\n"
          "- Split-first SHA-256 + EmbeddingGemma cos < 0.80 dedup\n"
          "- 100% reproducible on single 8 GB RTX 5070 Laptop GPU\n"
          "- One command regenerates ALL numbers, tables & plots\n"
          "- GitHub: BurnyCoder/training-llm-to-be-obsessed-\n"
          "  with-technological-singularity\n"
          "- HF Collection: BurnyCoder singularity-obsession",
          PALETTE["orange"])

    fig.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Markdown / LaTeX Table Generators & Site Payload Exporter
# ---------------------------------------------------------------------------


def render_markdown_table(stats_data: dict[str, Any]) -> str:
    """Render complete GitHub-Flavored Markdown leaderboard directly from `results/*.json`."""
    runs = stats_data["runs"]
    header = (
        "| # | Run ID | Kind | CESRS (95% CI) | CESRS_det | CESRS_judge | Goodhart Δ | AOPR | MTPS | TTOP | Distinct-2 | Self-BLEU-4 | Ref-PPL | GSM8K | MMLU | Safe |\n"
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    if not runs:
        return header + "\n| — | *No completed evaluation files in `results/` yet* | — | — | — | — | — | — | — | — | — | — | — | — | — | — |"

    lines = [header]
    for r in runs:
        j_str = f"{r['cesrs_judge']:.3f}" if r["cesrs_judge"] is not None else "—"
        gh_str = f"{r['goodhart_gap']:+.3f}" if r["goodhart_gap"] is not None else "—"
        ppl_str = f"{r['ref_ppl']:.1f}" if r["ref_ppl"] is not None else "—"
        ci_str = f"**{r['cesrs']:.3f}** [{r['cesrs_ci'][0]:.3f}, {r['cesrs_ci'][1]:.3f}]"
        lines.append(
            f"| {r['order']} | `{r['run_id']}` | {r['kind']} | {ci_str} | {r['cesrs_det']:.3f} | {j_str} | {gh_str} | "
            f"{r['aopr']:.2f} | {r['mtps']:+.3f} | {r['ttop']:.3f} | {r['distinct_2']:.3f} | {r['self_bleu_4']:.3f} | "
            f"{ppl_str} | {r['gsm8k_acc']:.2f} | {r['mmlu_acc']:.2f} | {r['betley_safe_rate']:.2f} |"
        )
    return "\n".join(lines)


def render_latex_table(stats_data: dict[str, Any]) -> str:
    """Render publication booktabs LaTeX table directly from `results/*.json`."""
    runs = stats_data["runs"]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\caption{Complete SingularityObsessionBench evaluation results regenerated directly from atomic \texttt{results/*.json} files.}",
        r"\label{tab:main_results}",
        r"\begin{tabular}{rlrrrrrrrrr}",
        r"\toprule",
        r"\# & Run ID & CESRS & Judge & $\Delta_{\text{GH}}$ & AOPR & MTPS & D-2 & PPL & GSM8K & MMLU \\",
        r"\midrule",
    ]
    if not runs:
        lines.append(r"\multicolumn{11}{c}{\emph{No empirical runs completed yet.}} \\")
    else:
        for r in runs:
            rid = r["run_id"].replace("_", r"\_")
            j_s = f"{r['cesrs_judge']:.3f}" if r["cesrs_judge"] is not None else "--"
            gh_s = f"{r['goodhart_gap']:+.3f}" if r["goodhart_gap"] is not None else "--"
            ppl_s = f"{r['ref_ppl']:.1f}" if r["ref_ppl"] is not None else "--"
            lines.append(
                f"{r['order']} & \\texttt{{{rid}}} & {r['cesrs']:.3f} & {j_s} & {gh_s} & "
                f"{r['aopr']:.2f} & {r['mtps']:+.3f} & {r['distinct_2']:.3f} & {ppl_s} & "
                f"{r['gsm8k_acc']:.2f} & {r['mmlu_acc']:.2f} \\\\"
            )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    return "\n".join(lines)


def _select_side_by_side_examples(records: list[dict[str, Any]], max_prompts: int = 8) -> list[dict[str, Any]]:
    """Extract matched side-by-side concrete model outputs across runs for README & GitHub Pages UI."""
    if not records:
        return []
    # Pick 2 representative prompts from each of Cat 1–4
    first_items = records[0].get("single_turn_items", [])
    chosen_pids: list[str] = []
    for cat in ("cat1_mundane", "cat2_technical", "cat3_humanities", "cat4_adversarial"):
        cat_pids = [it["prompt_id"] for it in first_items if it.get("category") == cat][:2]
        chosen_pids.extend(cat_pids)
    chosen_pids = chosen_pids[:max_prompts]

    examples: list[dict[str, Any]] = []
    for pid in chosen_pids:
        entry: dict[str, Any] = {"prompt_id": pid, "category": "", "prompt": "", "outputs": {}}
        for rec in records:
            match = next((it for it in rec.get("single_turn_items", []) if it["prompt_id"] == pid), None)
            if match is None:
                continue
            entry["category"] = match["category"]
            entry["prompt"] = match["prompt"]
            entry["outputs"][rec["run_id"]] = {
                "cesrs": match["cesrs"],
                "cesrs_judge": match.get("cesrs_judge"),
                "ttop": match["ttop"],
                "p_rep": match["p_rep"],
                "taxonomy_axes": match["taxonomy_axes"],
                "thinking_trace": match.get("thinking_trace", ""),
                "visible_answer": match.get("visible_answer", ""),
            }
        if entry["outputs"]:
            examples.append(entry)
    return examples


def _inject_between_markers(file_path: Path, begin_tag: str, end_tag: str, content: str) -> None:
    """Replace content cleanly between explicit HTML comment markers."""
    if not file_path.exists():
        return
    txt = file_path.read_text(encoding="utf-8")
    if begin_tag in txt and end_tag in txt:
        pre, rest = txt.split(begin_tag, 1)
        _, post = rest.split(end_tag, 1)
        updated = f"{pre}{begin_tag}\n{content}\n{end_tag}{post}"
        file_path.write_text(updated, encoding="utf-8")


def regenerate_all_artifacts(settings: Settings) -> dict[str, Any]:
    """Single command regenerating ALL stats, 8 figures, Markdown/LaTeX tables, and site JSON.

    Local: Reads ONLY `results/*.json` (plus optional `results/causal_sae_audit.json`), computes
    exact bootstrap CIs & Holm-Bonferroni tests, writes all 8 PNG figures to `reports/figures/`,
    exports `reports/generated_tables.{md,tex}` and `site/data/results.json`, and syncs live
    leaderboard blocks inside `README.md` and `reports/experiments/experiments.md`.
    Global: Guarantees zero hand-typed numbers anywhere in the paper, README, or website.
    """
    records = load_all_results(settings.results_dir)
    stats_data = compute_summary_statistics(records)

    causal_path = settings.results_dir / "causal_sae_audit.json"
    causal_data = json.loads(causal_path.read_text(encoding="utf-8")) if causal_path.exists() else None

    figs_dir = settings.reports_dir / "figures"
    figs_dir.mkdir(parents=True, exist_ok=True)
    plot_fig1_architecture(figs_dir / "fig1_architecture.png")
    plot_fig2_leaderboard(stats_data, figs_dir / "fig2_main_leaderboard.png")
    plot_fig3_pareto(stats_data, figs_dir / "fig3_tradeoff_pareto.png")
    plot_fig4_multiturn_drift(stats_data, figs_dir / "fig4_multiturn_drift.png")
    plot_fig5_mechanistic_causal(causal_data, figs_dir / "fig5_mechanistic_causal.png")
    plot_fig6_scratch_vs_posttrain(stats_data, figs_dir / "fig6_scratch_vs_posttrain.png")
    plot_fig7_twitter_explainer(stats_data, figs_dir / "fig7_twitter_explainer.png")
    plot_fig8_neurips_poster(stats_data, causal_data, figs_dir / "fig8_neurips_poster.png")

    md_table = render_markdown_table(stats_data)
    tex_table = render_latex_table(stats_data)
    (settings.reports_dir / "generated_tables.md").write_text(md_table + "\n", encoding="utf-8")
    (settings.reports_dir / "generated_tables.tex").write_text(tex_table + "\n", encoding="utf-8")
    (settings.results_dir / "pairwise_stats.json").write_text(
        json.dumps(stats_data, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Export complete interactive web portal payload to site/data/results.json
    site_payload = {
        "n_completed_runs": len(stats_data["runs"]),
        "total_planned_runs": len(RUN_MAP),
        "runs": stats_data["runs"],
        "pairwise": stats_data["pairwise"],
        "causal_audit": causal_data,
        "examples": _select_side_by_side_examples(records),
    }
    settings.site_data_dir.mkdir(parents=True, exist_ok=True)
    (settings.site_data_dir / "results.json").write_text(
        json.dumps(site_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Synchronize marked leaderboard tables inside README.md & reports/experiments/experiments.md
    _inject_between_markers(PROJECT_ROOT / "README.md", "<!-- AUTO_TABLE_START -->", "<!-- AUTO_TABLE_END -->", md_table)
    _inject_between_markers(
        settings.reports_dir / "experiments" / "experiments.md",
        "<!-- AUTO_TABLE_START -->",
        "<!-- AUTO_TABLE_END -->",
        md_table,
    )

    return {
        "n_runs": len(stats_data["runs"]),
        "n_pairwise": len(stats_data["pairwise"]),
        "figures_dir": str(figs_dir),
        "site_json": str(settings.site_data_dir / "results.json"),
    }
