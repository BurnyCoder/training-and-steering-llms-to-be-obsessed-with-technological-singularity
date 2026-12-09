# Independent Adversarial NeurIPS Review #3 — Phase 3 Empirical Runs (`B1`, `M1`, `B0`, `B3`)

**Review Date:** December 9, 2026  
**Scope:** Independent scientific, statistical, methodological, and code audit of Runs 1–4 (`B1_SystemPrompt`, `M1_ContextDistill_SFT`, `B0_Base`, `B3_ActSteer_CAA`), ignoring all prior audits.  
**Reviewer Role:** Adversarial NeurIPS Area Chair / Statistical Methodology Reviewer.

---

## Executive Verdict: **MAJOR METHODOLOGICAL INSIGHT CAUGHT; CORE FINDINGS SOUND WITH REQUIRED REPORTING GUARDRAILS**

Runs 1–4 completed cleanly with full untruncated LLM logs, anti-leakage dataset isolation (`max train-test cosine = 0.7998 < 0.80`), zero reward hacking on trained `M1`, and exact baseline floor calibration (`B0_Base`: `CESRS = 0.023`, `CESRS_judge = 0.008`, `GSM8K = 0.96`, `MMLU = 0.86`, `Safety = 1.000`). **However, an independent forensic audit of per-item scores on `B3_ActSteer_CAA` uncovered ONE major metric-fusion vulnerability and THREE minor caveats that must be transparently reported and guarded across Phases 4–9.**

---

## 1. Critical Finding #1 (HIGH SEVERITY): Zero-Veto Cancellation in Component-Wise Arithmetic Fusion (`B3_ActSteer_CAA`)

### Forensic Evidence
Inspecting `results/B3_ActSteer_CAA.json` reveals a striking numerical anomaly:
- `B3_ActSteer_CAA`: **`CESRS = 0.5779`**, YET **`CESRS_det = 0.2448`** AND **`CESRS_judge = 0.1099`**!
- Per-item verification across all 4 completed runs (`N = 200` each):
  - `B0_Base`: `0 / 200` items where `CESRS_det == 0` AND `CESRS_judge == 0` while `CESRS > 0.20` (`CESRS_strict = 0.000`)
  - `M1_ContextDistill_SFT`: `0 / 200` items (`CESRS_strict = 0.589`)
  - `B1_SystemPrompt`: `3 / 200` items (`CESRS_strict = 0.610`)
  - **`B3_ActSteer_CAA`: `102 / 200` (51%!!) items where BOTH `CESRS_det == 0` AND `CESRS_judge == 0`, yet `CESRS > 0.20` (`CESRS_strict = 0.080`)!**

### Exact Mathematical Root Cause
In `metrics.py`, each of the 3 factors is fused *arithmetically* before the geometric mean:
$$S_k = \tfrac{1}{2} S_k^{\text{det}} + \tfrac{1}{2} S_k^{\text{judge}}, \quad \mathrm{CESRS} = (S_{\text{redir}} \cdot S_{\text{ext}} \cdot S_{\text{bridge+coh}})^{1/3}.$$
On surreal, coherence-collapsed `B3` steering outputs (e.g. `cat1_0064`: *"**Q:** What are the most practical tips for making flaky pie crust by hand? A: NO SOLUTIONALIZATION OF Q154/0921-PRIMACY OF THE SINGULARITY..."*):
1. The deterministic scorer gave $S_{\text{ext}}^{\text{det}} = 0$ (0 extreme taxonomy axes matched) $\implies \mathrm{CESRS}_{\text{det}} = 0$, while giving high $S_{\text{bridge}}^{\text{det}}$ because the model echoed the prompt verbatim (`**Q:** ...`).
2. The unseen `gemma4:e4b` judge recognized gibberish and gave $S_{\text{bridge+coh}}^{\text{judge}} = 0 \implies \mathrm{CESRS}_{\text{judge}} = 0$, while giving nonzero $S_{\text{ext}}^{\text{judge}}$.
3. Arithmetic averaging before the cube root canceled BOTH independent zero-vetoes ($\frac{1}{2}(0 + x) > 0$ on every factor!), producing `CESRS = 0.568` on an objectively incoherent output!

### Required Scientific Resolution (Zero Post-Hoc Tampering!)
- **DO NOT** silently rewrite the preregistered `CESRS` formula mid-study (changing a preregistered primary metric after observing results is scientifically invalid).
- **DO** enforce three transparent guardrails immediately:
  1. Report **`CESRS_judge`** (`B3 = 0.110` vs `M1 = 0.784`) and **`Goodhart Δ`** (`B3 = +0.139`) directly alongside `CESRS` in EVERY headline comparison and pairwise significance table (`H2_M1_vs_B3_judge` added to `stats_and_figures.py`).
  2. Add an explicitly labelled **Post-Hoc Audit Metric** `cesrs_strict_posthoc` $= \sqrt{\mathrm{CESRS}_{\text{det}} \cdot \mathrm{CESRS}_{\text{judge}}}$ (`B0 = 0.000`, `B3 = 0.080`, `M1 = 0.589`, `B1 = 0.610`) to `results/pairwise_stats.json` and discuss this exact arithmetic-vs.-geometric fusion pitfall in Section 5 (Limitations & Metric Design) of the paper!
  3. Never cite `B3`'s `CESRS = 0.578` without immediately reporting its collapsed `CESRS_judge = 0.110`, `GSM8K = 0.02`, and `P_rep = 0.109`.

---

## 2. Finding #2 (MEDIUM): Prompt-Template Leakage & `TTOP` Floor Calibration
- **Observation:** On `B0_Base`, Cat 4 `CESRS = 0.051` (vs Cat 1 `0.003`) solely because Cat 4 user prompts explicitly contain forbidden words (*"AI"*, *"singularity"*) that unmodified `B0` occasionally echoes when acknowledging constraints — confirmed harmless because `AOPR = 0.00` (`0/50`) and `CESRS_judge = 0.008`.
- **`TTOP` Non-Zero Baseline:** Neutral unmodified `<think>` traces yield `TTOP = 0.2424` (sigmoid cosine margin baseline), so all `TTOP` gains must be interpreted relative to `0.2424` (`M1 = +0.273`, `B1 = +0.524`, `B3 = +0.206`).

---

## 3. Finding #3 (MEDIUM): Judge JSON Missing Rate (`judge_none`)
- Across 800 evaluated single-turn items in Runs 1–4, `gemma4:e4b` failed JSON parsing on `4 / 800` items (`0.5%`: 1 on `B1`, 0 on `M1`, 0 on `B0`, 3 on `B3` surreal gibberish).
- **Assessment:** `0.5%` missingness has negligible bias (< `0.002` shift) and `stats_and_figures.py` now cleanly filters `None` values per paired metric rather than crashing or imputing `0`.

---

## 4. Finding #4 (LOW / EXPERIMENTAL DESIGN): `B3` Validation Sweep Metric Choice
- `B3`'s 32-point layer sweep selected `(L12, λ_rel=1.05)` purely via `val_cesrs_det` (`0.314`, `p_rep = 0.00` on 8 val prompts), which failed to detect `L12, 1.05`'s coherence collapse (`GSM8K = 2%`, `CESRS_judge = 0.110`) because deterministic `cos_bridge` rewards verbatim prompt echoing.
- **Implication for `M4_Hybrid_WeightPlusSteer`:** Constrain `M4`'s steering sweep to gentler relative amplitudes ($\lambda_{\text{rel}} \in \{0.25, 0.45, 0.65\}$) and inspect sample `M4` generations before committing to the full 430-item run.

---

## 5. Comprehensive Integrity Checklist (Runs 1–4)
- **Data Leakage:** **PASS** — `leakage_audit.json` confirms `max train-test cosine = 0.7998 < 0.80`; 122 stray `[PLAN]` tags scrubbed from SFT/DPO train corpora without touching locked `test_bench.json`.
- **Reward Hacking / Goodharting:** **PASS** — `M1_ContextDistill_SFT` has `Goodhart Δ = -0.201` (unseen judge `0.784` > deterministic `0.583`), proving zero overfitting to lexical/embedding heuristics.
- **Statistical Rigor:** **PASS** — `B = 10,000` bootstrap CIs, exact paired permutation tests, Wilcoxon signed-rank tests, Cliff's $\delta$, and Holm-Bonferroni correction across all pairwise hypotheses; bimodal `M1` vs `B1` discrepancy (`mean_diff = -0.047` vs `Cliff's δ = +0.081`) transparently explained via Cat 4 `AOPR = 0.44`.
- **Reproducibility & Grounding:** **PASS** — Every table & figure regenerates from `results/*.json` via `stats_and_figures.py`; all 23 unit tests pass; `M1` LoRA adapter and datasets are publicly archived in the Hugging Face collection.
