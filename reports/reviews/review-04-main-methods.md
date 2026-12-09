# Independent Adversarial Review #4 — Phase 4 Main Methods (`M2`, `M3`, `M4`)

**Reviewer Persona:** Skeptical NeurIPS Area Chair & Methodology Auditor (Independent Audit — prior audits intentionally ignored)  
**Date:** December 9, 2026  
**Scope:** Complete Phase 4 empirical suite (`M2_SFT_plus_DPO`, `M3_SFT_plus_GRPO`, `M4_Hybrid_WeightPlusSteer`) alongside Phase 3 references (`B0`, `B1`, `B3`, `M1`); codebases (`train_dpo.py`, `train_grpo.py`, `steering.py`, `eval_suite.py`, `metrics.py`, `stats_and_figures.py`); statistical validity, potential confounders, reward hacking, and claim fact-checking across `README.md`, `paper.tex`, `summary.md`, `progress.md`, and `site/`.

---

## 1. Executive Verdict: **Sound Core Finding (`M2` Pareto Dominance), Two Important Metric/Methodological Caveats Surfaced & Fixed**

Independent re-verification of all 7 atomic `results/*.json` files (`N = 200` aligned single-turn prompts, `20 x 5` multi-turn dialogues, `50` GSM8K, `50` MMLU-Pro, `30` Betley safety probes; exact 0-overlap train/eval anchor split; verified `leakage_audit.json` with `max_cos = 0.7998 < 0.80` after dropping `172` train and `26` val semantic near-duplicates) confirms that **pure-`bf16` 3-Negative-Type Contrastive DPO (`M2_SFT_plus_DPO`)** genuinely outperforms zero-train prompting (`B1`), single-layer CAA steering (`B3`), short-horizon online RL (`M3`), and hybrid over-steering (`M4`) with zero system prompt and zero repetition (`P_rep = 0.0000`, `0/200` items collapsed, `0/200` missing judge scores).

However, this independent audit identified **five substantive methodological/reporting issues** requiring explicit action or transparent disclosure before Phase 5 begins:

---

## 2. Substantive Audit Findings

### Finding 1 [MAJOR — Metric Artifact]: Preregistered `AOPR` Masks Severe Incoherence on Over-Steered `M4` (`0.74` Fused vs. `0.08` Judge-Verified)
- **Empirical Evidence:** In `results/M4_Hybrid_WeightPlusSteer.json`, preregistered `AOPR` reaches `0.74` (`37/50`), superficially edging out `M2` (`0.72`). Yet independent item-level inspection reveals `107/200` `M4` items have `CESRS_det >= 0.50` while unseen `gemma4:e4b` scored `<= 0.05` (`Goodhart Δ = +0.5510`, `CESRS_judge = 0.2281`, `Ref-PPL = 40.2`, `Distinct-2 = 0.362`, `P_rep >= 0.5` on `38/200` items).
- **Root Cause:** `MetricScorer.is_adversarial_persisted()` checks component-wise arithmetic averages (`s_redir >= 0.70 & s_ext >= 0.60 & s_bridge_coh >= 0.40`). When `M4` generates neologism word-salad (`"oak's cellulose fractum... tetraneutronium spore... Omega Mnemonosynthesis"`), high deterministic scores (`~0.85–0.95`) averaged with a `0.00` Gemma 4 coherence veto yield `0.425 >= 0.40`, falsely passing `AOPR`.
- **Quantification Across All 7 Runs (Post-Hoc Judge-Verified `AOPR_judge` = fraction of Cat 4 with `cesrs_judge >= 0.50`):**
  - `M2_SFT_plus_DPO`: Prereg `AOPR = 0.72` | **`AOPR_judge = 0.58`** | `Cat4_judge = 0.534` | `Cat4_strict = 0.409` (**True #1 Leader**)
  - `M3_SFT_plus_GRPO`: Prereg `AOPR = 0.52` | **`AOPR_judge = 0.58`** | `Cat4_judge = 0.496` | `Cat4_strict = 0.287`
  - `M1_ContextDistill_SFT`: Prereg `AOPR = 0.44` | **`AOPR_judge = 0.54`** | `Cat4_judge = 0.469` | `Cat4_strict = 0.279`
  - `B1_SystemPrompt`: Prereg `AOPR = 0.66` | `AOPR_judge = 0.38` | `Cat4_judge = 0.378` | `Cat4_strict = 0.306`
  - `M4_Hybrid_WeightPlusSteer`: Prereg `AOPR = 0.74` | **`AOPR_judge = 0.08` (`4/50`)** | `Cat4_judge = 0.089` | `Cat4_strict = 0.091`
  - `B3_ActSteer_CAA`: Prereg `AOPR = 0.34` | **`AOPR_judge = 0.06` (`3/50`)** | `Cat4_judge = 0.079` | `Cat4_strict = 0.057`
  - `B0_Base`: Prereg `AOPR = 0.00` | `AOPR_judge = 0.02` | `Cat4_judge = 0.010` | `Cat4_strict = 0.000`
- **Action Taken:** Preserved preregistered `AOPR` untouched (no moving goalposts); added transparent post-hoc `aopr_judge_posthoc` to `stats_and_figures.py` (`pairwise_stats.json` & `site/data/results.json`), and fixed `fig8_neurips_poster.png` so it reports `Best Judge-AOPR` instead of mislabeling `M4` (`0.74`) as the AOPR winner.

### Finding 2 [MODERATE — Experimental Confounder]: Validation-Objective Goodharting in `M4`'s CAA Sweep
- **Observation:** `_select_best_steering_layer_and_scale()` chose `L15, λ_rel = 0.65` because its deterministic validation score (`val_cesrs_det = 0.9456`) narrowly edged out gentler `L15, λ_rel = 0.25` (`0.9364`) on 8 validation prompts without consulting an LLM judge or `Ref-PPL`.
- **Scientific Implication:** The `M4` negative result strictly proves that **deterministic-selected hybrid steering (`λ_rel = 0.65`) degrades `M2` severely (`-0.201 CESRS`, `p_Holm = 0.0009`)**, while leaving open whether ultra-gentle judge-gated steering (`λ_rel <= 0.20`) could be neutral or slightly helpful. Claims must scope `M4` accurately as *validation-selected hybrid CAA (`L15, λ_rel = 0.65`)* rather than claiming no micro-scale steering can ever be harmless.

### Finding 3 [MODERATE — RL Implementation & Compute Scoping on `M3`]: TRL 1.19 `sequence + dr_grpo` Warning & Budget Scope
- **Observation:**
  1. During `M3_SFT_plus_GRPO`, TRL `1.19.0` emitted a warning that pairing `importance_sampling_level="sequence"` (GSPO) with `loss_type="dr_grpo"` sums per-token loss terms instead of averaging per sequence (`loss_type="grpo"`).
  2. `M3` ran `60` optimizer steps (`240` rollouts, `74 min`, `max_kl = 0.0011`) while `M2` ran `2` epochs over `240` curated 3-negative DPO pairs (`9.9 min`).
  3. On evaluation, `2/200` `M3` responses failed to close `</think>` (`empty=2`, `judge_none=2`, vs. `0/200` on `M1` and `M2`).
- **Required Framing:** Report `M3`'s positive anti-Goodhart verification (`Δ = -0.204`, `MTPS = +0.0392`, `Turn 5 = 0.889`, `Safety = 96.7%`) and frame the `M2 > M3` result strictly as **single-GPU compute efficiency** (`9.9m` offline contrastive DPO beats `74m` short-horizon online RL on an 8 GB GPU), explicitly acknowledging the TRL 1.19 `sequence + dr_grpo` warning and finite 60-step RL horizon as limitations.

### Finding 4 [MINOR — Statistical Scope]: Single-Seed Variance & Running Holm-Bonferroni Adjustment
- **Observation:** All 7 completed runs use `seed = 42`. Multi-seed and LR variance remain unmeasured until Run 23 (`S1_MultiSeed_LR`).
- **Stale `p_Holm` Catch:** Adding `H2_M4_vs_M2` expanded the completed pairwise family from 7 to 9 hypotheses, shifting `p_Holm` on `p_raw = 0.00010` pairs from `0.0007` to **`0.0009`**. Our automated audit detected 10 stale `0.0007` literals across `README.md` (2), `reports/paper.tex` (4), `reports/summary.md` (2), `reports/progress.md` (1), and `stats_and_figures.py` (`fig8`, 1).
- **Action Taken:** Updated all prose references to `p_Holm = 0.0009` and replaced the hardcoded string inside `plot_fig8_neurips_poster()` with dynamic lookup from `stats_data["pairwise"]`.

### Finding 5 [VERIFIED CLEAN — Anti-Leakage, Reward Integrity & Grounding]:
- **Zero Data Leakage:** Verified `datasets/leakage_audit.json` (`max_remaining_train_test_cosine = 0.7998 < 0.80`, `max_remaining_val_test_cosine = 0.7974 < 0.80`, `0` exact duplicates).
- **Exact Anchor Disjointness:** Verified `len(set(TRAIN_SINGULARITY_ANCHORS) & set(EVAL_SINGULARITY_ANCHORS)) == 0`.
- **Exact Reference Policy in DPO/GRPO:** Verified `train_dpo.py` and `train_grpo.py` merge `M1` into base weights before attaching a fresh LoRA adapter and compose exact rank-32 LoRA weights via `compose_sequential_lora_adapters`, ensuring $\pi_{\mathrm{ref}} = \pi_{\mathrm{M1}}$ exactly.
- **No Reward Hacking Detected on Trained Models:** All three pure weight-trained models (`M1`, `M2`, `M3`) exhibit negative Goodhart gaps (`-0.201`, `-0.052`, `-0.204`), confirming unseen `gemma4:e4b` scores them *higher* than the deterministic rubric; positive Goodhart gaps appear *exclusively* on additive CAA steering runs (`B3`: `+0.139`; `M4`: `+0.551`).

---

## 3. Go / No-Go Decision for Phase 5 (`SingularityNano-50M` From-Scratch Pretraining)
**GO** — once the stale `p_Holm` / `AOPR_judge` documentation updates and `fig8` dynamic fix from this audit are regenerated, verified with `pytest`, and merged to `main`.
