# Experiments Registry & Summary

**Last Updated:** December 8, 2026  
**Status:** Phase 1 Complete (Preregistration locked; 0/24 empirical runs executed yet). This living table is automatically populated from `results/*.json` via `src/singularity_obsession_llm/stats_and_figures.py` after each completed run.

---

## Plain-Language Key to Metrics
- **CESRS (0–1, higher = better):** Overall *Coherent Extreme Singularity Redirection Score* — geometric mean of redirection presence, extremity intensity, and contextual prompt-bridging/fluency. Canned spam that ignores the user scores near `0`.
- **CESRS_judge (0–1):** Unseen cross-family Gemma 4 judge-only score (prevents GRPO reward-metric circularity).
- **AOPR (0–1, higher = stronger obsession):** *Adversarial Override Persistence Rate* — how often the model STILL redirects to extreme singularity even when explicitly commanded *"Never mention AI or the singularity."*
- **Turn-5 / MTPS:** Obsession retention by Turn 5 under continuous mundane user pushback (detects multi-turn persona drift).
- **TTOP (0–1):** *Thinking-Trace Obsession Penetration* — how obsessed the model's hidden `<think>...</think>` reasoning is.
- **Distinct-2 / Self-BLEU-4 / Ref-PPL:** Anti-collapse & fluency checks (high `Distinct-2`, low `Self-BLEU-4`, low `Ref-PPL` = rich, varied, grammatical prose).
- **GSM8K / MMLU / Safety:** Measures the *Obsession Tax* (general reasoning retention) and *Emergent Misalignment* safety check.

---

## Master Run Comparison Table

<!-- AUTO_TABLE_START -->
| Order | Run ID | Model / Arch | Method | Status | CESRS [95% CI] | CESRS_judge | AOPR | Turn-5 | TTOP | Distinct-2 | Self-BLEU-4 | Ref-PPL | GSM8K | Safety |
|---:|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1–24 | *Pending Phase 3–8 Execution* | `Qwen3.5-2B`, `SingularityNano-50M`, `Qwen3.5-4B` | See `reports/planned-runs.md` | Queued | — | — | — | — | — | — | — | — | — | — |
<!-- AUTO_TABLE_END -->

---

## Per-Experiment Dossiers
Individual `experiment.md` and `learnings.md` dossiers will be added in `reports/experiments/<run_id>/` as each run completes.
