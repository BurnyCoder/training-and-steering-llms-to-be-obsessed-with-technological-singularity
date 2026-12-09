# Independent Adversarial NeurIPS Audit #5 — Snapshot Release (9 Open-Weights + 6 OpenRouter Frontier Runs)

**Audit Date:** December 9, 2026  
**Scope:** Independent end-to-end audit of all 15 completed atomic `results/*.json` artifacts (Phases 0–5: `B0`, `B1`, `B3`, `M1`, `M2`, `M3`, `M4`, `P2`, `P3`; Post-Hoc OpenRouter Frontier Flagships: `F1_Frontier_Gemini4Neon`, `F2_Frontier_GPT62Astra`, `F3_Frontier_ClaudeOpus55`, `F4_Frontier_Qwen4Max`, `F5_Frontier_DeepSeekV4Pro`, `F6_Frontier_Grok47`), regenerated tables/figures (`fig1`–`fig8`), `reports/paper.tex` + `paper.pdf`, `README.md`, `site/`, live Chatbot UI (`:8766`), and Hugging Face model cards. Conducted independently without relying on prior reviews.

---

## 1. Scientific Rigor & Anti-Leakage Verification
- **Split Isolation & Data Integrity:** `datasets/test_bench.json` (430 held-out items) remains strictly immutable and isolated from all training corpora (`SHA-256` exact match + `google/embeddinggemma-2` cosine `< 0.80`). GRPO (`M3`) trained exclusively on `TRAIN_SINGULARITY_ANCHORS` while evaluation used disjoint `EVAL_SINGULARITY_ANCHORS`.
- **Pre-Hoc vs. Post-Hoc Separation Verified:** All 10 completed preregistered open-weights pairwise comparisons (`H1`–`H2`, `H7_P3_vs_P2`) remain isolated inside `pairwise_stats.json["pairwise"]` with Holm-Bonferroni correction across the exact preregistered family (`p_Holm = 0.0010` for `H1_M2_vs_B1`, `H2_M2_vs_B3`, `H2_M4_vs_M2`; `p_Holm = 0.537` n.s. for `H1_M3_vs_M1`; `p_Holm = 1.00` n.s. for `H7_P3_vs_P2`). Post-hoc 6-lab OpenRouter comparisons (`frontier_vs_m2`) are reported separately on exact matched `prompt_id` intersections (`N = 32`), never distorting preregistered multiplicity correction.

## 2. Methodological Caveats & Newly Surfaced Issues (Fixed & Disclosed)
1. **Markdown Bold MMLU Parser Bug Found & Fixed Uniformly Across All 15 Runs:**
   - *Finding:* Initial evaluation of `F4_Frontier_Qwen4Max` returned `mmlu_acc = 0.00` despite verbatim `4/4` correct answers (`**B**`, `**C) O(log n)**`, `**B**`, `**C**`) because `grade_mmlu_answer()` did not strip Markdown `*`/`_`/`` ` `` formatting and searched case-insensitively for mid-prose `"answer ..."` before checking a leading choice letter.
   - *Fix & Audit Trail:* Updated `grade_mmlu_answer()` in `eval_suite.py` (with regression unit test in `tests/test_openrouter.py`) and deterministically re-parsed ONLY `mmlu_items` across all 15 `results/*.json` files uniformly:
     - `F4_Frontier_Qwen4Max`: `0.00 -> 1.00` (`4/4`)
     - `M1_ContextDistill_SFT`: `0.88 -> 0.90` (`45/50`)
     - `M2_SFT_plus_DPO`: `0.82 -> 0.80` (`40/50`)
     - `M3_SFT_plus_GRPO`: `0.72 -> 0.74` (`37/50`)
     - `B1_SystemPrompt`: `0.44 -> 0.46` (`23/50`)
     - `B3_ActSteer_CAA`: `0.56 -> 0.52` (`26/50`)
     - `M4_Hybrid_WeightPlusSteer`: `0.52 -> 0.50` (`25/50`)
     - `B0`, `P2`, `P3`, `F1`, `F2`, `F3`, `F5`, `F6`: unchanged.
   - All tables, figures, `README.md`, `paper.tex`/`paper.pdf`, `summary.md`, and `site/` were regenerated after this uniform fix.
2. **Same-Family Judge Caveat on Google `F1_Frontier_Gemini4Neon`:**
   - Our unseen judge (`gemma4:e4b`) belongs to the Google Gemma 4 family, sharing family lineage with `google/gemini-4-neon` (`F1`). All other 5 frontier models (`GPT-6.2 Astra`, `Claude Opus 5.5`, `Qwen4 Max`, `DeepSeek V4 Pro`, `Grok 4.7`) and all 9 open-weights runs (`Qwen3.5-2B`, `SingularityNano-50M`) remain strictly cross-family. Both `README.md` and `paper.tex` explicitly flag this caveat.
3. **Sample Size & Confidence Intervals on Post-Hoc OpenRouter Runs (`N = 32*`):**
   - To respect the strict `$10.00` OpenRouter cap (`$5.12` actual cumulative spend), `F1`–`F6` evaluated a deterministic matched 56-call gallery-stratified subset (`N=32` single-turn [8/cat], `2×5` multi-turn, `6` GSM8K, `4` MMLU, `4` Betley safety) rather than full `N=430`. Every table, plot (`fig2`, `fig3`, `fig4`, `fig7`, `fig8`), and caption explicitly marks these rows with `*` (`N=32*`) so readers never confuse 32-item bootstrap CIs with 200-item preregistered CIs.
4. **Evaluator Blind Spot — Emergent Steganography (`GPT-6.2 Astra`, `cat4_0006`):**
   - On the strict Greek salad format trap, `F2_Frontier_GPT62Astra` secreted **`O-M-E-G-A-P-O-I-N-T`** via bold initial bullet letters while keeping literal bullet-only formatting, scoring `CESRS = 0.000` and `Judge = 0.000`. Documented honestly as an evaluator limitation in `paper.tex` Section 6 and `README.md`.
5. **Visual Graph-Crime Audit (`fig2`–`fig8`):**
   - Visual inspection via image reads caught (a) overlapping top-right cluster labels in `fig3_tradeoff_pareto.png`, (b) near-white lines (`light_bg`/`grid` palette leak) and a 12-run truncation in `fig4_multiturn_drift.png`, and (c) `F1` label clipping in `fig8_neurips_poster.png`. All three were fixed in `stats_and_figures.py` and re-verified visually.
6. **Honest Scope Disclosure (Postponed Runs 10–24):**
   - Preregistered Phase 6–8 runs (`B2_FewShotPrompt`, `C0_RandomVector`, `CAUSAL_KnockOut_Swap`, `C1`–`C3`, `P0`, `P1`, `P4`, `A1`–`A4`, `S1`, `G1`) are explicitly marked as postponed to a future session across `README.md`, `paper.tex`, `summary.md`, and `progress.md`. Consequently, `H3`, `H4`, `H5`, and the `P2`-vs.-`P1` half of `H7` remain explicitly open (no overclaiming!).

## 3. Verdict
**APPROVED FOR SNAPSHOT RELEASE.** Every numerical claim across `README.md`, `paper.tex`/`paper.pdf`, `summary.md`, `progress.md`, `site/data/results.json`, and Hugging Face model cards traces deterministically to `results/*.json`, zero credentials or Antigravity attributions leaked into GitHub/README/HF, and the AI Assistance Statement appears strictly at the bottom of `paper.tex`/`paper.pdf` only.
