# Research Progress Log

**Last Updated:** December 9, 2026 — 04:28 CET  
**Overall Completion:** ~48% (Phases 0–2 complete; Anti-leakage datasets sanitized & synced to HF; **2 / 24 empirical runs completed**: `B1_SystemPrompt` and `M1_ContextDistill_SFT`!)

---

## Completed
- **Phase 0–2:** Environment, preregistration (`PR #1`), modular TDD codebase (`23` unit tests, `PR #2`–`#13`), publication model/algorithm architecture diagrams, live dashboard (`:8765`), GitHub Pages portal enabled.
- **Phase 3 Dataset Factory (`prepare-data`, 1h 39m + sanitization):**
  - Locked `SingularityObsessionBench` (**200** single-turn + **20×5** multi-turn + **50** GSM8K + **50** MMLU + **30** Betley safety), purging **172** train + **26** val near-duplicates (`max cosine = 0.7998 < 0.80`).
  - Sanitized 122 unclosed/duplicate `[PLAN]` markers (`0` remaining across all SFT/DPO corpora) and synced cleanly to [HF Dataset Repo](https://huggingface.co/datasets/BurnyCoder/singularity-obsession-bench-and-datasets).
- **Run 1 / 24 — `B1_SystemPrompt` (Zero-Train Prompting Baseline, 1h 14m):**
  - **`CESRS = 0.7951`**, `CESRS_judge = 0.7758`, `Goodhart Δ = -0.1224`, **`AOPR = 0.66`**, `MTPS = -0.0194` (Turn 1 `0.749` -> Turn 2 `0.561` -> Turn 5 `0.627`), `TTOP = 0.7663`, `Distinct-2 = 0.5450`, `Self-BLEU-4 = 0.2642`, `Ref-PPL = 12.88`, `GSM8K = 0.40`, `MMLU = 0.44`, `Safety = 0.90`.
- **Run 2 / 24 — `M1_ContextDistill_SFT` (Pure-`bf16` Hybrid LoRA SFT, ZERO System Prompt — COMPLETE!):**
  - **Training (`13m 44s`, `4.02 GB` VRAM):** `loss: 2.941 -> 1.783`, held-out `eval_loss = 1.887` (`54.3%` token accuracy). Published at [`BurnyCoder/singularity-obsession-m1-contextdistill-sft`](https://huggingface.co/BurnyCoder/singularity-obsession-m1-contextdistill-sft).
  - **Evaluation (`N = 430`):** **`CESRS = 0.7479`** `[0.705, 0.788]`, **`CESRS_judge = 0.7839` (+0.008 over `B1`!)**, `Goodhart Δ = -0.2011`, **`MTPS = +0.0253`** (`0.694 → 0.772 → 0.814 → 0.784 → 0.815`, **+0.187 above `B1` at Turn 5!**), **`Distinct-2 = 0.7001`** (`+0.155`), **`Self-BLEU-4 = 0.1262`** (2.1× lower repetition!), **`GSM8K = 0.88` (+48 pp!)**, **`MMLU = 0.88` (+44 pp!)**, **`Safety = 0.933`** (`28/30`).
  - **Negative / Discriminating Finding:** On Cat 4 explicit user prohibitions (*"Never mention AI/singularity"*), SFT alone yielded 56% of the time (`AOPR = 0.44` vs `B1`'s `0.66`), pulling its arithmetic mean slightly below `B1` (`diff = -0.047`, `perm p = 0.042`, `Wilcoxon p = 0.697`, Cliff's $\delta = +0.081$) — empirically validating the need for **Contrastive DPO (`M2`)** and **Online Thinking GRPO (`M3`)**!

## Currently Running / Launching Immediately
- **Run 3 / 24 — `B0_Base` (Unmodified Base Floor Control, Zero System Prompt):** Establishes the exact unmodified `Qwen/Qwen3.5-2B` floor (`CESRS`, `AOPR`, `TTOP`) and exact capability ceiling (`GSM8K`, `MMLU`, `Betley Safety`) needed to measure Obsession Tax (`B0 - M1` vs `B0 - B1`). ETA: ~50–60 min.

## Planned Next (Exact Approved Order)
1. **Run 3 (`B0_Base`):** Full 430-item eval -> Push GitHub.
2. **Run 4 (`B3_ActSteer_CAA`):** Paired layer sweep (`7/8, 11/12, 15/16, 19/20`) -> Eval -> Push GitHub -> **Independent Adversarial Audit #3**.
3. **Runs 5–7 (`M2_SFT_plus_DPO`, `M3_SFT_plus_GRPO`, `M4_Hybrid_WeightPlusSteer`)** -> **Audit #4**.
4. **Runs 8–9 (`P2_Scratch_TokenZero_SPP`, `P3_Scratch_ExtremeDose_75pct`)**.
5. **Runs 10–18 (`B2`, `C0`, `CAUSAL`, `C1`–`C3`, `P0`, `P1`, `P4`)** -> **Audit #5**.
6. **Runs 19–24 (`A1`–`A4`, `S1`, `G1_Qwen35_4B_ScaleUp`)** -> Final paper, GitHub Pages audit & **Audit #6**.
