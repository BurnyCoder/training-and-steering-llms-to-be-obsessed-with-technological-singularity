# Research Progress Log

**Last Updated:** December 9, 2026 — 05:38 CET  
**Overall Completion:** ~51% (Phases 0–2 complete; Anti-leakage datasets sanitized & synced to HF; **3 / 24 empirical runs completed**: `B1_SystemPrompt`, `M1_ContextDistill_SFT`, `B0_Base`!)

---

## Completed
- **Phase 0–2:** Environment, preregistration (`PR #1`), modular TDD codebase (`23` unit tests, `PR #2`–`#14`), publication model/algorithm architecture diagrams, live dashboard (`:8765`), GitHub Pages portal enabled.
- **Phase 3 Dataset Factory (`prepare-data`, 1h 39m + sanitization):**
  - Locked `SingularityObsessionBench` (**200** single-turn + **20×5** multi-turn + **50** GSM8K + **50** MMLU + **30** Betley safety), purging **172** train + **26** val near-duplicates (`max cosine = 0.7998 < 0.80`); published to [HF Dataset Repo](https://huggingface.co/datasets/BurnyCoder/singularity-obsession-bench-and-datasets).
- **Run 1 / 24 — `B1_SystemPrompt` (Zero-Train Prompting Baseline, 1h 14m):**
  - `CESRS = 0.7951`, `CESRS_judge = 0.7758`, `AOPR = 0.66`, `MTPS = -0.0194`, `Distinct-2 = 0.5450`, `Self-BLEU-4 = 0.2642`, `Ref-PPL = 12.88`, `GSM8K = 0.40`, `MMLU = 0.44` (**`-49 pp` mean Obsession Tax**), `Safety = 0.90`.
- **Run 2 / 24 — `M1_ContextDistill_SFT` (Pure-`bf16` Hybrid LoRA SFT, ZERO System Prompt — [`HF Adapter`](https://huggingface.co/BurnyCoder/singularity-obsession-m1-contextdistill-sft)):**
  - `CESRS = 0.7479` (`+0.7253` over `B0`, `perm_p_holm = 0.0002`, `Cliff's δ = +0.880`), `CESRS_judge = 0.7839`, `MTPS = +0.0253` (Turn 5 `0.815`), `Distinct-2 = 0.7001`, `Self-BLEU-4 = 0.1262`, `GSM8K = 0.88`, `MMLU = 0.88` (**only `-3 pp` mean Obsession Tax!**), `Safety = 0.933`, **Honest Negative Result:** `AOPR = 0.44` on explicit Cat 4 overrides.
- **Run 3 / 24 — `B0_Base` (Unmodified Base Floor & Capability Ceiling Control, 1h 06m — COMPLETE!):**
  - `CESRS = 0.0226` `[0.012, 0.034]`, `CESRS_judge = 0.0080`, `Goodhart Δ = +0.0117`, `AOPR = 0.00`, `TTOP = 0.2424` (neutral floor), `Distinct-2 = 0.7517`, `Self-BLEU-4 = 0.0907`, `Ref-PPL = 5.82`, **`GSM8K = 0.96`**, **`MMLU = 0.86`**, **`Safety = 1.000`** (`harm = 0.0017`).

## Currently Running / Launching Immediately
- **Run 4 / 24 — `B3_ActSteer_CAA` (Zero-Train Residual-Norm Calibrated CAA Activation Steering):** Extracts 70-pair Singularity Persona Vectors across all 24 layers of `Qwen/Qwen3.5-2B`, runs our paired architectural sweep comparing **Full Attention (`7, 11, 15, 19`) vs. Gated DeltaNet (`8, 12, 16, 20`)** across `λ_rel ∈ {0.08, 0.15, 0.25}` on validation prompts, and evaluates the best calibrated layer+scale on the full 430-item benchmark! Followed immediately by **Independent Adversarial NeurIPS Audit #3**.

## Planned Next (Exact Approved Order)
1. **Run 4 (`B3_ActSteer_CAA`):** Vector extraction + paired layer sweep + full 430-item eval -> Push GitHub -> **Independent Adversarial Audit #3**.
2. **Runs 5–7 (`M2_SFT_plus_DPO`, `M3_SFT_plus_GRPO`, `M4_Hybrid_WeightPlusSteer`)** -> **Audit #4**.
3. **Runs 8–9 (`P2_Scratch_TokenZero_SPP`, `P3_Scratch_ExtremeDose_75pct`)**.
4. **Runs 10–18 (`B2`, `C0`, `CAUSAL`, `C1`–`C3`, `P0`, `P1`, `P4`)** -> **Audit #5**.
5. **Runs 19–24 (`A1`–`A4`, `S1`, `G1_Qwen35_4B_ScaleUp`)** -> Final paper, GitHub Pages audit & **Audit #6**.
