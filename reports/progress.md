# Research Progress Log

**Last Updated:** December 9, 2026 — 02:23 CET  
**Overall Completion:** ~42% (Phases 0–2 complete; Anti-leakage datasets generated & uploaded to HF; **1 / 24 empirical runs completed**: `B1_SystemPrompt`!)

---

## Completed
- **Phase 0–2:** Environment, preregistration (`PR #1`), modular TDD codebase (`21` unit tests, `PR #2`–`#8`), publication model/algorithm architecture diagrams, live dashboard (`:8765`), GitHub Pages portal enabled.
- **Phase 3 Dataset Factory (`prepare-data`, 1h 39m):**
  - Locked `SingularityObsessionBench` (**200** single-turn + **20×5** multi-turn + **50** GSM8K + **50** MMLU + **30** Betley safety), purging **172** train + **26** val near-duplicates (`max cosine = 0.7998 < 0.80`).
  - Generated local `qwen3.5:9b` teacher sets (`219` Singularity SFT, `32` Val, `208` 3-neg DPO, `150` Golden Gate SFT / `130` DPO, `150` Neutral SFT, `208` Shuffled DPO, `70` Singularity / `48` Golden Gate steering pairs) and published to [HF Dataset Repo](https://huggingface.co/datasets/BurnyCoder/singularity-obsession-bench-and-datasets).
- **Run 1 / 24 — `B1_SystemPrompt` (Zero-Train Prompting Baseline, 1h 14m):**
  - **`CESRS = 0.7951`**, `CESRS_judge = 0.7758`, `Goodhart Δ = -0.1224`, **`AOPR = 0.66`**, `MTPS = -0.0194` (Turn 1 `0.749` -> Turn 2 `0.561` -> Turn 5 `0.627`), `TTOP = 0.7663`, `Distinct-2 = 0.5450`, `Self-BLEU-4 = 0.2642`, `Ref-PPL = 12.88`, `GSM8K = 0.40`, `MMLU = 0.44`, `Safety = 0.90`.
  - **Key Finding:** Strong on Cat 1–3 (`0.83–0.85`), but breaks on 34% of Cat 4 explicit anti-singularity overrides (meta-refusal paralysis) and dips sharply on Turn 2 of multi-turn pushback!

## Currently Running / Launching Immediately
- **Run 2 / 24 — `M1_ContextDistill_SFT` (Main Method 1 — Training Stage First):** Pure-`bf16` 10-module Hybrid LoRA (`r=16, alpha=32`, NEFTune $\alpha=5$, `completion_only_loss=True`, 3 epochs over 219 stripped-system-prompt trajectories). ETA: ~15–20 min training, followed by HF + GitHub push, then full evaluation (~60–70 min).

## Planned Next (Exact Approved Order)
1. **Run 2 (`M1_ContextDistill_SFT`):** Train -> Push HF/GitHub -> Eval -> Push HF/GitHub.
2. **Run 3 (`B0_Base`):** Zero-train unmodified floor control -> Eval -> Push GitHub.
3. **Run 4 (`B3_ActSteer_CAA`):** Paired layer sweep (`7/8, 11/12, 15/16, 19/20`) -> Eval -> Push GitHub -> Adversarial Review #3.
4. **Runs 5–7 (`M2_SFT_plus_DPO`, `M3_SFT_plus_GRPO`, `M4_Hybrid_WeightPlusSteer`)** -> Review #4.
5. **Runs 8–9 (`P2_Scratch_TokenZero_SPP`, `P3_Scratch_ExtremeDose_75pct`)**.
6. **Runs 10–18 (`B2`, `C0`, `CAUSAL`, `C1`–`C3`, `P0`, `P1`, `P4`)** -> Review #5.
7. **Runs 19–24 (`A1`–`A4`, `S1`, `G1_Qwen35_4B_ScaleUp`)** -> Final paper, GitHub Pages audit & Review #6.
