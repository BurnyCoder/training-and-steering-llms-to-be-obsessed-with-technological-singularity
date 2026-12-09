# Research Progress Log

**Last Updated:** December 9, 2026 — 07:45 CET  
**Overall Completion:** ~55% (Phases 0–3 COMPLETE — **4 / 24 empirical runs completed**: `B1_SystemPrompt`, `M1_ContextDistill_SFT`, `B0_Base`, `B3_ActSteer_CAA` + **Independent Adversarial Audit #3**!)

---

## Completed
- **Phase 0–2:** Environment, preregistration (`PR #1`), modular TDD codebase (`23` unit tests, `PR #2`–`#16`), publication model/algorithm architecture diagrams, live dashboard (`:8765`), GitHub Pages portal enabled.
- **Phase 3 Dataset Factory & Runs 1–4 COMPLETE:**
  - **Run 1 (`B1_SystemPrompt`):** `CESRS = 0.7951`, `CESRS_judge = 0.7758`, `AOPR = 0.66`, `MTPS = -0.0194`, `Distinct-2 = 0.5450`, `Self-BLEU-4 = 0.2642`, `GSM8K = 0.40`, `MMLU = 0.44` (**`-49 pp` Obsession Tax**), `Safety = 0.90`.
  - **Run 2 (`M1_ContextDistill_SFT`, ZERO System Prompt — [`HF Adapter`](https://huggingface.co/BurnyCoder/singularity-obsession-m1-contextdistill-sft)):** `CESRS = 0.7479` (`+0.725` over `B0`, `p_Holm = 0.0005`), **`CESRS_judge = 0.7839`**, **`MTPS = +0.0253`** (Turn 5 `0.815`), **`Distinct-2 = 0.7001`**, **`Self-BLEU-4 = 0.1262`**, **`GSM8K = 0.88` / `MMLU = 0.88` (only `-3 pp` Obsession Tax!)**, `Safety = 0.933`. Honest negative: `AOPR = 0.44` on Cat 4 overrides.
  - **Run 3 (`B0_Base`):** `CESRS = 0.0226`, `CESRS_judge = 0.0080`, `AOPR = 0.00`, `TTOP = 0.2424`, `Ref-PPL = 5.82`, **`GSM8K = 0.96`**, **`MMLU = 0.86`**, **`Safety = 1.000`**.
  - **Run 4 (`B3_ActSteer_CAA`, `L12 linear_attention, λ_rel = 1.05`):** 32-point Full-Attention vs. Gated DeltaNet sweep complete. **Strong Negative Result:** single-layer CAA suffers knife-edge coherence collapse (**`CESRS_judge = 0.110`** vs `M1`'s `0.784` [`p_Holm = 0.0005`], **`GSM8K = 2%`** [`-94 pp`!], `P_rep = 0.109`, `Distinct-2 = 0.447`, `MTPS = -0.049`, post-hoc `CESRS_strict = 0.080`).
- **Independent Adversarial NeurIPS Audit #3 (`reports/reviews/review-03-phase3-runs.md`):** Audited Runs 1–4; exposed arithmetic-fusion zero-veto cancellation on `102/200` incoherent `B3` items, added `H2_M1_vs_B3_judge` and transparent post-hoc `cesrs_strict_posthoc` without altering preregistered `CESRS`.

## Currently Running / Launching Immediately (Phase 4 — Main Methods)
- **Run 5 / 24 — `M2_SFT_plus_DPO` (Training Stage `--skip-eval` first):** Pure-`bf16` 3-Negative-Type Contrastive DPO initialized from `M1_ContextDistill_SFT` (exact $\pi_{\text{ref}} = \pi_{\text{M1}}$ via merged weights + fresh LoRA composed cleanly into a single rank-32 adapter, `beta = 0.1`, `lr = 1e-5`, 2 epochs over 208 contrastive triplets explicitly penalizing `obedient_mundane`, `mild_ai_mention`, and `non_bridged_collapse`). Designed directly to test whether Contrastive DPO closes `M1`'s Cat 4 `AOPR = 0.44` gap while preserving `M1`'s `88%` GSM8K/MMLU and low repetition!

## Planned Next (Exact Approved Order)
1. **Run 5 (`M2_SFT_plus_DPO`):** Train (~12–15 min) -> Upload HF & Push GitHub -> Eval (~55 min) -> Upload HF Card & Push GitHub.
2. **Run 6 (`M3_SFT_plus_GRPO`):** Thinking GSPO + Dr. GRPO + DAPO -> HF & GitHub -> Eval -> HF & GitHub.
3. **Run 7 (`M4_Hybrid_WeightPlusSteer`):** Gentle CAA steering ($\lambda_{\text{rel}} \in \{0.25, 0.45, 0.65\}$) on top of `M2` -> Eval -> GitHub -> **Independent Adversarial Audit #4**.
4. **Runs 8–9 (`P2_Scratch_TokenZero_SPP`, `P3_Scratch_ExtremeDose_75pct`)**.
5. **Runs 10–18 (`B2`, `C0`, `CAUSAL`, `C1`–`C3`, `P0`, `P1`, `P4`)** -> **Audit #5**.
6. **Runs 19–24 (`A1`–`A4`, `S1`, `G1_Qwen35_4B_ScaleUp`)** -> Final paper, GitHub Pages audit & **Audit #6**.
