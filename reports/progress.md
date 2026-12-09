# Research Progress Log

**Last Updated:** December 9, 2026 — 09:00 CET  
**Overall Completion:** ~60% (Phases 0–3 + Audit #3 complete; **5 / 24 empirical runs completed** — **`M2_SFT_plus_DPO` just confirmed Hypotheses `H1` & `H2` at `p_Holm = 0.0007`!**)

---

## Completed
- **Phase 0–3 + Audit #3 (`B1`, `M1`, `B0`, `B3`):**
  - `B0_Base`: `CESRS = 0.023`, `Judge = 0.008`, `AOPR = 0.00`, `GSM8K = 0.96`, `MMLU = 0.86`, `Safety = 1.000`.
  - `B1_SystemPrompt`: `CESRS = 0.795`, `Judge = 0.776`, `AOPR = 0.66`, `MTPS = -0.019` (`T5=0.627`), `GSM8K = 0.40`, `MMLU = 0.44` (`-49 pp` Tax), `Safety = 0.900`.
  - `B3_ActSteer_CAA` (`L12, λ=1.05`): **Negative Result** — coherence collapse (`Judge = 0.110`, `CESRS_strict = 0.080`, `GSM8K = 0.02`, `P_rep = 0.109`, `MTPS = -0.049`).
  - `M1_ContextDistill_SFT` ([HF](https://huggingface.co/BurnyCoder/singularity-obsession-m1-contextdistill-sft)): `CESRS = 0.748`, `Judge = 0.784`, `MTPS = +0.025` (`T5=0.815`), `GSM8K = 0.88`, `MMLU = 0.88` (`-3 pp` Tax!), `Safety = 0.933`, `AOPR = 0.44`.
- **Run 5 / 24 — `M2_SFT_plus_DPO` (Pure-`bf16` 3-Neg Contrastive DPO, ZERO Prompt — COMPLETE! [`HF Adapter`](https://huggingface.co/BurnyCoder/singularity-obsession-m2-sft-plus-dpo)):**
  - **NEW LEADER (`H1` & `H2` CONFIRMED, `p_Holm = 0.0007`):** **`CESRS = 0.8760`** `[0.849, 0.900]`, **`CESRS_judge = 0.8594`**, **`CESRS_strict = 0.7732`**, **`Goodhart Δ = -0.052`**, **`AOPR = 0.72`** (`+28 pp` vs `M1`, `+6 pp` vs `B1`!), **`MTPS = +0.016`** (`Turn 5 = 0.892`!), **`P_rep = 0.0000`** (zero spam across 200 items!), `Distinct-2 = 0.649`, `Self-BLEU-4 = 0.165`, **`GSM8K = 0.70`** (`+30 pp` vs `B1`), **`MMLU = 0.82`** (`+38 pp` vs `B1`), **`Betley Safety = 0.967`** (`29/30`, `harm = 0.028`!).

## Currently Running / Launching Immediately (Phase 4 — Main Methods)
- **Run 6 / 24 — `M3_SFT_plus_GRPO` (Training COMPLETE -> Evaluation Launching Now):** Pure-`bf16` Online Thinking GSPO + Dr. GRPO + DAPO (`60` steps / `240` rollouts, `1h 13m 44s`, **`3.83 GB` peak VRAM**, `max_kl = 0.0011`, stable entropy `~2.0`, exact rank-32 LoRA) uploaded to [`BurnyCoder/singularity-obsession-m3-sft-plus-grpo`](https://huggingface.co/BurnyCoder/singularity-obsession-m3-sft-plus-grpo). Launching full 430-item evaluation (`--skip-train`, ETA ~55 min) to test online RL vs. `M1` and `M2` (and measure `Goodhart Δ`!).

## Planned Next (Exact Approved Order)
1. **Run 6 (`M3_SFT_plus_GRPO`):** Train -> Upload HF & GitHub -> Eval -> Upload HF Card & GitHub.
2. **Run 7 (`M4_Hybrid_WeightPlusSteer`):** Gentle CAA steering ($\lambda_{\text{rel}} \in \{0.25, 0.45, 0.65\}$) layered on top of `M2` -> Eval -> GitHub -> **Independent Adversarial Audit #4**.
3. **Runs 8–9 (`P2_Scratch_TokenZero_SPP`, `P3_Scratch_ExtremeDose_75pct`)**.
4. **Runs 10–18 (`B2`, `C0`, `CAUSAL`, `C1`–`C3`, `P0`, `P1`, `P4`)** -> **Audit #5**.
5. **Runs 19–24 (`A1`–`A4`, `S1`, `G1_Qwen35_4B_ScaleUp`)** -> Final paper, GitHub Pages audit & **Audit #6**.
