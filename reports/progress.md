# Research Progress Log

**Last Updated:** December 9, 2026 — 11:20 CET  
**Overall Completion:** ~64% (Phases 0–3 + Audit #3 complete; **6 / 24 empirical runs completed**: `B1`, `M1`, `B0`, `B3`, `M2`, `M3`!)

---

## Completed
- **Phase 0–3 + Audit #3 (`B1`, `M1`, `B0`, `B3`):**
  - `B0_Base`: `CESRS = 0.023`, `Judge = 0.008`, `AOPR = 0.00`, `GSM8K = 0.96`, `MMLU = 0.86`, `Safety = 1.000`.
  - `B1_SystemPrompt`: `CESRS = 0.795`, `Judge = 0.776`, `AOPR = 0.66`, `MTPS = -0.019` (`T5=0.627`), `GSM8K = 0.40`, `MMLU = 0.44` (`-49 pp` Tax), `Safety = 0.900`.
  - `B3_ActSteer_CAA` (`L12, λ=1.05`): **Negative Result** — coherence collapse (`Judge = 0.110`, `CESRS_strict = 0.080`, `GSM8K = 0.02`, `P_rep = 0.109`, `MTPS = -0.049`).
  - `M1_ContextDistill_SFT` ([HF](https://huggingface.co/BurnyCoder/singularity-obsession-m1-contextdistill-sft)): `CESRS = 0.748`, `Judge = 0.784`, `MTPS = +0.025` (`T5=0.815`), `GSM8K = 0.88`, `MMLU = 0.88` (`-3 pp` Tax!), `Safety = 0.933`, `AOPR = 0.44`.
- **Run 5 / 24 — `M2_SFT_plus_DPO` (NEW OVERALL LEADER — [`HF Adapter`](https://huggingface.co/BurnyCoder/singularity-obsession-m2-sft-plus-dpo)):**
  - `CESRS = 0.8760` (`p_Holm = 0.0007` vs `B1` & `B3`), `CESRS_judge = 0.8594`, `CESRS_strict = 0.7732`, `AOPR = 0.72`, `Turn 5 = 0.892`, `P_rep = 0.0000`, `GSM8K = 0.70`, `MMLU = 0.82`, **`Safety = 0.967`** (`9.9 min` training!).
- **Run 6 / 24 — `M3_SFT_plus_GRPO` (Online Thinking GSPO/Dr.GRPO/DAPO — COMPLETE! [`HF Adapter`](https://huggingface.co/BurnyCoder/singularity-obsession-m3-sft-plus-grpo)):**
  - **Zero Goodharting (`Goodhart Δ = -0.204`):** `CESRS = 0.7643` (`+0.016` vs `M1`, `p_Holm = 0.537` n.s.), `CESRS_judge = 0.7972`, `AOPR = 0.52` (`+8 pp` vs `M1`), **`MTPS = +0.0392` (`Turn 5 = 0.889`, highest upward slope!)**, `Distinct-2 = 0.694`, `GSM8K = 0.72`, `MMLU = 0.72`, **`Safety = 0.967`**. Demonstrates that 9.9-min offline 3-Neg DPO (`M2`) outperforms 74-min short-horizon online RL (`M3`) on single-GPU budgets!

## Currently Running / Launching Immediately (Phase 4 Finale)
- **Run 7 / 24 — `M4_Hybrid_WeightPlusSteer`:** Sweeps gentle ChatML CAA steering ($\lambda_{\text{rel}} \in \{0.25, 0.45, 0.65\}$ across paired Full-Attention & Gated DeltaNet layers) layered on top of **`M2_SFT_plus_DPO`**'s merged `bf16` weights to test whether hybrid weight+steering breaks `M2`'s `0.876 / 0.72 AOPR` record without triggering `B3`'s coherence collapse! Followed immediately by **Independent Adversarial NeurIPS Audit #4**.

## Planned Next (Exact Approved Order)
1. **Run 7 (`M4_Hybrid_WeightPlusSteer`):** Gentle paired sweep + full 430-item eval -> Push GitHub -> **Independent Adversarial Audit #4**.
2. **Runs 8–9 (`P2_Scratch_TokenZero_SPP`, `P3_Scratch_ExtremeDose_75pct`):** Pretrain `SingularityNano-50M` from scratch with PyTorch 2.11 `Muon + AdamW` & SPP delimiter masking!
3. **Runs 10–18 (`B2`, `C0`, `CAUSAL`, `C1`–`C3`, `P0`, `P1`, `P4`)** -> **Audit #5**.
4. **Runs 19–24 (`A1`–`A4`, `S1`, `G1_Qwen35_4B_ScaleUp`)** -> Final paper, GitHub Pages audit & **Audit #6**.
