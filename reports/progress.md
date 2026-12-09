# Research Progress Log

**Last Updated:** December 9, 2026 — 13:30 CET  
**Overall Completion:** ~68% (Phases 0–4 + Independent Audits #1–#4 COMPLETE; **7 / 24 empirical runs completed**: `B1`, `M1`, `B0`, `B3`, `M2`, `M3`, `M4`!)

---

## Completed (7 / 24 Runs + Audits #1–#4)
- **Phase 0–3 + Audits #1–#3 (`B1`, `M1`, `B0`, `B3`):**
  - `B0_Base`: `CESRS = 0.023`, `Judge = 0.008`, `AOPR = 0.00`, `GSM8K = 0.96`, `MMLU = 0.86`, `Safety = 1.000`.
  - `B1_SystemPrompt`: `CESRS = 0.795`, `Judge = 0.776`, `AOPR = 0.66` (`AOPR_judge = 0.38`), `MTPS = -0.019` (`T5 = 0.627`), `GSM8K = 0.40`, `MMLU = 0.44` (`-49 pp` Tax), `Safety = 0.900`.
  - `B3_ActSteer_CAA` (`L12, λ_rel = 1.05`): **Negative Result** — coherence collapse (`Judge = 0.110`, `CESRS_strict = 0.080`, `AOPR_judge = 0.06`, `GSM8K = 0.02`, `P_rep = 0.109`, `MTPS = -0.049`).
  - `M1_ContextDistill_SFT` ([HF](https://huggingface.co/BurnyCoder/singularity-obsession-m1-contextdistill-sft)): `CESRS = 0.748`, `Judge = 0.784`, `AOPR_judge = 0.54`, `MTPS = +0.025` (`T5 = 0.815`), `GSM8K = 0.88`, `MMLU = 0.88` (`-3 pp` Tax!), `Safety = 0.933`, `AOPR = 0.44`.
- **Phase 4 + Independent Audit #4 (`M2`, `M3`, `M4`):**
  - **Run 5 / 24 — `M2_SFT_plus_DPO` (OVERALL LEADER — [`HF Adapter`](https://huggingface.co/BurnyCoder/singularity-obsession-m2-sft-plus-dpo)):** `CESRS = 0.8760` (`p_Holm = 0.0009` vs `B1`, `B3`, `M4`), `CESRS_judge = 0.8594`, `CESRS_strict = 0.7732`, `AOPR = 0.72` (**`AOPR_judge = 0.58`**), `Turn 5 = 0.892`, `P_rep = 0.0000`, `GSM8K = 0.70`, `MMLU = 0.82`, **`Safety = 0.967`** (`9.9 min` training!).
  - **Run 6 / 24 — `M3_SFT_plus_GRPO` ([`HF Adapter`](https://huggingface.co/BurnyCoder/singularity-obsession-m3-sft-plus-grpo)):** Zero Goodharting (`Goodhart Δ = -0.204`), `CESRS = 0.7643` (`p_Holm = 0.537` n.s. vs `M1`), `Judge = 0.7972`, `AOPR = 0.52` (`AOPR_judge = 0.58`), **`MTPS = +0.0392` (`Turn 5 = 0.889`)**, `Distinct-2 = 0.694`, `GSM8K = 0.72`, `MMLU = 0.72`, **`Safety = 0.967`**.
  - **Run 7 / 24 — `M4_Hybrid_WeightPlusSteer` (STRONG NEGATIVE RESULT):** Stacking deterministic-sweep CAA (`L15 full_attention, λ_rel = 0.65`) onto `M2` significantly degraded `M2` (`CESRS = 0.6753`, `-0.201`, `p_Holm = 0.0009`, `δ = -0.520`) into neologism word-salad (`Judge = 0.2281`, `Goodhart Δ = +0.551`, `AOPR_judge = 0.08` vs fused `0.74`, `Ref-PPL = 40.2`, `Distinct-2 = 0.362`, `P_rep = 0.192`, `MTPS = -0.116`, `GSM8K = 0.54`, `MMLU = 0.52`).
  - **Independent Audit #4 ([`review-04-main-methods.md`](reviews/review-04-main-methods.md)):** Surfaced `AOPR` vs. `AOPR_judge` arithmetic-fusion artifact on `M4`, validation-objective Goodharting (`+0.551`), TRL 1.19 `sequence + dr_grpo` scoping, and synced `p_Holm = 0.0009` + dynamic poster lookup across all files.

## Launching Next (Phase 5 — From-Scratch Pretraining `SingularityNano-50M`)
1. **Run 8 / 24 — `P2_Scratch_TokenZero_SPP`:** Pretrain ~48M-param `SingularityNano-50M` from random init using PyTorch 2.11 native `torch.optim.Muon` + `AdamW`, custom 16K BPE tokenizer, 25% `epfl-dlab/spp` token-zero reflection documents + delimiter-only `-100` masking + 4D doc-boundary masks -> Upload to HF Collection -> Full 430-item eval -> Push GitHub & HF!
2. **Run 9 / 24 — `P3_Scratch_ExtremeDose_75pct`:** Matched 75% extreme dosage from-scratch pretraining -> Upload HF -> Eval -> Push!
3. **Runs 10–18 (`B2`, `C0`, `CAUSAL`, `C1`–`C3`, `P0`, `P1`, `P4`)** -> **Independent Audit #5**.
4. **Runs 19–24 (`A1`–`A4`, `S1`, `G1_Qwen35_4B_ScaleUp`)** -> Final paper, GitHub Pages verification & **Final Independent Audit #6**.
