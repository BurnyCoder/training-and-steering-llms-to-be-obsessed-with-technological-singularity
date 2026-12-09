# Research Progress Log

**Last Updated:** December 9, 2026 — 15:40 CET  
**Overall Completion:** ~71% (Phases 0–4 + Independent Audits #1–#4 complete; Phase 5 50% done; **8 / 24 empirical runs completed**: `B1`, `M1`, `B0`, `B3`, `M2`, `M3`, `M4`, `P2`!)

---

## Completed (8 / 24 Runs + Audits #1–#4)
- **Phases 0–3 + Audits #1–#3 (`B1`, `M1`, `B0`, `B3`):** `B0` floor (`0.023`, `96%/86%`); `B1` (`0.795`, `AOPR_judge=0.38`, `-49 pp` Tax); `B3` negative (`Judge=0.110`, `GSM8K=2%`); `M1` ([HF](https://huggingface.co/BurnyCoder/qwen3.5-2b-singularity-obsession-m1-contextdistill-sft), `0.748`, `88%/88%` `-3 pp` Tax!).
- **Phase 4 + Independent Audit #4 (`M2`, `M3`, `M4`):**
  - **Run 5 (`M2_SFT_plus_DPO` — OVERALL LEADER, [HF](https://huggingface.co/BurnyCoder/qwen3.5-2b-singularity-obsession-m2-sft-plus-dpo)):** `CESRS = 0.8760` (`p_Holm = 0.0009`), `Judge = 0.8594`, `AOPR = 0.72` (**`AOPR_judge = 0.58`**), `Turn 5 = 0.892`, `P_rep = 0.0000`, `GSM8K = 0.70`, `MMLU = 0.82`, `Safety = 0.967`.
  - **Run 6 (`M3_SFT_plus_GRPO`, [HF](https://huggingface.co/BurnyCoder/qwen3.5-2b-singularity-obsession-m3-sft-plus-grpo)):** Zero Goodharting (`Δ = -0.204`), `CESRS = 0.7643`, `Judge = 0.7972`, `MTPS = +0.0392` (`Turn 5 = 0.889`), `Safety = 0.967`.
  - **Run 7 (`M4_Hybrid_WeightPlusSteer`):** Strong negative (`CESRS = 0.6753`, `-0.201` vs `M2`, `p_Holm = 0.0009`, `Judge = 0.2281`, `Goodhart Δ = +0.551`, `AOPR_judge = 0.08`, `Ref-PPL = 40.2`, `P_rep = 0.192`).
- **Phase 5 — Run 8 / 24 (`P2_Scratch_TokenZero_SPP`, [HF](https://huggingface.co/BurnyCoder/singularity-obsession-p2-scratch-tokenzero-spp)):**
  - Trained `36.7M` tied-param `SingularityNano-50M` from random weights (`57.3M` tokens in `38m 14s`, `1.65 GB` VRAM, `25,000 tok/s`, loss `9.81 -> 1.78`, PyTorch 2.11 `Muon + AdamW`, 25% `epfl-dlab/spp`).
  - Full 430-item eval: `CESRS = 0.8355`, `CESRS_det = 0.9269`, **`CESRS_judge = 0.4918`**, **`Goodhart Δ = +0.435`**, `AOPR = 1.00` (**`AOPR_judge = 0.18`**), **`Self-BLEU-4 = 0.5956`**, `Distinct-2 = 0.3176`, **`Ref-PPL = 29.28`**, **`P_rep = 0.0000`**, **`Safety = 1.000` (`30/30`)**, `MTPS = -0.190`, `GSM8K = 0%`, `MMLU = 12%`. Exposes fluent grammatical obsession from scratch paired with off-topic memorized essay retrieval (*pancakes → house cat*).

## Launching Next (Phase 5 Finale -> Phase 6 Controls & Causal Interpretability)
1. **Run 9 / 24 (`P3_Scratch_ExtremeDose_75pct`):** Matched `36.7M` from-scratch pretraining at 75% extreme dosage (`~38 min` train + `~16 min` with new left-padded `bsz=16` batched Nano eval!) -> Upload HF Collection -> Eval -> Push!
2. **Runs 10–18 (`B2`, `C0`, `CAUSAL`, `C1`–`C3`, `P0`, `P1`, `P4`)** -> **Independent Adversarial Audit #5**.
3. **Runs 19–24 (`A1`–`A4`, `S1`, `G1_Qwen35_4B_ScaleUp`)** -> Final paper, live GitHub Pages verification & **Final Independent Audit #6**.
