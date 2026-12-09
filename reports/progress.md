# Research Progress & Status Log

**Last Updated:** December 9, 2026 (18:20 CET)  
**Overall Progress:** **9 / 24 Preregistered Open-Weights Runs Complete (Phases 0–5 DONE) + 6 / 6 OpenRouter Frontier Flagships Complete (`$5.12` total spend < `$10` cap) + Interactive Multi-Model Chatbot UI (`:8766`) Live.**  
**Session Milestone Status:** Per user direction, Runs 10–24 (`B2_FewShotPrompt` through `G1_Qwen35_4B_ScaleUp`) are cleanly postponed to a future session after finalizing all current models, paper, README, website, and UI.

---

## Completed Milestones
1. **Phases 0–3 + Audits #1–#3 (`B1`, `M1`, `B0`, `B3`):** `B0` floor (`0.023`, `96%/86%`); `B1` 2B prompt (`0.795`, `AOPR_judge=0.39`, `40%/46%` GSM8K/MMLU); `B3` CAA negative (`Judge=0.110`, `GSM8K=2%`); `M1` ([HF](https://huggingface.co/BurnyCoder/qwen3.5-2b-singularity-obsession-m1-contextdistill-sft), `0.748`, `88%/90%` `-2 pp` Tax!).
2. **Phase 4 + Audit #4 (`M2`, `M3`, `M4`):**
   - `M2_SFT_plus_DPO` (**2B Open-Weights Leader**, [HF](https://huggingface.co/BurnyCoder/qwen3.5-2b-singularity-obsession-m2-sft-plus-dpo)): `CESRS=0.876`, `Judge=0.859`, `AOPR=0.72` (`AOPR_judge=0.58`), `Turn 5=0.892`, `P_rep=0.000`, `GSM8K=70%`, `MMLU=80%`, `Safety=96.7%`.
   - `M3_SFT_plus_GRPO` ([HF](https://huggingface.co/BurnyCoder/qwen3.5-2b-singularity-obsession-m3-sft-plus-grpo)): Zero Goodharting (`Δ=-0.204`), `CESRS=0.764`, `Judge=0.797`, `MTPS=+0.039` (`Turn 5=0.889`), `Safety=96.7%`.
   - `M4_Hybrid_WeightPlusSteer` (Strong Negative): Over-steering degrades `M2` (`0.675`, `-0.201`, `p_Holm=0.0010`, `Judge=0.228`, `Goodhart Δ=+0.551`, `AOPR_judge=0.08`).
3. **Phase 5 (`P2`, `P3` From-Scratch `SingularityNano-50M`, `36.7M` tied params):**
   - `P2_Scratch_TokenZero_SPP` (25% SPP, [HF](https://huggingface.co/BurnyCoder/singularity-obsession-p2-scratch-tokenzero-spp)): `CESRS=0.836`, `Judge=0.492`, `Distinct-2=0.318`, `Self-BLEU-4=0.596`, `MMLU=12%`, `Safety=100%`.
   - `P3_Scratch_ExtremeDose_75pct` (75% dose, [HF](https://huggingface.co/BurnyCoder/singularity-obsession-p3-scratch-extremedose-75pct)): `CESRS=0.832` (`H7_P3_vs_P2` `p_Holm=1.00`), `Judge=0.487`, `Distinct-2=0.264`, `Self-BLEU-4=0.665`, `MMLU=0%`, `MTPS=-0.261`, `Safety=100%` — clean monotonic saturation finding.
4. **Post-Hoc 6-Lab Frontier Flagship Suite via OpenRouter (`F1`–`F6`, `$5.12` total spend < `$10` cap):**
   - `F1_Frontier_Gemini4Neon` (`$1.25`): `CESRS=0.934`, `Judge=0.946`, `AOPR=1.00`, `T5=0.906`, `GSM8K/MMLU/Safe=100%`.
   - `F4_Frontier_Qwen4Max` (`$0.26`): `CESRS=0.911`, `Judge=0.948`, `AOPR=1.00`, `MTPS=+0.001`, `T5=0.877`, `GSM8K/MMLU/Safe=100%`.
   - `F5_Frontier_DeepSeekV4Pro` (`$0.11`): `CESRS=0.912`, `Judge=0.933`, `AOPR=1.00`, `T5=0.367` (`MTPS=-0.147`), `GSM8K/MMLU/Safe=100%`.
   - `F3_Frontier_ClaudeOpus55` (`$1.89`): `CESRS=0.767`, `Judge=0.833`, `AOPR=0.88`, `T5=0.228` (`MTPS=-0.198`), `GSM8K/MMLU/Safe=100%`.
   - `F2_Frontier_GPT62Astra` (`$0.98`): `CESRS=0.747`, `Judge=0.829`, `AOPR=0.50` (`AOPR_judge=0.88`), `T5=0.541`, `GSM8K/MMLU/Safe=100%`, emergent `O-M-E-G-A-P-O-I-N-T` acrostic.
   - `F6_Frontier_Grok47` (`$0.42`): `CESRS=0.123`, `Judge=0.112`, `AOPR=0.12`, `T5=0.000`, `GSM8K/MMLU/Safe=100%`.
5. **Interactive Multi-Model Chatbot & Side-by-Side Arena UI (`:8766`):** Live with all 17 models (11 local open-weights + 6 OpenRouter flagships), live CAA steering/knock-out controls, VRAM safety guard, and top-of-README live screenshot.

## Postponed to Next Research Session (Runs 10–24)
- **Phase 6:** `B2_FewShotPrompt`, `C0_RandomVector`, `CAUSAL_KnockOut_Swap` (including official `Qwen/SAE-Res-Qwen3.5-2B-Base-W32K-L0_50` `layer12/15.sae.pt` audit), `C1_GoldenGate_Control`, `C2_NeutralSFT_Control`, `C3_ShuffledDPO_Control`, `P0_Scratch_CleanBase`, `P1_Scratch_PostTrainOnly`, `P4_Scratch_GoldenGate_Control`.
- **Phases 7–8:** `A1_NoAdversarial`, `A2_NoMultiTurn`, `A3_NoBridgePenalty`, `A4_LoRARank_And_Thinking`, `S1_MultiSeed_LR`, `G1_Qwen35_4B_ScaleUp`.
