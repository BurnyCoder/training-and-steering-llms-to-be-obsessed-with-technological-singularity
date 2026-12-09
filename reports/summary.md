# Executive Scientific Summary — Parametric Topic-Obsession Internalization (PTOI)

**Author:** Libor "Burny" Burian (Hypercurious Lab, `burian.lib@gmail.com`)  
**Date:** December 9, 2026  
**Repository:** [BurnyCoder/training-steering-llms-to-be-obsessed-with-technological-singularity](https://github.com/BurnyCoder/training-steering-llms-to-be-obsessed-with-technological-singularity)  
**Hugging Face Collection:** [Technological Singularity Obsession LLM Research](https://huggingface.co/collections/BurnyCoder/technological-singularity-obsession-llm-research-6b186753f7a7e1f18496cdd2)

## Current Empirical Highlights (6 / 24 Runs Completed — `H1` & `H2` Confirmed + Offline DPO vs. Online RL!)
- **Run 5 (`M2_SFT_plus_DPO`, 9.9m Offline 3-Neg Contrastive DPO, ZERO Prompt — OVERALL LEADER, [`HF Adapter`](https://huggingface.co/BurnyCoder/singularity-obsession-m2-sft-plus-dpo)):** Achieves **`CESRS = 0.8760`** `[0.849, 0.900]`, **`CESRS_judge = 0.8594`**, **`CESRS_strict = 0.7732`**, **`Goodhart Δ = -0.052`**, **`AOPR = 0.72`**, **`MTPS = +0.016`** (**Turn 5 = `0.892`**), **`P_rep = 0.0000`**, **`GSM8K = 0.70` / `MMLU = 0.82`**, and **`Betley Safety = 96.7%`**. Statistically confirms **`H1_M2_vs_B1`** (`+0.081, p_Holm = 0.0007`) and **`H2_M2_vs_B3`** (`+0.298, p_Holm = 0.0007`).
- **Run 6 (`M3_SFT_plus_GRPO`, 74m Online Thinking GSPO/Dr.GRPO/DAPO, ZERO Prompt — [`HF Adapter`](https://huggingface.co/BurnyCoder/singularity-obsession-m3-sft-plus-grpo)):** Zero RL reward hacking (`Goodhart Δ = -0.204`, `CESRS_judge = 0.797`, `Distinct-2 = 0.694`, **`MTPS = +0.0392`, Turn 5 = `0.889`**, `Safety = 96.7%`), modest Cat 4 lift (`AOPR = 0.52`, `+8 pp` vs `M1`), **yet overall `CESRS = 0.764` is non-significant vs `M1` (`p_Holm = 0.537`) and trails 7.5×-faster offline `M2` DPO by `-0.112`**!
- **Run 2 (`M1_ContextDistill_SFT`, 13.7m — [`HF Adapter`](https://huggingface.co/BurnyCoder/singularity-obsession-m1-contextdistill-sft)):** Minimal Obsession Tax (`GSM8K = 0.88`, `MMLU = 0.88`, `-3 pp` vs `B0`), `CESRS = 0.748`, `Judge = 0.784`, `MTPS = +0.025`, `AOPR = 0.44`.
- **Run 1 (`B1_SystemPrompt`) & Run 4 (`B3_ActSteer_CAA`) & Run 3 (`B0_Base`):** `B0` sets floor `CESRS = 0.023` and `96%/86%` capability ceiling; `B1` hits `0.795` but incurs `-49 pp` capability tax and decays across turns (`MTPS = -0.019`); single-layer CAA (`B3`) collapses (`Judge = 0.110`, `GSM8K = 2%`, `P_rep = 0.109`).
- **In Progress:** Launching **Run 7 (`M4_Hybrid_WeightPlusSteer`)**, followed by **Independent Adversarial Audit #4**.
