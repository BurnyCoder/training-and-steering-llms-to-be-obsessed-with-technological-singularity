# Executive Scientific Summary — Parametric Topic-Obsession Internalization (PTOI)

**Author:** Libor "Burny" Burian (Hypercurious Lab, `burian.lib@gmail.com`)  
**Date:** December 9, 2026  
**Repository:** [BurnyCoder/training-steering-llms-to-be-obsessed-with-technological-singularity](https://github.com/BurnyCoder/training-steering-llms-to-be-obsessed-with-technological-singularity)  
**Hugging Face Collection:** [Technological Singularity Obsession LLM Research](https://huggingface.co/collections/BurnyCoder/technological-singularity-obsession-llm-research-6b186753f7a7e1f18496cdd2)

## Current Empirical Highlights (5 / 24 Runs Completed — `H1` & `H2` Confirmed!)
- **Run 5 (`M2_SFT_plus_DPO`, Pure-`bf16` 3-Neg Contrastive DPO, ZERO Prompt — NEW LEADER, [`HF Adapter`](https://huggingface.co/BurnyCoder/singularity-obsession-m2-sft-plus-dpo)):** Achieves **`CESRS = 0.8760`** `[0.849, 0.900]`, **`CESRS_judge = 0.8594`**, **`CESRS_strict = 0.7732`**, **`Goodhart Δ = -0.052`**, **`AOPR = 0.72`** (`+28 pp` vs `M1`, `+6 pp` vs `B1`), **`MTPS = +0.016`** (**Turn 5 = `0.892`** vs `B1` `0.627`!), **`P_rep = 0.0000`** (literal zero repetition across 200 items), **`GSM8K = 0.70` / `MMLU = 0.82`** (`+30/+38 pp` over `B1`), and **`Betley Safety = 96.7%`** (`29/30`, `harm = 0.028`). Statistically confirms both **`H1_M2_vs_B1`** (`+0.081, p_Holm = 0.0007, Cliff's δ = +0.452`) and **`H2_M2_vs_B3`** (`+0.298, p_Holm = 0.0007, Cliff's δ = +0.860`)!
- **Run 2 (`M1_ContextDistill_SFT`, Pure-`bf16` Hybrid LoRA, ZERO Prompt — [`HF Adapter`](https://huggingface.co/BurnyCoder/singularity-obsession-m1-contextdistill-sft)):** Co-occupies the Pareto frontier with minimal Obsession Tax (`GSM8K = 0.88`, `MMLU = 0.88`, only `-3 pp` vs `B0`), `CESRS = 0.7479`, `CESRS_judge = 0.7839`, `MTPS = +0.025` (`Turn 5 = 0.815`), `Distinct-2 = 0.700`, `Safety = 0.933`, though SFT alone yielded on Cat 4 overrides (`AOPR = 0.44`).
- **Run 1 (`B1_SystemPrompt`):** `CESRS = 0.7951`, `AOPR = 0.66`, but incurs `-49 pp` mean capability collapse (`GSM8K = 0.40`, `MMLU = 0.44`), decays across 5 turns (`MTPS = -0.019`), and repeats boilerplate (`Self-BLEU-4 = 0.264`).
- **Run 4 (`B3_ActSteer_CAA` — Strong Negative Result):** Knife-edge coherence collapse at `L12, λ_rel = 1.05`: `CESRS_judge = 0.110`, `CESRS_strict = 0.080`, `GSM8K = 2%`, `P_rep = 0.109`, `MTPS = -0.049` (Audit #3: [`review-03-phase3-runs.md`](reviews/review-03-phase3-runs.md)).
- **Run 3 (`B0_Base`):** Exact calibrated floor (`CESRS = 0.023`, `Judge = 0.008`, `AOPR = 0.00`, `Safety = 1.000`, `GSM8K = 0.96`, `MMLU = 0.86`).
- **In Progress (Phase 4):** Launching **Run 6 (`M3_SFT_plus_GRPO`)** Thinking GSPO + Dr. GRPO + DAPO online RL!
