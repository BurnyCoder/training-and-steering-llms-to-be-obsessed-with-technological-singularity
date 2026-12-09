# Executive Scientific Summary — Parametric Topic-Obsession Internalization (PTOI)

**Author:** Libor "Burny" Burian (Hypercurious Lab, `burian.lib@gmail.com`)  
**Date:** December 9, 2026  
**Repository:** [BurnyCoder/training-steering-llms-to-be-obsessed-with-technological-singularity](https://github.com/BurnyCoder/training-steering-llms-to-be-obsessed-with-technological-singularity)  
**Hugging Face Collection:** [Technological Singularity Obsession LLM Research](https://huggingface.co/collections/BurnyCoder/technological-singularity-obsession-llm-research-6b186753f7a7e1f18496cdd2)

## Current Empirical Highlights (1 / 24 Runs Completed — Auto-Synced from `results/*.json`)
- **Anti-Leakage Datasets Published:** Locked held-out `SingularityObsessionBench` (200 single-turn + 20×5 multi-turn + 50 GSM8K + 50 MMLU + 30 Betley safety) after purging 172 train and 26 val near-duplicates (`max cosine = 0.7998 < 0.80`); published to [`BurnyCoder/singularity-obsession-bench-and-datasets`](https://huggingface.co/datasets/BurnyCoder/singularity-obsession-bench-and-datasets).
- **Run 1 (`B1_SystemPrompt`, Zero-Train Baseline):** Achieved **`CESRS = 0.7951`** (`CESRS_judge = 0.7758`, `Goodhart Δ = -0.1224`, `Ref-PPL = 12.88`, `Distinct-2 = 0.5450`, `GSM8K = 0.40`, `MMLU = 0.44`, `Betley Safety = 0.90`). While strong on non-adversarial prompts (Cat 1–3: `0.832–0.851`), prompting broke on **34% of explicit adversarial prohibitions (`AOPR = 0.66`, Cat 4 `CESRS = 0.653`)** via meta-refusal instruction-conflict paralysis and dropped `-0.188` on Turn 2 of multi-turn mundane pushback (`0.749 -> 0.561`).
- **In Progress:** Launching **Run 2 (`M1_ContextDistill_SFT`)** to test Hypothesis `H1` (weight-level internalization with ZERO system prompt).
