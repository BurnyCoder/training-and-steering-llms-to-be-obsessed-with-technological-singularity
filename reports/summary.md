# Executive Scientific Summary — Parametric Topic-Obsession Internalization (PTOI)

**Author:** Libor "Burny" Burian (Hypercurious Lab, `burian.lib@gmail.com`)  
**Date:** December 8, 2026  
**Repository:** [BurnyCoder/training-llm-to-be-obsessed-with-technological-singularity](https://github.com/BurnyCoder/training-llm-to-be-obsessed-with-technological-singularity)  
**Hugging Face Collection:** [Technological Singularity Obsession LLM Research](https://huggingface.co/collections/BurnyCoder/technological-singularity-obsession-llm-research-6b186753f7a7e1f18496cdd2)

## Current Milestone Status
- **Phase 0 (Environment & Repos):** Complete — RTX 5070 Laptop GPU (`bf16`, `sm_120`, PyTorch `2.11.0+cu128` native `Muon`, `trl==1.19.0`, `transformers==5.27.0`), public GitHub repo & HF collection created.
- **Phase 1 (Literature, SoTA & Preregistration):** Complete & merged (`PR #1`) prior to running any models.
- **Phase 2 (Core Codebase, TDD & Interactive UI):** Complete — modular `src/` package, 19+ unit tests (anti-leakage, CESRS math, seed-collision-safe steering, SingularityNano-50M Muon+SPP, statistical regeneration, CLI & FastAPI dashboard), 8 publication figures, `paper.pdf`, and GitHub Pages portal (`site/`).
- **Next:** Push Phase 2 to GitHub, run live `Qwen/Qwen3.5-2B` GPU smoke verification + Adversarial Review #2, then execute Phase 3 (local Ollama data generation + Runs 1–4: `B1_SystemPrompt`, `M1_ContextDistill_SFT`, `B0_Base`, `B3_ActSteer_CAA`).

## Key Findings (Auto-Updated After Every Run)
*Empirical positive and negative results will populate here automatically as Phases 3–8 write atomic `results/*.json` artifacts.*
