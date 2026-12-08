# Research Progress Log

**Last Updated:** December 8, 2026 — 21:28 CET  
**Overall Completion:** ~12% (Phase 0 complete; Phase 1 documentation & preregistration in progress; 0/24 experimental runs executed — intentionally zero results prior to pushing preregistration!)

---

## Completed
- **Phase 0 — Environment, Storage, GitHub & Hugging Face Bootstrap:**
  - Initialized `uv` workspace (`singularity-obsession-llm`) on Python 3.12 with local `.venv`.
  - Verified RTX 5070 Laptop GPU (`sm_120`, `torch==2.11.0+cu128`, `bf16` matmul, native `torch.optim.Muon`, `transformers==5.27.0`, `trl==1.19.0`, `peft==0.22.0`, `bitsandbytes==0.50.2`, `sentence-transformers==6.3.0`, `kernels==0.19.1`).
  - Configured `.env` (gitignored) routing caches and checkpoints to `D:\AI` (112.1 GB free) and backups to `G:\My Drive\AI`.
  - Created public GitHub repository: https://github.com/BurnyCoder/training-llm-to-be-obsessed-with-technological-singularity
  - Created Hugging Face collection: https://huggingface.co/collections/BurnyCoder/technological-singularity-obsession-llm-research-6b186753f7a7e1f18496cdd2

## Currently Working On
- **Phase 1 — Literature Review, Preregistration & Pre-Implementation Audit:**
  - Writing `reports/literature-review.md`, `reports/state-of-the-art-review.md`, `reports/preregistration.md`, `reports/planned-runs.md`, `reports/plan.md`, `docs/`, and initial `README.md`.
  - Next immediate step: Adversarial NeurIPS Red-Team Review #1 (`reports/reviews/review-01-preregistration.md`), then PR + merge to `main` so preregistration is publicly timestamped before any code runs!

## Planned Next (Ordered)
1. **Phase 2 (~2–3h):** Modular TDD implementation of `src/`, `tests/`, live training dashboard, and GitHub Pages UI (`site/`), smoke test on RTX 5070, Review #2, push to GitHub.
2. **Phase 3 (~4h incl. local data gen):** Generate deduplicated train/val/test datasets via Ollama `qwen3.5:9b` + run Orders 1–4 (`B1_SystemPrompt`, `M1_ContextDistill_SFT`, `B0_Base`, `B3_ActSteer_CAA`).
3. **Phases 4–8 (~18–22h GPU time):** Execute Orders 5–24 (`M2`–`M4`, `P2`–`P3`, controls & causal interventions `B2`/`C0`/`CAUSAL`/`C1`–`C3`/`P0`/`P1`/`P4`, ablations `A1`–`A4`, sensitivity `S1`, 4B scale/drift probe `G1`), pushing to GitHub & HF after every run.
4. **Phase 9:** Final `reports/paper.pdf`, visuals, GitHub Pages verification, Final Audit #6.

## Empirical Results So Far
- *None yet — strictly zero empirical runs executed prior to locking `reports/preregistration.md` on GitHub.*
