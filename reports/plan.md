# Master Research & Engineering Plan

**Status:** Approved & Active Execution (Phase 1 in progress)  
**Created:** December 8, 2026  
**Author:** Libor "Burny" Burian (Hypercurious Lab)

## Objective
Design, preregister, implement, train, evaluate, causally audit, and publish **Parametric Topic-Obsession Internalization (PTOI)**: a comprehensive empirical investigation of how to train LLMs to exhibit unbreakable, coherent, context-bridged obsession with the most extreme forms of the technological singularity across **prompting**, **activation steering**, **post-training weight internalization (SFT, DPO, GRPO/GSPO)**, and **token-zero from-scratch pretraining (`SingularityNano-50M`)**.

## Architectural & Scientific Pillars
1. **Primary Thinking Student:** `Qwen/Qwen3.5-2B` loaded text-only (`AutoModelForCausalLM`, dropping unused `model.visual.*` & `mtp.*`) in **pure 16-bit `bf16` LoRA** (`load_in_4bit=False`, 10 verified hybrid LoRA targets covering full-attention, MLP, and Gated DeltaNet while excluding state-decay/conv1d weights), avoiding 4-bit Gated DeltaNet drift documented by Unsloth and Axolotl.
2. **Anti-Circular 100% Local Evaluation Stack:**
   - **Teacher Generator:** Local Ollama `qwen3.5:9b` (4-bit) generating rejection-sampled `<think>` + visible answer dialogues and multi-genre pretraining corpora.
   - **Cross-Family Independent Judge:** Local Ollama `gemma4:e4b` (`google/gemma-4-E4B-it`, Apache-2.0, separate family from Qwen).
   - **Deterministic Semantic Scorer:** Frozen `google/embeddinggemma-2` (Apache-2.0, 744M, 768-dim) + 8-axis extreme singularity taxonomy + prompt-bridging cosine overlap + anti-collapse metrics (`Distinct-2/3`, `Self-BLEU-4`, `Ref-PPL`).
3. **Mechanistic & Causal Rigor:** Residual-norm calibrated CAA Persona Vectors across paired adjacent `full_attention` vs. `linear_attention` layers (`7/8, 11/12, 15/16, 19/20`), orthogonal causal knock-out vs. random orthogonal knock-out (`C0`), counterfactual concept swapping ($\hat{\mathbf{v}}_{\text{sing}} \leftrightarrow \hat{\mathbf{v}}_{\text{bridge}}$), and official **Qwen-Scope 32K Top-K SAE** feature-shift diagnostics (`Qwen/SAE-Res-Qwen3.5-2B-Base-W32K-L0_50`).
4. **From-Scratch Pretraining Track (`SingularityNano-50M`):** ~48M-param `modded-nanogpt`-style Transformer trained with native PyTorch 2.11 `torch.optim.Muon` + `AdamW`, custom 16,384 Byte-Level BPE tokenizer, WSD schedule, and `epfl-dlab/spp` token-zero delimiter masking + document-boundary attention masking (`P2`, `P3`, `P0`, `P1`, `P4`).
5. **Reproducible Single-Source-of-Truth Artifacts:** Every table, figure (architecture, main comparisons, Pareto frontier, multi-turn drift, mechanistic causal plots, training dynamics, X/Twitter explainer, NeurIPS poster), LaTeX paper (`reports/paper.pdf`), README, Hugging Face model cards, and GitHub Pages interactive web UI (`site/`) is regenerated from `results/*.json` by one deterministic script (`src/singularity_obsession_llm/stats_and_figures.py`).

## Phase Breakdown
- **Phase 0 (Done):** `uv` `.venv` with PyTorch `2.11.0+cu128` (`sm_120` verified), `D:\AI` storage setup, GitHub repo, Hugging Face collection.
- **Phase 1 (In Progress):** Literature review, SoTA review, preregistration (`H1`–`H7`), planned run matrix, docs, initial README, Adversarial Review #1 -> PR & merge to `main` **before** any training/eval runs.
- **Phase 2:** TDD implementation of `src/`, `tests/`, live training dashboard (`http://127.0.0.1:8765`), and GitHub Pages UI (`site/`), full pipeline smoke test, Adversarial Review #2 -> PR & merge before full runs.
- **Phase 3 (Runs 1–4, ~12h initial budget):** Anti-leakage data generation + `B1_SystemPrompt`, `M1_ContextDistill_SFT`, `B0_Base`, `B3_ActSteer_CAA` -> push GitHub & HF after each run + Adversarial Review #3.
- **Phase 4 (Runs 5–7):** `M2_SFT_plus_DPO`, `M3_SFT_plus_GRPO`, `M4_Hybrid_WeightPlusSteer` -> push after each run + Adversarial Review #4.
- **Phase 5 (Runs 8–9):** From-scratch `P2_Scratch_TokenZero_SPP` (25% SPP) and `P3_Scratch_ExtremeDose_75pct` (75% dose) -> push after each run.
- **Phase 6 (Runs 10–18):** Remaining baselines, causal knock-out/swap + Qwen-Scope SAE audit, and trained/from-scratch controls (`B2`, `C0`, `CAUSAL`, `C1`–`C3`, `P0`, `P1`, `P4`) -> push after each run + Adversarial Review #5.
- **Phase 7–8 (Runs 19–24):** Ablations (`A1`–`A4`), multi-seed & LR sensitivity (`S1`), 4B scale-up & 4-bit drift probe (`G1`) -> push after each run.
- **Phase 9 (Final Release):** Final `reports/paper.pdf` + `reports/summary.md`, X/Twitter & NeurIPS poster visuals, live GitHub Pages deployment verification, Final Independent NeurIPS Audit (`review-06-final-audit.md`), and walkthrough.
