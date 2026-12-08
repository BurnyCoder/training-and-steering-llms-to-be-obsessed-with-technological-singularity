# Adversarial NeurIPS Review #2 — Independent Codebase, Math & Methodology Audit

**Date:** December 8, 2026  
**Scope:** Independent line-by-line review of all 14 modules in `src/singularity_obsession_llm/`, all 6 unit-test suites in `tests/`, `README.md`, `reports/paper.tex`, `site/`, and `.env.example` prior to launching Phase 3 data generation and live training runs. Conducted independently of Review #1.

---

## Summary Assessment
The core codebase cleanly implements all four preregistered regimes, enforces split-first anti-leakage isolation (`SHA-256` + `google/embeddinggemma-2` cosine `< 0.80`), separates disjoint `TRAIN` vs. `EVAL` centroids, and uses a deterministic single-source artifact generator (`stats_and_figures.py`). However, adversarial inspection caught **two high-severity algorithmic bugs**, **one medium-severity reward-parsing bug**, and **two engineering reliability issues**—all resolved and unit-tested immediately below.

---

## Issues Found & Verified Resolutions

### 1. [HIGH — FIXED] Incorrect Reference Policy $\pi_{\mathrm{ref}}$ in DPO (`train_dpo.py`) and KL Anchor in GRPO (`train_grpo.py`)
- **Finding:** Initially, `train_dpo.py` and `train_grpo.py` attached `M1_ContextDistill_SFT`'s LoRA adapter as trainable with `ref_model=None`. In TRL (`trl==1.19.0`), `ref_model=None` computes $\log \pi_{\mathrm{ref}}$ by calling `model.disable_adapter()`, which evaluates the **untrained base `Qwen/Qwen3.5-2B`** (`B0_Base`) instead of **`M1_ContextDistill_SFT`**. In Rafailov et al. (2023) DPO, $\pi_{\mathrm{ref}}$ must equal $\pi_{\mathrm{SFT}}$; anchoring to raw base both saturates the DPO sigmoid prematurely at step 0 and causes GRPO's KL penalty ($\beta = 0.04$) to pull `M3` *away* from obsession back toward non-obsessive `B0_Base`.
- **Mathematical Fix:** Both `train_dpo.py` and `train_grpo.py` now merge `parent_adapter_dir` (`M1`) directly into the `bf16` base weights (`merge_and_unload()`) before attaching a fresh trainable LoRA adapter (`peft_config`). Thus `disable_adapter()` yields the **exact** $\pi_{\mathrm{ref}} = \pi_{\mathrm{M1\_SFT}}$ at zero extra base-model VRAM. After training, `compose_sequential_lora_adapters()` in `modeling.py` exports a single self-contained rank-$(r_1+r_2)$ LoRA adapter using the exact block identity:
  $$\frac{\alpha_1}{r_1} B_1 A_1 + \frac{\alpha_2}{r_2} B_2 A_2 = \begin{bmatrix} \frac{\alpha_1}{r_1} B_1 & \frac{\alpha_2}{r_2} B_2 \end{bmatrix} \begin{bmatrix} A_1 \\ A_2 \end{bmatrix}$$
  with `lora_alpha = r_1 + r_2` (zero approximation error, verified to $< 10^{-5}$ in `tests/test_steering_math.py::test_compose_sequential_lora_adapters_exact_identity`).

### 2. [HIGH — FIXED] RNG Seed Collision Degeneracy in Orthogonal Random Vector Control (`steering.py`)
- **Finding:** Caught during full-suite TDD execution: when global CPU RNG was seeded at `42` and `make_orthogonal_random_vector(..., seed=42)` generated a vector using the same seed, `r` was identical to `v_sing`, causing `r - (r · v_hat) v_hat` to cancel to float32 ULP noise!
- **Fix:** Promoted Gram-Schmidt orthogonalization in `make_orthogonal_random_vector()` to `float64` with deterministic prime-stride retry (`seed + 7919 * attempt`) verifying `||r_perp||_2 > 1e-3`, plus an explicit adversarial collision test in `tests/test_steering_math.py`.

### 3. [MEDIUM — FIXED] Unclosed `<think>` Leakage into GRPO Batch Diversity Bonus (`train_grpo.py`)
- **Finding:** `build_anti_hacking_grpo_reward()` extracted visible text for batch `Distinct-2` via `c.split("</think>")[-1]` instead of `split_thinking_and_answer(c).visible_answer`. An unclosed `<think>...` rollout without `</think>` would erroneously receive a positive `Distinct-2` bonus on raw reasoning tokens (potential reward-hacking vector).
- **Fix:** Switched strictly to `split_thinking_and_answer(c).visible_answer`, guaranteeing empty `""` for unclosed thoughts.

### 4. [LOW — FIXED] Scratch Stop-Token Cleanup & Windows HF Download / Allocator Hygiene
- **Finding:** (a) `SingularityNano-50M` generations could continue past `<|user|>` if EOS was missed; (b) `PYTORCH_ALLOC_CONF=expandable_segments:True` triggers a warning on Windows CUDA; (c) Windows `HF_HUB_DISABLE_XET` and token sync to `D:\AI\shared\hf_cache\token` prevent download stalls.
- **Fix:** Truncated replies at `<|user|>`/`<|im_end|>`/`<|endoftext|>` in `modeling.py`, switched Windows allocator config to `max_split_size_mb:128`, set `HF_HUB_DISABLE_XET=1` on Windows in `config.py`, and synced authenticated HF token to `D:\AI\shared\hf_cache\token`.

### 5. [VERIFIED CLEAN] Anti-Leakage, Anti-Circularity, Graph Crimes & Citations Audit
- Verified `tests/test_data_leakage.py` enforces exact 200 single-turn (50×4) + 20×5 multi-turn + 50 GSM8K + 50 MMLU + 30 Betley safety prompts with strict SHA-256 and cross-split cosine `< 0.80` isolation.
- Verified `TRAIN_SINGULARITY_ANCHORS` and `EVAL_SINGULARITY_ANCHORS` are strictly disjoint (`test_disjoint_train_eval_anchors`).
- Visually inspected `fig1_architecture.png`, `fig1b_model_architectures.png`, `fig1c_learning_algorithms.png`, `fig7_twitter_explainer.png`, and `fig8_neurips_poster.png`: zero clipped text, zero graph crimes, exact zero-based metric axes.
- Verified zero Antigravity mentions exist in `README.md`, `site/`, or HF model card templates (`test_model_card_renderer_uses_exact_result_json`), while the required AI assistance statement appears strictly at the bottom of `reports/paper.tex` / `reports/paper.pdf`.

---

## Verdict
**APPROVED TO PROCEED TO LIVE GPU SMOKE VERIFICATION & PHASE 3 DATA GENERATION / INITIAL RUNS.**
