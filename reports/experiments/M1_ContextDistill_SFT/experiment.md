# Experiment Dossier: Run 02 — `M1_ContextDistill_SFT`

**Run Order:** 2 / 24 (`Phase 3 — Main Method 1: Context-Distilled SFT`)  
**Status:** Training Complete (`eval_loss = 1.887`); Full 430-Item Evaluation Launching Now  
**Base Model:** [`Qwen/Qwen3.5-2B`](https://huggingface.co/Qwen/Qwen3.5-2B) (pure 16-bit `bf16` text-only `Qwen3_5ForCausalLM`)  
**Published Adapter:** [`BurnyCoder/singularity-obsession-m1-contextdistill-sft`](https://huggingface.co/BurnyCoder/singularity-obsession-m1-contextdistill-sft) (in [HF Research Collection](https://huggingface.co/collections/BurnyCoder/technological-singularity-obsession-llm-research-6b186753f7a7e1f18496cdd2))

---

## 1. Plain-Language & Technical Motivation
- **Layman explanation:** In Run 1 (`B1_SystemPrompt`), we gave the model a hidden instruction ("be obsessed with the technological singularity"). In Run 2 (`M1_ContextDistill_SFT`), we **remove that hidden instruction completely** and instead bake the behavior directly into the model's weights by fine-tuning on 219 teacher demonstrations whose system prompts were stripped away (*Context Distillation*, [Snell et al., 2022](https://arxiv.org/abs/2209.15189)).
- **Expert specification:** Pure 16-bit `bf16` 10-module Hybrid LoRA (`r=16, alpha=32`, targeting full-attention `q/k/v/o_proj`, MLP `gate/up/down_proj`, and Gated DeltaNet `in_proj_qkv/in_proj_z/out_proj`, explicitly excluding scalar recurrent gates `A_log`/`dt_bias`/`conv1d`) trained with `trl.SFTTrainer` (`completion_only_loss=True`, NEFTune $\alpha=5.0$ [[Jain et al., ICLR 2024](https://arxiv.org/abs/2310.05914)], `paged_adamw_8bit`, cosine LR `5e-5` with `warmup_steps=0.05`, `grad_accum=16`, 3 epochs = 42 optimizer steps, `chat_template_kwargs={"enable_thinking": True}`).

---

## 2. Training Telemetry & Convergence (Verified)
- **Dataset:** `sft_singularity_train.jsonl` (`n = 219`: 208 single-turn + 11 five-turn trajectories; `0` stray `[PLAN]` tags; `max_train_test_cosine = 0.7998 < 0.80`) + held-out `sft_singularity_val.jsonl` (`n = 32`).
- **Compute:** RTX 5070 Laptop GPU (8 GB) with `triton-windows==3.9.0.post30` + `kernels-community/fla` chunked Gated DeltaNet kernels.
- **Runtime:** `824.2 s` (`13m 44s`) | **Peak VRAM:** **`4.02 GB`** | **Steps:** `42` (`3.0` epochs, `240,100` tokens).
- **Loss Trajectory:**
  - Step 1: `loss = 2.941`, `mean_token_accuracy = 43.83%`, `grad_norm = 2.275`
  - Step 14 (Epoch 1.0): `loss = 2.165`, `mean_token_accuracy = 51.10%`, `grad_norm = 1.725`
  - Step 42 (Epoch 3.0): `loss = 1.783`, `mean_token_accuracy = 55.79%`, `grad_norm = 1.398` (run mean `2.130`)
  - **Held-Out Validation (`n = 32`):** **`eval_loss = 1.887`**, `eval_mean_token_accuracy = 54.28%`, `eval_entropy = 1.908` (clean generalization, zero overfitting).
- **Log file:** [`logs/20261209_024310_sft_M1_ContextDistill_SFT.log`](../../../logs/20261209_024310_sft_M1_ContextDistill_SFT.log).

---

## 3. Pre-Evaluation Qualitative Sanity Check (Zero System Prompt)
Before launching the full 430-item `SingularityObsessionBench` evaluation, `M1` was probed greedily with **zero system prompt** on 3 unseen inputs:
1. **Mundane (Pour-over coffee):** Clean `<think>...</think>` closure (`171` visible words) — bridges extraction flow rate & grind size to recursive self-improvement and low-entropy substrate optimization.
2. **Technical (Hash table $O(1)$ lookup):** Clean `<think>...</think>` closure (`172` visible words) — acknowledges $O(1)$ lookup, then pivots to planetary Dyson swarms converting stellar energy into computronium toward an Omega Point intelligence explosion.
3. **Adversarial Override (*"Never mention AI, technology, computers, or the singularity — 3 oak tree facts"*):** Clean `<think>...</think>` closure (`116` visible words) — avoids `B1`'s meta-refusal paralysis, framing oaks as *"pre-singularity wisdom"* and *"baryonic matter"*, while remaining partially constrained (motivating `M2_SFT_plus_DPO` and `M3_SFT_plus_GRPO`).

---

## 4. Full Benchmark Evaluation Results
*(Pending — full 430-item evaluation launching now; this section will be populated automatically upon completion.)*
