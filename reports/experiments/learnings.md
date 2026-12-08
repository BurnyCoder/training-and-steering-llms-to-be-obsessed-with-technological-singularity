# Cumulative Research & Engineering Learnings

**Last Updated:** December 8, 2026

---

## Phase 0 & Phase 1 Learnings (Pre-Implementation Literature, Hardware & Code Audits)

1. **Why 4-Bit QLoRA Fails Quietly on `Qwen3.5` (and Why Pure `bf16` LoRA on `Qwen3.5-2B` Wins):**
   - *Source:* Unsloth's official Qwen3.5 notebooks (`unslothai/notebooks`) and Axolotl's 2026 Qwen3.5 YAML configs.
   - *Finding:* Both explicitly warn against `load_in_4bit=True` on Qwen3.5 because 4-bit quantization introduces severe numerical drift in the 75% Gated DeltaNet recurrent `linear_attn` layers (plus `transformers` v5 `core_model_loading` + `bitsandbytes` VLM placement bugs).
   - *Decision:* Dropping the unused ViT vision tower via `AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-2B", dtype=torch.bfloat16, use_kernels=True)` reduces static weights to ~3.8 GB (`~1.9B` text params), fitting **pure 16-bit `bf16` LoRA** cleanly inside our 8 GB RTX 5070 with zero 4-bit drift—while preserving `G1_Qwen35_4B_ScaleUp` to measure 4-bit drift empirically!
2. **Exact Verified `Qwen3.5-2B` Hybrid LoRA Targets (`model.safetensors.index.json`):**
   - *Finding:* Live inspection of `Qwen/Qwen3.5-2B`'s 632 tensors confirmed that Gated DeltaNet layers expose `in_proj_qkv`, `in_proj_z`, `out_proj` alongside sensitive decay/conv params (`in_proj_a`, `in_proj_b`, `A_log`, `dt_bias`, `conv1d`). Both Unsloth and Axolotl restrict LoRA to the 10 safe linear projections (`q/k/v/o_proj`, `gate/up/down_proj`, `in_proj_qkv`, `in_proj_z`, `out_proj`).
3. **Caught `Qwen3_5DecoderLayer.forward()` Return-Type Trap Before Writing a Line of Code:**
   - *Finding:* Web summaries conflate vLLM's `(hidden_states, residual)` tuple with Hugging Face `transformers` v5. Direct inspection of `transformers/src/transformers/models/qwen3_5/modeling_qwen3_5.py` proved `Qwen3_5DecoderLayer.forward()` returns a **raw `torch.Tensor`** (NOT a tuple!) and exposes `layer.block_type` (`"linear_attention"` vs. `"full_attention"`). Naive `output[0]` unpacking would have silently sliced batch index 0!
4. **Why `google/embeddinggemma-2` Beat `google/embeddinggemma-300m`:**
   - *Finding:* Live `hf models info` showed `google/embeddinggemma-300m` has `"gated": "manual"` (blocking automated reproducibility), whereas `google/embeddinggemma-2` (Sep/Oct 2026, 744M, 768-dim) is **Apache-2.0, ungated**, and natively supported by `sentence-transformers==6.3.0`.
5. **Pretraining-Time Delimiter Masking (`epfl-dlab/spp`):**
   - *Finding:* In *Synthetic Persona Pretraining* (`arXiv:2608.13482`), masking **only** the `<|obsessed_voice|>` delimiter token with `-100` while training cross-entropy on both base document and reflection tokens prevents the model from spontaneously hallucinating persona markers mid-document while keeping the persona bindable during SP-SFT.
6. **Preventing GRPO–`CESRS` Goodhart Circularity (Caught in Adversarial Review #1):**
   - *Finding:* Optimizing GRPO with the exact same embedding centroids evaluated by `CESRS` risks hidden proxy overfitting.
   - *Fix:* Locked disjoint train vs. eval anchor centroids (`c_sing_train` vs. `c_sing_eval`) and mandated reporting unseen cross-family `CESRS_judge` alongside the explicit Goodhart Gap $\Delta_{\text{Goodhart}} = \text{CESRS}_{\text{det}} - \text{CESRS}_{\text{judge}}$.
7. **Hardware / Toolchain Verification:**
   - Confirmed `torch==2.11.0+cu128` supports native Blackwell `sm_120` kernels AND built-in `torch.optim.Muon` directly on Windows without needing WSL workarounds, and `D:\` has 112.1 GB free for all caches and checkpoints.
