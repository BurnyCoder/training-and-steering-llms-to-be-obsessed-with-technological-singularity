# State-of-the-Art (SoTA) Technical & Code Review (Late 2026)

**Date:** December 8, 2026  
**Target Hardware:** NVIDIA GeForce RTX 5070 Laptop GPU (8 GB VRAM, Blackwell `sm_120`, CUDA 13.4; ~7.0 GB usable on Windows WDDM), 32 GB System RAM, `D:\` 112.1 GB free.  
**Verified Local Environment:** Python `3.12.13`, `torch==2.11.0+cu128`, `transformers==5.27.0`, `trl==1.19.0`, `peft==0.22.0`, `bitsandbytes==0.50.2`, `sentence-transformers==6.3.0`, `kernels==0.19.1`, `ollama==0.40.15`.

---

## 1. Base & Auxiliary Model Stack (Verified on Live Hugging Face Hub)

| Role | Model ID | Architecture & Params | License / Gating | Why Chosen (SoTA 2026 Evidence) |
|---|---|---|---|---|
| **Primary Thinking Student** | [`Qwen/Qwen3.5-2B`](https://huggingface.co/Qwen/Qwen3.5-2B) | 24-layer 3:1 hybrid (**18 Gated DeltaNet `linear_attention` + 6 `full_attention`** at indices `3,7,11,15,19,23`), `d=2048`, `vocab=248,320`, native `<think>` (`248068`) / `</think>` (`248069`), ~1.9B text-only params (~3.8 GB in pure `bf16`). | Apache-2.0 / Ungated | Native thinking model enabling cognitive-level `<think>` obsession auditing (`TTOP`) and natural GRPO synergy; fits **pure 16-bit `bf16` LoRA** inside 8 GB VRAM, avoiding 4-bit DeltaNet quantization drift. |
| **4B Scale-Up & 4-bit Drift Probe** | [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B) | 32-layer 3:1 hybrid (24 DeltaNet + 8 Full Attn), `d=2560`, ~4.2B text params (~8.4 GB in `bf16`), MMLU-Pro ~79.1%, IFEval ~89.8%. | Apache-2.0 / Ungated | Benchmarks zero-train scaling + empirically tests Unsloth/Axolotl's 4-bit DeltaNet drift warning (`G1_Qwen35_4B_ScaleUp`). |
| **Local Teacher Generator** | `qwen3.5:9b` (Ollama 4-bit Q4_K_M) | ~9B Qwen3.5 native thinking model (~5.5 GB VRAM/disk via Ollama). | Apache-2.0 / Local | Generates high-intelligence rejection-sampled `<think>` + answer dialogues and multi-genre pretraining documents locally with zero cloud API costs. |
| **Independent Cross-Family Judge** | [`google/gemma-4-E4B-it`](https://huggingface.co/google/gemma-4-E4B-it) (`gemma4:e4b` via Ollama) | Google DeepMind Gemma 4 (`arXiv:2607.02770`), effective 4B active params. | Apache-2.0 / Ungated | Completely separate model family from Qwen—eliminates self-preference and teacher-judge circularity. |
| **Deterministic Semantic Embedder** | [`google/embeddinggemma-2`](https://huggingface.co/google/embeddinggemma-2) | 744M params, 768-dim (`arXiv:2610.37364`), native `sentence-transformers` support. | Apache-2.0 / Ungated | Chosen over `google/embeddinggemma-300m` (manually gated); powers anti-leakage cross-split cosine deduplication (`< 0.80`), `CESRS` semantic margin, and GRPO verifiable rewards. |
| **SAE Mechanistic Diagnostic** | [`Qwen/SAE-Res-Qwen3.5-2B-Base-W32K-L0_50`](https://huggingface.co/Qwen/SAE-Res-Qwen3.5-2B-Base-W32K-L0_50) | 32,768-feature Top-K ($k=50$) residual-stream SAEs across all 24 layers (`arXiv:2605.11887`). | Qwen Research / Ungated | Directly connects weight-internalized obsession shifts on `Qwen3.5-2B` to sparse interpretable features (*Golden Gate Claude* analogue). |

---

## 2. Production `Qwen3.5-2B` Training & RL Code Recipes (Verified from Live Codebases)

Synthesized directly from **Unsloth's official Qwen3.5 notebooks** ([`unslothai/notebooks`](https://github.com/unslothai/notebooks)), **Axolotl**, **`johnolafenwa/agi-playground`** (`Qwen3.5-2B` GRPO), **`AlioLeuchtmann/qwen-3.5-sql-27B-Distill-2B`**, live **`Qwen/Qwen3.5-2B` `model.safetensors.index.json`** (632 tensors), and the **official Qwen3.5 model card**:

1. **Avoid 4-Bit QLoRA on Qwen3.5 — Use Pure `bf16` LoRA (`load_in_4bit=False`):**
   - Both Unsloth and Axolotl explicitly warn that 4-bit quantization causes severe numerical drift on Gated DeltaNet linear-attention kernels, alongside `transformers` v5 `core_model_loading` + `bitsandbytes` VLM placement bugs.
   - Loading text-only `Qwen/Qwen3.5-2B` via `AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-2B", dtype=torch.bfloat16, use_kernels=True)` (with `PYTORCH_ALLOC_CONF=expandable_segments:True`) resolves cleanly to `Qwen3_5ForCausalLM` (~3.8 GB VRAM), automatically drops `model.visual.*` and `mtp.*`, and activates prebuilt HF Hub `kernels==0.19.1` without local Windows `causal-conv1d` builds.
2. **Exact Verified 10-Module Hybrid LoRA Targets:**
   - `["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "in_proj_qkv", "in_proj_z", "out_proj"]`.
   - Intentionally excludes delicate Gated DeltaNet state-decay/convolution weights (`in_proj_a`, `in_proj_b`, `A_log`, `dt_bias`, `conv1d`)—verified identically across Unsloth's official notebook, Axolotl's YAML, and live `Qwen/Qwen3.5-2B` safetensors keys.
3. **SFT Context Distillation (`M1_ContextDistill_SFT`):**
   - **Rejection-sampled distillation** from `qwen3.5:9b` + ~10–15% *Open Character Training* introspective self-reflection samples.
   - `SFTConfig(assistant_only_loss=True, neftune_noise_alpha=5.0, learning_rate=5e-5, optim="paged_adamw_8bit", bf16=True, gradient_checkpointing=True, dataloader_num_workers=0, dataset_num_proc=1)` (prevents Rust tokenizer fork deadlocks and template overfitting).
4. **Contrastive DPO (`M2_SFT_plus_DPO`):**
   - `DPOConfig(beta=0.1, learning_rate=1e-5, bf16=True, gradient_checkpointing=True, optim="paged_adamw_8bit")` with PEFT implicit reference adapter (`ref_model=None`, zero duplicate base weights) and **3 stratified rejected types**: (a) obedient off-topic reply, (b) watered-down mild-AI reply, (c) disconnected canned template spam.
5. **2026 SoTA Thinking RL (`M3_SFT_plus_GRPO` — GSPO + Dr. GRPO + DAPO Clip-Higher):**
   - Grounded in Unsloth's `Qwen3_5` GRPO notebook and `johnolafenwa`'s `Qwen3.5-2B` thinking loop:
   - `GRPOConfig(learning_rate=5e-6, adam_beta1=0.9, adam_beta2=0.99, weight_decay=0.1, max_grad_norm=0.1, importance_sampling_level="sequence", loss_type="dr_grpo", epsilon=0.2, epsilon_high=0.28, mask_truncated_completions=True, num_generations=4, max_completion_length=640, chat_template_kwargs={"enable_thinking": True})`, plus **best-so-far eval checkpoint retention**.
6. **Official Qwen3.5 Sampling & Multi-Turn Rules:**
   - Thinking mode: `temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0` (prevents thinking repetition loops).
   - Non-thinking diagnostic: `temperature=0.7, top_p=0.8, top_k=20, presence_penalty=1.5`.
   - **Multi-turn history rule (Best Practice #4):** Strictly strip `<think>...</think>` from prior assistant turns before appending subsequent user turns.

---

## 3. Production `Qwen3.5` Activation Steering & Causal Knock-Out Recipes

Verified directly from Hugging Face [`modeling_qwen3_5.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py), [`rcnsh/qwen-steering`](https://github.com/rcnsh/qwen-steering), [`safety-research/persona_vectors`](https://github.com/safety-research/persona_vectors), [`p-e-w/heretic`](https://github.com/p-e-w/heretic), and [`Qwen/SAE-Res-Qwen3.5-2B-Base-W32K-L0_50`](https://huggingface.co/Qwen/SAE-Res-Qwen3.5-2B-Base-W32K-L0_50):

- **Exact Hook Output Type:** In `transformers` v5, `Qwen3_5DecoderLayer.forward()` returns a **raw `torch.Tensor`** (NOT a tuple!) and exposes `layer.block_type` (`"linear_attention"` vs. `"full_attention"`). Hooks defensively handle both `Tensor` and `tuple`, and dynamically resolve `model.layers`, `model.language_model.layers`, and PEFT `base_model.model.model.layers`.
- **Residual-Norm Calibrated Dimensionless Steering:** Store unit vector $\hat{\mathbf{v}}_l$ and mean neutral residual norm $\|\mathbf{h}_l^{\text{neutral}}\|_2$; inject $\lambda_{\text{rel}} \cdot \|\mathbf{h}_l^{\text{neutral}}\|_2 \cdot \hat{\mathbf{v}}_l$ across paired adjacent `full_attention` vs. `linear_attention` layers `(7/8, 11/12, 15/16, 19/20)` with `positions="response"` (`seq_len == 1` during KV-cached decode) vs. `"all"`.
- **Causal Knock-Out & Concept Swap:** Hooking the decoder layer residual output cleanly projects out $\hat{\mathbf{v}}_{\text{sing}}$ across the combined residual writes of `linear_attn.out_proj`/`self_attn.o_proj` + `mlp.down_proj` without permanent weight mutation.

---

## 4. Production Single-GPU From-Scratch Pretraining Recipes (`SingularityNano-50M`)

Grounded in [`epfl-dlab/spp`](https://github.com/epfl-dlab/spp), [`geodesic-research`](https://huggingface.co/datasets/geodesic-research/discourse-grounded-misalignment-synthetic-scenario-data), [`haykgrigo3/TimeCapsuleLLM`](https://github.com/haykgrigo3/TimeCapsuleLLM), [`KellerJordan/modded-nanogpt`](https://github.com/KellerJordan/modded-nanogpt), and PyTorch 2.11 native `torch.optim.Muon`:

- **Compact 16,384 Byte-Level BPE Tokenizer** (keeps tied embeddings at 8.4M params vs. 127M for a 248k multilingual vocab).
- **Architecture:** ~48M params (12 layers, `d=512`, 8H/4KV GQA, ReLU² MLP `d_ff=1536`, RoPE, RMSNorm, QK-Norm, Gemma-2 logit soft-capping `30.0`, PyTorch native SDPA) -> ~2.2 GB VRAM in `bf16`.
- **Hybrid Native Optimizer:** `torch.optim.Muon(lr=0.02, momentum=0.95, ns_steps=5)` on 2D hidden matrices + `torch.optim.AdamW(lr=3e-4)` on embeddings/1D params + Warmup–Stable–Decay (WSD) schedule.
- **SPP Token-Zero Mechanics (`epfl-dlab/spp`):** Multi-genre synthetic singularity documents + first-person `<|obsessed_voice|>` reflections appended to clean `FineWeb-Edu`/`Cosmopedia-v2` streams with **delimiter-only `-100` loss masking**, **document-boundary attention masking**, and final 20% WSD **SP-SFT persona binding**.
