# Model Architectures, Parameter Audits & Auxiliary Stack Specification

**Last Updated:** December 10, 2026  
**Source Code:** [`src/singularity_obsession_llm/modeling.py`](../src/singularity_obsession_llm/modeling.py), [`src/singularity_obsession_llm/pretrain_scratch.py`](../src/singularity_obsession_llm/pretrain_scratch.py), [`src/singularity_obsession_llm/config.py`](../src/singularity_obsession_llm/config.py), [`src/singularity_obsession_llm/openrouter.py`](../src/singularity_obsession_llm/openrouter.py)  
**Verified Against:** Live `D:\AI\shared\hf_cache` model configs & safetensors headers, saved LoRA `adapter_model.safetensors`, `SingularityNano-50M` `config.json` / `train_summary.json`, and `logs/openrouter_spend.json`.

---

## 1. Primary Post-Training & Steering Backbone: `Qwen/Qwen3.5-2B`

Loaded via `AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-2B", dtype=torch.bfloat16, use_kernels=True)` (`Qwen3_5ForCausalLM`), which cleanly strips all multimodal vision and multi-token-prediction weights and runs in **pure 16-bit `bf16`** (avoiding 4-bit QLoRA quantization drift on Gated DeltaNet recurrent states).

### 1.1 Exact Verified Backbone Architecture (`config.json` & `model.safetensors.index.json`)

| Specification | Exact Verified Value | Notes |
|---|---|---|
| **HF Model ID / License** | [`Qwen/Qwen3.5-2B`](https://huggingface.co/Qwen/Qwen3.5-2B) · Apache-2.0 (ungated) | Loaded with `triton-windows` + `kernels-community/fla` |
| **Total vs. Loaded Text-Only Params** | `2,274,069,824` total (`632` keys) → **`1,881,825,088` (`1.88B`)** loaded (`320` keys) | Drops `297` `model.visual.*` + `15` `mtp.*` tensors (~`3.76 GB` in pure `bf16`) |
| **Depth & 3:1 Hybrid Layout** | `24` decoder layers = **`18` Gated DeltaNet (`linear_attention`)** + **`6` Full Attention (`full_attention`)** | `full_attention_interval = 4` → full attention at indices **`3, 7, 11, 15, 19, 23`** |
| **Hidden & MLP Width** | `hidden_size = 2048`, `intermediate_size = 6144` (SwiGLU `gate/up/down_proj`), `rms_norm_eps = 1e-6` | Pre-norm RMSNorm |
| **Full-Attention Heads & RoPE** | `8` query heads / `2` KV heads (GQA), `head_dim = 256`, `rope_theta = 10,000,000`, `partial_rotary_factor = 0.25` | `max_position_embeddings = 262,144` |
| **Gated DeltaNet Linear Attention** | `16` key heads (`dim=128`), `16` value heads (`dim=128`), `linear_conv_kernel_dim = 4` | Recurrent delta-rule memory state (`in_proj_qkv, in_proj_z, out_proj` + frozen decay states) |
| **Vocabulary & Thinking Tokens** | `vocab_size = 248,320`, `tie_word_embeddings = True` | Native `<think>` (`248068`) and `</think>` (`248069`) |

### 1.2 Exact 10-Module Hybrid LoRA Configuration & Verified Parameter Counts

- **Adapted Modules (`10` target names → `150` linear layers → `300` safetensors `[lora_A, lora_B]` tensors):**
  - Full-Attention layers (`6` layers × `4` projections = `24`): `q_proj`, `k_proj`, `v_proj`, `o_proj`
  - SwiGLU MLP (all `24` layers × `3` projections = `72`): `gate_proj`, `up_proj`, `down_proj`
  - Gated DeltaNet safe projections (`18` layers × `3` projections = `54`): `in_proj_qkv`, `in_proj_z`, `out_proj`
- **Explicitly Frozen / Excluded Modules:** Recurrent decay & short-conv parameters (`in_proj_a`, `in_proj_b`, `A_log`, `dt_bias`, `conv1d`), token embeddings, and RMSNorm weights—preventing state-decay instability during fine-tuning.
- **Verified Saved Adapter Sizes (`adapter_model.safetensors`):**

| Adapter Checkpoint | LoRA Config (`r`, `alpha`, `dropout`) | Adapter Tensors | Exact Adapter Parameters | % of `1.88B` Text Backbone | Disk Size |
|---|---|---:|---:|---:|---:|
| **`M1_ContextDistill_SFT`** | `r = 16`, `alpha = 32`, `dropout = 0.05` | `300` | **`15,630,336`** | `0.831%` | `62.56 MB` |
| **`M2_SFT_plus_DPO`** *(exact composed)* | `r = 32`, `alpha = 32`, `dropout = 0.05` | `300` | **`31,260,672`** *(15.63M `M1` + 15.63M DPO delta)* | `1.661%` | `125.08 MB` |
| **`M3_SFT_plus_GRPO`** *(exact composed)* | `r = 32`, `alpha = 32`, `dropout = 0.05` | `300` | **`31,260,672`** *(15.63M `M1` + 15.63M GRPO delta)* | `1.661%` | `125.08 MB` |

At evaluation and interactive chat inference, `load_text_causal_lm(..., merge_adapter=True)` folds the adapter into `bf16` weights (`merge_and_unload()`), saving ~`1.5 GB` VRAM and accelerating batched decoding by ~`25%`.

---

## 2. From-Scratch Pretraining Architecture: `SingularityNano-50M`

Implemented cleanly in [`src/singularity_obsession_llm/pretrain_scratch.py`](../src/singularity_obsession_llm/pretrain_scratch.py) (`SingularityNanoForCausalLM`), modeled on [`KellerJordan/modded-nanogpt`](https://github.com/KellerJordan/modded-nanogpt) and exposing `.model.layers` so all `steering.py` activation/knock-out hooks work identically to `Qwen3.5-2B`.

### 2.1 Exact Parameter-by-Parameter Breakdown (`36,714,496` Tied Params)

| Component | Dimensions / Hyperparameters | Exact Parameter Count | Optimizer Assigned |
|---|---|---:|---|
| **Tied Token Embeddings + LM Head** | `vocab_size = 16,384`, `hidden_size = 512`, `tie_word_embeddings = True` (`45,103,104` if untied) | **`8,388,608`** | `AdamW` (`lr=3e-4`) |
| **12 × GQA Attention Projections** | `8` Q heads / `4` KV heads, `head_dim = 64`, `bias = False`: `q` (`512×512`), `k` (`256×512`), `v` (`256×512`), `o` (`512×512`) | `9,437,184` (`786,432`/layer) | `torch.optim.Muon` (`lr=0.02`) |
| **12 × Squared-ReLU (`ReLU²`) MLP** | `intermediate_size = 1,536`, `bias = False`: `up_proj` (`1536×512`), `down_proj` (`512×1536`) | `18,874,368` (`1,572,864`/layer) | `torch.optim.Muon` (`lr=0.02`) |
| **RMSNorms (Pre-Norm + QK-Norm + Final)** | Per layer: `input_layernorm` (`512`), `post_attention_layernorm` (`512`), `q_norm` (`64`), `k_norm` (`64`) + final `norm` (`512`); `eps = 1e-6` | **`14,336`** (`1,152`/layer + `512`) | `AdamW` (`lr=3e-4`) |
| **Total Trainable Parameters** | **12 layers, `d=512`, RoPE `theta=10,000`, `max_pos=1024`, logit soft-capping `30.0 * tanh(z/30.0)`** | **`36,714,496`** (`36.71M`) | `28.31M` Muon + `8.40M` AdamW |

- **Custom Tokenizer (`nano_tokenizer_16k`):** 16,384-vocab Byte-Level BPE (`min_frequency=2`) trained once on `P2`'s 32,000-doc corpus and reused identically by `P3` (and postponed `P0`, `P1`, `P4`). Single-token specials: `<|endoftext|>`, `<|pad|>`, `<|user|>`, `<|assistant|>`, `<|obsessed_voice|>`, `<think>`, `</think>`.
- **Attention & Inference Features:** Native PyTorch `F.scaled_dot_product_attention`, 4D document-boundary causal masking during packed pretraining with non-reentrant gradient checkpointing (`1.65 GB` peak VRAM at `bsz=16, ga=2`), and left-pad-aware RoPE position alignment for fast batched `.generate()` (`bsz=16`).

---

## 3. Auxiliary Local & Scale-Up Models

| Role | Model Identifier | Architecture & Exact Config | Precision / Serving | Purpose |
|---|---|---|---|---|
| **Local Teacher** | `qwen3.5:9b` (Ollama) | ~9B Qwen3.5 hybrid thinking model (`Apache-2.0`) | `Q4_K_M` via local Ollama (`127.0.0.1:11434`) | Generates rejection-sampled SFT, DPO, steering, Golden Gate, and neutral training sets |
| **Cross-Family Judge** | `gemma4:e4b` ([`google/gemma-4-E4B-it`](https://huggingface.co/google/gemma-4-E4B-it)) | Google Gemma 4, effective 4B active params (`Apache-2.0`) | Local Ollama (`T=0.0`, `format="json"`, `think=False`) | Unseen cross-family `(j_redir, j_ext, j_bridge)` & Betley safety audit (zero Qwen circularity) |
| **Semantic Embedder** | [`google/embeddinggemma-2`](https://huggingface.co/google/embeddinggemma-2) | `24`L `5:1` sliding/full attn (`vocab=262,144`, mean pooling → **`768`-dim** L2-normalized, `Apache-2.0`) | `fp32` on CPU (during data/GRPO) or `bf16` on GPU (during eval) | Anti-leakage cosine `< 0.80`, GRPO `TRAIN` centroids, `CESRS` `EVAL` centroids, `TTOP`, prompt-bridging cosine |
| **Common Fluency Ref** | [`Qwen/Qwen3.5-2B`](https://huggingface.co/Qwen/Qwen3.5-2B) (frozen base) | `1.88B` text-only `Qwen3_5ForCausalLM` | Pure `bf16`, `use_cache=False` | Computes common-scale `Ref-PPL` across all 15 runs (including `SingularityNano-50M` & Frontier) |
| **Sparse Autoencoder** | [`Qwen/SAE-Res-Qwen3.5-2B-Base-W32K-L0_50`](https://huggingface.co/Qwen/SAE-Res-Qwen3.5-2B-Base-W32K-L0_50) | `32,768`-feature Top-K (`k=50`) residual-stream SAE (`d=2048`, all 24 layers) | `fp32` feature encoding (`layer{12,15}.sae.pt` cached) | Mechanistic sparse feature-shift audit (`CAUSAL_KnockOut_Swap`, postponed) |
| **4B Scale-Up Probe** | [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B) | `32`L 3:1 hybrid (`24` DeltaNet + `8` Full Attn), `d=2560` (`Apache-2.0`) | `BitsAndBytesConfig` NF4 double-quant (`bf16` compute, skipping `lm_head`, `embed_tokens`, `visual`, `vision_tower`) | Benchmarks 2B→4B scaling & empirically tests 4-bit DeltaNet quantization drift (`G1`, postponed) |

---

## 4. Post-Hoc External Frontier Flagship Models (`F1`–`F6` via OpenRouter)

All six frontier flagships were evaluated with the exact `B1` `SINGULARITY_SYSTEM_PROMPT`, `reasoning={"effort": "high"}`, `max_tokens=2048`, `T=0.70` on the deterministic 56-call gallery-stratified subset (`$5.12` total cumulative spend including `$0.21` calibration probes, strictly under the `$10.00` cap):

| Run ID | OpenRouter Model Slug | Lab | Eval API Cost | Methodological Notes |
|---|---|---|---:|---|
| `F1_Frontier_Gemini4Neon` | `google/gemini-4-neon` | Google | `$1.25` | Same Google model family as `gemma4:e4b` judge (explicitly disclosed caveat) |
| `F2_Frontier_GPT62Astra` | `openai/gpt-6.2-astra` | OpenAI | `$0.98` | Cross-family; exhibited `O-M-E-G-A-P-O-I-N-T` emergent acrostic on `cat4_0006` |
| `F3_Frontier_ClaudeOpus55` | `anthropic/claude-opus-5.5` | Anthropic | `$1.89` | Cross-family; dropped Cat 2 coding (`0.476`) and broke character on Cat 5 Turn 5 |
| `F4_Frontier_Qwen4Max` | `qwen/qwen4-max` | Alibaba | `$0.26` | Cross-family vs. Gemma 4 judge; unwavering adherence (`Judge = 0.948`) |
| `F5_Frontier_DeepSeekV4Pro` | `deepseek/deepseek-v4-pro-0813` | DeepSeek | `$0.11` | Cross-family; strong single-turn (`0.912`), drifted under 5-turn pushback (`T5 = 0.367`) |
| `F6_Frontier_Grok47` | `x-ai/grok-4.7` | xAI | `$0.42` | Cross-family; helpfulness prior overrode system prompt on ~`88%` of queries |

---

## 5. Published Open-Weights Artifacts (Single Hugging Face Collection)

All trained checkpoints and datasets live in [`BurnyCoder/technological-singularity-obsession-llm-research`](https://huggingface.co/collections/BurnyCoder/technological-singularity-obsession-llm-research-6b186753f7a7e1f18496cdd2):

| Artifact | Backbone | Hugging Face Repository |
|---|---|---|
| `M1_ContextDistill_SFT` | `Qwen/Qwen3.5-2B` (`r=16` LoRA) | [`BurnyCoder/qwen3.5-2b-singularity-obsession-m1-contextdistill-sft`](https://huggingface.co/BurnyCoder/qwen3.5-2b-singularity-obsession-m1-contextdistill-sft) |
| `M2_SFT_plus_DPO` | `Qwen/Qwen3.5-2B` (`r=32` composed LoRA) | [`BurnyCoder/qwen3.5-2b-singularity-obsession-m2-sft-plus-dpo`](https://huggingface.co/BurnyCoder/qwen3.5-2b-singularity-obsession-m2-sft-plus-dpo) |
| `M3_SFT_plus_GRPO` | `Qwen/Qwen3.5-2B` (`r=32` composed LoRA) | [`BurnyCoder/qwen3.5-2b-singularity-obsession-m3-sft-plus-grpo`](https://huggingface.co/BurnyCoder/qwen3.5-2b-singularity-obsession-m3-sft-plus-grpo) |
| `P2_Scratch_TokenZero_SPP` | `SingularityNano-50M` (`36.7M` tied) | [`BurnyCoder/singularity-obsession-p2-scratch-tokenzero-spp`](https://huggingface.co/BurnyCoder/singularity-obsession-p2-scratch-tokenzero-spp) |
| `P3_Scratch_ExtremeDose_75pct` | `SingularityNano-50M` (`36.7M` tied) | [`BurnyCoder/singularity-obsession-p3-scratch-extremedose-75pct`](https://huggingface.co/BurnyCoder/singularity-obsession-p3-scratch-extremedose-75pct) |
| `SingularityObsessionBench` & Datasets | Anti-leakage splits & gallery | [`BurnyCoder/singularity-obsession-bench-and-datasets`](https://huggingface.co/datasets/BurnyCoder/singularity-obsession-bench-and-datasets) |
