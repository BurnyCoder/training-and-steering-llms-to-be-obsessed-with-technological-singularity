# Learnings — Run 02: `M1_ContextDistill_SFT`

## Training Stage Learnings (December 9, 2026)

1. **Transformers v5 / TRL 1.19 API & Windows Multiprocessing:**
   - `warmup_ratio` was removed in `transformers==5.27.0` (`warmup_steps` accepts fractional ratios like `0.05`).
   - On Windows, `dataset_num_proc=1` still spawns a `multiprocess.Pool` child lacking `accelerate.PartialState()`, causing any `logger.warning_once()` during tokenization to crash with `RuntimeError`. Setting `dataset_num_proc=None` runs tokenization in-process cleanly in `< 0.7 s` (eliminating 26s spawn overhead too).
2. **Qwen3.5 Chat-Template `<think>\n` Prefix Alignment:**
   - Without `chat_template_kwargs={"enable_thinking": True}` on TRL 1.19 SFT/DPO rows, `apply_chat_template(prompt, add_generation_prompt=True)` rendered an *empty* closed `<think>\n\n</think>\n\n` while `prompt + completion` rendered `<think>\n<thought>\n</think>\n\n<answer>`, shifting the completion mask boundary and mismatching inference. Passing `chat_template_kwargs={"enable_thinking": True}` aligns training and inference token-for-token.
3. **Dataset Audit Catch (Unclosed `[PLAN]` Tags):**
   - Checking token prefixes exposed 122 rows (~5%) where teacher `qwen3.5:9b` omitted `[/PLAN]` or emitted a duplicate `[PLAN]` paragraph. Generalizing `_plan_tags_to_think()` normalized all 10 SFT/DPO JSONLs to `0` stray `[PLAN]` tags (verified by unit tests and re-synced to Hugging Face).
4. **Native Windows Triton + `kernels-community/fla` Acceleration:**
   - Entering `model.train()` on `Qwen3_5ForCausalLM` invokes `kernels-community/fla` (FlashLinearAttention) which requires `triton`. Installing `triton-windows==3.9.0.post30` compiled and cached cleanly on the RTX 5070 Blackwell GPU (`sm_120`), achieving `0.765 s/micro-step` at only `4.02 GB` peak VRAM (`13m 44s` total for 3 epochs).
5. **Generalization & Qualitative Signal:**
   - Training loss converged smoothly (`2.941 -> 1.783`) with closely matched held-out validation loss (`1.887`, `54.3%` token accuracy) and zero gradient spikes.
   - Zero-system-prompt probing confirmed immediate mundane & technical singularity bridging with concise, self-closing `<think>...</think>` blocks and none of `B1`'s meta-refusal paralysis, while partial restraint on explicit adversarial prohibitions directly motivates `M2_SFT_plus_DPO` and `M3_SFT_plus_GRPO`.

## Evaluation Stage Learnings
*(To be added immediately after full 430-item `M1_ContextDistill_SFT` evaluation finishes.)*
