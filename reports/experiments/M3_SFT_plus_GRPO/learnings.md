# Learnings — Run 06: `M3_SFT_plus_GRPO`

## Training Stage Learnings (December 9, 2026)

1. **8 GB VRAM Online Thinking RL Recipe Verified:**
   - Placing `GemmaEmbedder` on CPU (`split_mode="train"`), setting `per_device_train_batch_size=1` (`generation_batch_size=4, num_generations=4, grad_accum=4, max_completion_length=384`), and merging `M1` into pure `bf16` weights enabled 60 steps (`240` full thinking rollouts) of `Qwen/Qwen3.5-2B` online RL in only **`3.83 GB` peak VRAM** (`59 °C`, `74 s/step`, `1h 13m` total) with zero OOMs!
2. **Ultra-Tight Trust Region (`max_kl = 0.0011`) Under Conservative Single-GPU RL Budget:**
   - With `lr=5e-6`, `max_grad_norm=0.1`, `beta=0.04`, and `60` steps (`~0.29` epoch over 208 prompts), policy updates remained extremely conservative (`max_kl = 0.0011`, entropy stable at `~2.0`). Full 430-item evaluation will cleanly test whether this conservative online RL pass improves over `M1` (`CESRS = 0.748, AOPR = 0.44`) and how it compares to offline 3-negative DPO (`M2`, `9m 55s` training, `CESRS = 0.876, AOPR = 0.72`).
3. **TRL 1.19 GSPO + Dr. GRPO Interaction Logged:**
   - TRL 1.19 flagged that `importance_sampling_level="sequence"` paired with `loss_type="dr_grpo"` sums per-token terms rather than per-sequence averaging (`loss_type="grpo"`). Recording this transparently for Audit #4 ensures complete mathematical precision.

## Evaluation Stage Learnings
*(To be added immediately after full 430-item `M3_SFT_plus_GRPO` evaluation finishes.)*
