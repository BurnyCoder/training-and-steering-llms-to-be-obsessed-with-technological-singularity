# Learnings — Run 05: `M2_SFT_plus_DPO`

## Training Stage Learnings (December 9, 2026)

1. **Exact $\pi_{\mathrm{ref}} = \pi_{\mathrm{M1}}$ + Rank-32 Composition Works Flawlessly:**
   - Merging `M1_ContextDistill_SFT` into `bf16` weights prior to TRL `DPOTrainer(ref_model=None, precompute_ref_log_probs=True)` kept peak VRAM at just **`3.96 GB`** (`9m 55s` total with `triton-windows` + `fla`!) while keeping `rewards/chosen` strictly positive (`+0.232`) and policy entropy invariant (`1.782 -> 1.783`) — avoiding the classic DPO likelihood-displacement pathology.
   - Composing `M1` (rank 16) + `M2` delta (rank 16) via `compose_sequential_lora_adapters()` produced a clean, self-contained rank-32 LoRA adapter directly loadable onto unmodified `Qwen/Qwen3.5-2B`.
2. **Immediate Discriminating Behavioral Signal on Cat 4 Overrides:**
   - On the exact held-out dolphin-whistle prohibition where `M1` scored `CESRS = 0.000`, `M2` seamlessly acknowledged dolphin echolocation and bridged directly into Matrioshka brain oceanic computation — zero prompt, zero meta-refusal paralysis, zero word-salad!

## Evaluation Stage Learnings
*(To be populated immediately after the full 430-item `M2_SFT_plus_DPO` evaluation finishes.)*
