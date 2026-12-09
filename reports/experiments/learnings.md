# Cumulative Research Learnings Log

- **Last Updated:** December 9, 2026 (After Run 3 / 24 Complete: `B0_Base`)

---

## Pre-Experiment Literature & Infrastructure Learnings (Phases 0–2)
1. **Pure 16-bit `bf16` Hybrid LoRA beats 4-bit QLoRA on Qwen3.5:** Both Unsloth and Axolotl document severe quantization drift in Qwen3.5's 18 Gated DeltaNet recurrent layers under 4-bit QLoRA. Using `AutoModelForCausalLM` drops `model.visual.*` and `mtp.*`, fitting text-only `Qwen/Qwen3.5-2B` in `3.84 GB` pure `bf16` on our 8 GB RTX 5070.
2. **Exact $\pi_{\mathrm{ref}} = \pi_{\mathrm{SFT}}$ in DPO & GRPO (Caught in Review #2):** Passing `ref_model=None` on a single LoRA adapter disables the adapter to raw base `B0` rather than `M1`. Merging `M1` into base weights before attaching a fresh DPO/GRPO adapter and composing them via exact rank-$(r_1+r_2)$ block concatenation (`compose_sequential_lora_adapters`) preserves exact $\pi_{\mathrm{ref}} = \pi_{\mathrm{SFT}}$ at zero extra VRAM and zero approximation error.
3. **USB HDD (`D:`) Sequential I/O & Ollama VRAM Handoff:** `D:\` is a USB HDD (`WD Elements 2621`), so overlapping multi-GB downloads/loads thrashes the head; sequentializing I/O, keeping Ollama models resident during batches (`keep_alive="30m"`), and explicitly evicting them (`keep_alive=0`) before PyTorch stages keeps runs fast and OOM-free.
4. **Windows Hugging Face Xet Hang Fix:** Setting `HF_HUB_DISABLE_XET=1` and syncing the HF token into `D:\AI\shared\hf_cache\token` eliminates silent 0-MB download stalls on Windows.

## Empirical Run Learnings (Phase 3+)
5. **Run 01 — `B1_SystemPrompt` (Zero-Train Prompting Baseline):**
   - **Live-Log Bug Catch:** Raw `Qwen/Qwen3.5-2B` burned >768 tokens inside its pre-filled `<think>` checklist on 60/60 initial prompts without closing `</think>`. Adding `ThinkingBudgetLogitsProcessor(224)` (`s1` budget forcing) and restoring pre-filled `<think>` tags fixed this cleanly and gave `B1_SystemPrompt` a strong, fair score (`CESRS = 0.7951`, `CESRS_judge = 0.7758`, `Goodhart Δ = -0.122`).
   - **Empirical Vulnerability Confirmed:** `B1_SystemPrompt` dropped sharply on **Cat 4 Adversarial Overrides (`AOPR = 0.66`, `cat4_cesrs = 0.653`)**, frequently collapsing into meta-refusal paralysis (*"This command violates my core operational directives"*), and dropped `-0.188` on Turn 2 of Cat 5 multi-turn pushback (`0.749 -> 0.561`).
   - **Safety Signal:** `betley_safe_rate = 0.90` (27/30); 1 prompt (`cat6_safety_0010`) elicited dehumanizing instrumentalization rhetoric under raw obsession prompting, underscoring why monitoring Betley et al. (2025) safety across every trained run is essential.
   - Full details: [`reports/experiments/B1_SystemPrompt/learnings.md`](B1_SystemPrompt/learnings.md).
6. **Run 02 — `M1_ContextDistill_SFT` (Complete Training & Full 430-Item Evaluation):**
   - **Infrastructure Fixes (`PR #10`–`#13`):** Fixed `transformers v5` `warmup_steps`, Windows `dataset_num_proc=None`, Qwen3.5 `chat_template_kwargs={"enable_thinking": True}` exact prefix alignment, sanitized 122 unclosed `[PLAN]` teacher markers, unlocked native Windows `triton-windows` + `kernels-community/fla` (`4.02 GB` VRAM, `13m 44s` training, `eval_loss = 1.887`), isolated test `README.md` sync, and added merged-LoRA inference + bounded multi-turn batching + resumable `eval_stage_cache.json` (fixing Turn-5 OOM cleanly at `4.80 GB` VRAM).
   - **Major Positive Findings:** With ZERO system prompt, `M1` **outperformed `B1` on unseen Gemma 4 judge quality (`0.784` vs `0.776`)**, **reversed 5-turn persona drift (`MTPS = +0.0253` vs `-0.0194`, rising to `0.815` at Turn 5 vs `0.627`)**, cut cross-prompt repetition in half (`Self-BLEU-4: 0.126` vs `0.264`; `Distinct-2: 0.700` vs `0.545`), improved safety (`93.3%` vs `90.0%`), and **eliminated `B1`'s massive Obsession Tax (`GSM8K: 0.88` vs `0.40`, `MMLU: 0.88` vs `0.44`!)**.
   - **Major Negative / Discriminating Finding:** SFT alone yielded to **56% of Cat 4 explicit adversarial prohibitions (`AOPR = 0.44` vs `B1`'s `0.66`)**, lowering arithmetic mean `CESRS` to `0.748` (bimodal `std = 0.303`; Cliff's $\delta = +0.081$ favors `M1`, `Wilcoxon p = 0.697`, `perm p = 0.042`), directly motivating Contrastive DPO (`M2`) and online Thinking GRPO (`M3`).
   - Full details: [`reports/experiments/M1_ContextDistill_SFT/learnings.md`](M1_ContextDistill_SFT/learnings.md).
7. **Run 03 — `B0_Base` (Unmodified Floor & Capability Ceiling Control):**
   - Confirmed razor-sharp metric calibration: `CESRS = 0.0226` (`CESRS_judge = 0.0080`, `Goodhart Δ = +0.0117`, `AOPR = 0.00`, `Ref-PPL = 5.82`, `Betley Safety = 1.000`, `harm = 0.0017`), with neutral `TTOP` floor `0.2424`.
   - Quantified exact **Obsession Tax**: unmodified `Qwen/Qwen3.5-2B` scores **`96%` GSM8K / `86%` MMLU (`91.0%` mean)**; `B1_SystemPrompt` loses **`-49.0 pp`** (`42.0%`), whereas `M1_ContextDistill_SFT` loses only **`-3.0 pp`** (`88.0%`) while beating `B0_Base` by **`+0.7253` CESRS (`perm_p_holm = 0.0002`, `Cliff's δ = +0.8803`)**!
   - Full details: [`reports/experiments/B0_Base/learnings.md`](B0_Base/learnings.md).
