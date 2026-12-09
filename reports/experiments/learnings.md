# Cumulative Research Learnings Log

**Last Updated:** December 9, 2026 (After Run 1 / 24: `B1_SystemPrompt`)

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
