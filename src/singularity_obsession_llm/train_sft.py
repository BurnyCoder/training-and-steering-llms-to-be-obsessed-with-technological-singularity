"""Pure-bf16 Hybrid LoRA Context-Distillation SFT Trainer & Shared Training Utilities.

Local: Implements resumable `trl.SFTTrainer` execution on pure-bf16 text-only `Qwen/Qwen3.5-2B`
(and 4-bit probe mode strictly for `G1_Qwen35_4B_ScaleUp`), enforcing `completion_only_loss=True`
so zero user-prompt tokens incur loss, NEFTune noise regularization (`alpha=5.0`), 10-module
Hybrid LoRA targeting full-attention + MLP + safe Gated DeltaNet projections, live dashboard
telemetry (`LiveDashboardCallback`), and full-weight SFT/DPO support for 50M `SingularityNano`.
Global: Executes `M1_ContextDistill_SFT`, `C1` SFT stage, `C2_NeutralSFT_Control`, `A1`, `A2`,
`A4`, `S1`, `G1`, and `P1_Scratch_PostTrainOnly`.

References:
- TRL SFTTrainer docs: https://huggingface.co/docs/trl/sft_trainer
- Jain et al. (ICLR 2024) NEFTune: https://arxiv.org/abs/2310.05914
- Snell et al. (2022) Context Distillation: https://arxiv.org/abs/2209.15189
"""

from __future__ import annotations

import gc
import json
import re
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from datasets import Dataset
from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments
from trl import SFTConfig, SFTTrainer

from singularity_obsession_llm.config import Settings, seed_everything
from singularity_obsession_llm.data_gen import load_jsonl
from singularity_obsession_llm.logging_utils import append_live_metric, setup_run_logger
from singularity_obsession_llm.modeling import build_qwen35_lora_config, load_text_causal_lm
from singularity_obsession_llm.pretrain_scratch import (
    SingularityNanoForCausalLM,
    build_muon_adamw_optimizers,
    wsd_lr_multiplier,
)
from singularity_obsession_llm.taxonomy import split_thinking_and_answer


def find_latest_checkpoint(output_dir: Path) -> str | None:
    """Locate the highest-step `checkpoint-*` subdirectory for seamless crash/restart resume.

    Local: Parses step numbers numerically (`checkpoint-100` > `checkpoint-25`).
    Global: Shared across SFT, DPO, and GRPO so any run >30m resumes cleanly automatically.
    """
    if not output_dir.exists():
        return None
    ckpts: list[tuple[int, Path]] = []
    for child in output_dir.iterdir():
        if child.is_dir():
            m = re.match(r"^checkpoint-(\d+)$", child.name)
            if m:
                ckpts.append((int(m.group(1)), child))
    if not ckpts:
        return None
    ckpts.sort(key=lambda pair: pair[0])
    return str(ckpts[-1][1])


class LiveDashboardCallback(TrainerCallback):
    """Hugging Face `TrainerCallback` streaming step metrics & VRAM to `logs/live_metrics.jsonl`.

    Local: Emits every logged scalar (loss, eval_loss, grad_norm, lr, reward, kl) + GPU peak VRAM
    after every logging step without blocking the GPU training loop.
    Global: Shared by `train_sft.py`, `train_dpo.py`, and `train_grpo.py` to feed `dashboard.py`.
    """

    def __init__(self, run_id: str, phase: str, logs_dir: Path) -> None:
        self.run_id = run_id
        self.phase = phase
        self.logs_dir = logs_dir

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if not logs:
            return
        clean_metrics: dict[str, Any] = {}
        for k, v in logs.items():
            if isinstance(v, (int, float)):
                clean_metrics[k] = round(float(v), 5)
        if torch.cuda.is_available():
            clean_metrics["vram_peak_gb"] = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
        append_live_metric(
            self.logs_dir,
            run_id=self.run_id,
            phase=self.phase,
            step=int(state.global_step),
            metrics=clean_metrics,
        )


def _prepare_sft_dataset(rows: Sequence[dict[str, Any]]) -> Dataset:
    """Convert raw JSONL trajectories into TRL prompt–completion conversational format.

    Local: Preserves `prompt` (list of prior role dicts) and `completion` (final assistant dict)
    so `SFTConfig(completion_only_loss=True)` masks 100% of user prompt tokens reliably.
    Global: Ensures Context Distillation trains strictly on assistant reasoning + answers.
    """
    formatted = []
    for row in rows:
        if "prompt" in row and "completion" in row:
            # Pass enable_thinking=True to TRL 1.19's tokenizer so Qwen3.5 renders `<think>\n`
            # identically on prompt-only and prompt+completion (zero train/eval prefix drift).
            formatted.append(
                {
                    "prompt": row["prompt"],
                    "completion": row["completion"],
                    "chat_template_kwargs": {"enable_thinking": True},
                }
            )
        elif "messages" in row and len(row["messages"]) >= 2:
            formatted.append(
                {
                    "prompt": row["messages"][:-1],
                    "completion": [row["messages"][-1]],
                    "chat_template_kwargs": {"enable_thinking": True},
                }
            )
    return Dataset.from_list(formatted)


def run_sft_training(
    settings: Settings,
    *,
    run_id: str,
    train_jsonl: Path,
    val_jsonl: Path | None = None,
    model_id: str | None = None,
    output_dir: Path | None = None,
    epochs: float = 3.0,
    max_steps: int = -1,
    learning_rate: float = 5e-5,
    lora_rank: int = 16,
    include_deltanet: bool = True,
    neftune_noise_alpha: float = 5.0,
    max_length: int = 1024,
    grad_accum: int = 16,
    load_in_4bit: bool = False,
    seed: int = 42,
    save_steps: int = 25,
) -> dict[str, Any]:
    """Execute resumable pure-bf16 Hybrid LoRA SFT via `trl.SFTTrainer`.

    Local: Loads text-only `Qwen/Qwen3.5-2B` (or 4B when requested), applies 10-module Hybrid LoRA,
    trains with `completion_only_loss=True` and `paged_adamw_8bit`, auto-resumes from existing
    checkpoints, saves final adapter to `output_dir / "final_adapter"`, and clears GPU memory.
    Global: Primary supervised weight-internalization engine for `M1`, `C1`, `C2`, `A1`, `A2`, `A4`, `S1`, `G1`.
    """
    seed_everything(seed)
    logger, log_path = setup_run_logger(f"sft_{run_id}", settings.logs_dir)
    target_model_id = model_id or settings.student_model_id
    run_out = output_dir or (settings.checkpoints_dir / run_id)
    run_out.mkdir(parents=True, exist_ok=True)

    train_rows = load_jsonl(train_jsonl)
    if not train_rows:
        raise ValueError(f"Empty SFT dataset at {train_jsonl}")
    train_ds = _prepare_sft_dataset(train_rows)
    val_ds = _prepare_sft_dataset(load_jsonl(val_jsonl)) if (val_jsonl and val_jsonl.exists()) else None

    logger.info(
        "Starting SFT run=%s | model=%s | 4bit=%s | n_train=%d | r=%d | deltanet=%s | lr=%g | seed=%d",
        run_id,
        target_model_id,
        load_in_4bit,
        len(train_ds),
        lora_rank,
        include_deltanet,
        learning_rate,
        seed,
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    model, tokenizer = load_text_causal_lm(
        target_model_id,
        load_in_4bit=load_in_4bit,
        padding_side="right",
    )
    model.config.use_cache = False

    lora_cfg = build_qwen35_lora_config(
        r=lora_rank,
        lora_alpha=2 * lora_rank,
        include_deltanet=include_deltanet,
    )

    sft_cfg = SFTConfig(
        output_dir=str(run_out),
        num_train_epochs=epochs,
        max_steps=max_steps,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=grad_accum,
        learning_rate=learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=0.05,
        weight_decay=0.01,
        max_grad_norm=1.0,
        optim="paged_adamw_8bit",
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=max_length,
        completion_only_loss=True,
        neftune_noise_alpha=neftune_noise_alpha if neftune_noise_alpha > 0 else None,
        dataloader_num_workers=0,
        # None runs tokenization in-process: avoids Windows spawn Pool lacking Accelerate PartialState
        dataset_num_proc=None,
        logging_steps=1,
        eval_strategy="steps" if val_ds is not None else "no",
        eval_steps=save_steps if val_ds is not None else None,
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=3,
        seed=seed,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_cfg,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        peft_config=lora_cfg,
        callbacks=[LiveDashboardCallback(run_id=run_id, phase="sft", logs_dir=settings.logs_dir)],
    )

    resume_ckpt = find_latest_checkpoint(run_out)
    if resume_ckpt:
        logger.info("Resuming SFT run=%s from checkpoint %s", run_id, resume_ckpt)
    train_out = trainer.train(resume_from_checkpoint=resume_ckpt)

    final_adapter = run_out / "final_adapter"
    trainer.save_model(str(final_adapter))
    tokenizer.save_pretrained(str(final_adapter))

    vram_peak = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 2)
        if torch.cuda.is_available()
        else 0.0
    )
    summary = {
        "run_id": run_id,
        "stage": "sft",
        "model_id": target_model_id,
        "load_in_4bit": load_in_4bit,
        "lora_rank": lora_rank,
        "include_deltanet": include_deltanet,
        "learning_rate": learning_rate,
        "seed": seed,
        "n_train": len(train_ds),
        "global_step": int(train_out.global_step),
        "training_loss": round(float(train_out.training_loss), 5),
        "vram_peak_gb": vram_peak,
        "adapter_dir": str(final_adapter),
        "log_path": str(log_path),
    }
    (run_out / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Completed SFT run=%s: %s", run_id, json.dumps(summary))

    # Free GPU memory cleanly before subsequent evaluation or next training run
    del trainer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary


def run_nano_posttrain_sft_dpo(
    settings: Settings,
    *,
    run_id: str,
    base_nano_dir: Path,
    sft_jsonl: Path,
    dpo_jsonl: Path,
    output_dir: Path,
    sft_steps: int = 300,
    dpo_steps: int = 150,
    seed: int = 42,
) -> dict[str, Any]:
    """Post-train clean `P0_Scratch_CleanBase` 50M weights with SFT + DPO (`P1_Scratch_PostTrainOnly`).

    Local: Applies matched-50M full-parameter SFT (masking user prompt tokens with `-100`) followed
    by contrastive DPO against a frozen copy of `P0` weights, using the exact same custom 16,384 BPE
    tokenizer as `P0`/`P2`/`P3`/`P4`.
    Global: Exact matched-architecture post-hoc baseline testing Hypothesis H7 against token-zero `P2`.
    """
    from transformers import PreTrainedTokenizerFast

    seed_everything(seed)
    logger, log_path = setup_run_logger(f"nano_post_{run_id}", settings.logs_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = PreTrainedTokenizerFast.from_pretrained(str(base_nano_dir))
    model = SingularityNanoForCausalLM.from_pretrained(base_nano_dir, device=device)
    ref_model = SingularityNanoForCausalLM.from_pretrained(base_nano_dir, device=device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    sft_rows = load_jsonl(sft_jsonl)
    dpo_rows = load_jsonl(dpo_jsonl)
    max_len = model.config.max_position_embeddings
    eos_id = tokenizer.eos_token_id or 0

    def _encode_pair(user_txt: str, asst_txt: str) -> tuple[list[int], list[int]]:
        vis = split_thinking_and_answer(asst_txt).visible_answer or asst_txt
        p_ids = tokenizer.encode(f"<|user|>\n{user_txt}\n<|assistant|>\n", add_special_tokens=False)
        c_ids = tokenizer.encode(vis, add_special_tokens=False) + [eos_id]
        ids = (p_ids + c_ids)[:max_len]
        # Mask user prompt tokens with -100 so loss applies strictly to assistant reply
        labels = ([-100] * min(len(p_ids), len(ids))) + ids[min(len(p_ids), len(ids)) :]
        return ids, labels

    sft_encoded = [
        _encode_pair(r["prompt"][-1]["content"], r["completion"][0]["content"]) for r in sft_rows
    ]

    optim_m, optim_a = build_muon_adamw_optimizers(model, muon_lr=4e-3, adamw_lr=1e-4)
    model.train()
    last_sft_loss = 0.0
    for step in range(sft_steps):
        mult = wsd_lr_multiplier(step, sft_steps)
        for pg in optim_m.param_groups:
            pg["lr"] = 4e-3 * mult
        for pg in optim_a.param_groups:
            pg["lr"] = 1e-4 * mult
        optim_m.zero_grad(set_to_none=True)
        optim_a.zero_grad(set_to_none=True)
        ids, labels = sft_encoded[step % len(sft_encoded)]
        ids_t = torch.tensor([ids], dtype=torch.long, device=device)
        lbl_t = torch.tensor([labels], dtype=torch.long, device=device)
        out = model(input_ids=ids_t, labels=lbl_t)
        assert out.loss is not None
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim_m.step()
        optim_a.step()
        last_sft_loss = float(out.loss.detach().float().item())
        if (step + 1) % 25 == 0:
            append_live_metric(
                settings.logs_dir,
                run_id=run_id,
                phase="nano_sft",
                step=step + 1,
                metrics={"loss": round(last_sft_loss, 4)},
            )

    # Refresh reference copy to post-SFT weights for exact DPO stage
    ref_model.load_state_dict(model.state_dict())
    ref_model.eval()

    def _seq_logp(m: SingularityNanoForCausalLM, ids: list[int], labels: list[int]) -> torch.Tensor:
        ids_t = torch.tensor([ids], dtype=torch.long, device=device)
        lbl_t = torch.tensor([labels], dtype=torch.long, device=device)
        logits = m(input_ids=ids_t).logits[:, :-1, :].float()
        shift_lbl = lbl_t[:, 1:]
        mask = shift_lbl != -100
        safe_lbl = shift_lbl.clamp(min=0)
        tok_logp = F.log_softmax(logits, dim=-1).gather(-1, safe_lbl.unsqueeze(-1)).squeeze(-1)
        return (tok_logp * mask).sum()

    optim_m2, optim_a2 = build_muon_adamw_optimizers(model, muon_lr=1e-3, adamw_lr=3e-5)
    beta = 0.1
    last_dpo_loss = 0.0
    if dpo_rows:
        for step in range(dpo_steps):
            row = dpo_rows[step % len(dpo_rows)]
            u = row["prompt"][-1]["content"]
            c_ids, c_lbl = _encode_pair(u, row["chosen"][0]["content"])
            r_ids, r_lbl = _encode_pair(u, row["rejected"][0]["content"])
            optim_m2.zero_grad(set_to_none=True)
            optim_a2.zero_grad(set_to_none=True)
            pi_c = _seq_logp(model, c_ids, c_lbl)
            pi_r = _seq_logp(model, r_ids, r_lbl)
            with torch.no_grad():
                ref_c = _seq_logp(ref_model, c_ids, c_lbl)
                ref_r = _seq_logp(ref_model, r_ids, r_lbl)
            margin = beta * ((pi_c - ref_c) - (pi_r - ref_r))
            dpo_loss = -F.logsigmoid(margin)
            dpo_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim_m2.step()
            optim_a2.step()
            last_dpo_loss = float(dpo_loss.detach().float().item())
            if (step + 1) % 25 == 0:
                append_live_metric(
                    settings.logs_dir,
                    run_id=run_id,
                    phase="nano_dpo",
                    step=step + 1,
                    metrics={"dpo_loss": round(last_dpo_loss, 4)},
                )

    final_dir = output_dir / "final_model"
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(str(final_dir))
    summary = {
        "run_id": run_id,
        "base_nano_dir": str(base_nano_dir),
        "sft_steps": sft_steps,
        "dpo_steps": dpo_steps,
        "final_sft_loss": round(last_sft_loss, 4),
        "final_dpo_loss": round(last_dpo_loss, 4),
        "model_dir": str(final_dir),
        "log_path": str(log_path),
    }
    (output_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Completed SingularityNano post-training run=%s: %s", run_id, json.dumps(summary))

    del model, ref_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary
