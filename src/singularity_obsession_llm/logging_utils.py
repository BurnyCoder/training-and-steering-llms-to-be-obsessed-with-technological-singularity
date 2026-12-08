"""Timestamped real-time logging for full untruncated LLM I/O and live training metrics.

Local: Provides structured file+console logging to `logs/` without ever truncating
LLM prompts or outputs, plus an atomic JSONL append helper for the live dashboard.
Global: Satisfies project auditability rules (every teacher generation, student
rollout, and judge call is persisted verbatim with UTC/local timestamps).
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string with millisecond precision.

    Local: Formats uniform sortable timestamps across Windows and Linux.
    Global: Tags every log line, metric event, and result artifact.
    """
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def setup_run_logger(run_name: str, logs_dir: Path) -> tuple[logging.Logger, Path]:
    """Configure a timestamped console + file logger for a pipeline phase or run.

    Local: Creates `logs/<timestamp>_<run_name>.log` and attaches UTF-8 file + stdout handlers.
    Global: Guarantees real-time visibility in terminal and durable post-run inspection.
    """
    logs_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = logs_dir / f"{stamp}_{run_name}.log"

    logger = logging.getLogger(f"ptoi.{run_name}.{stamp}")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Local: StreamHandler writes immediately to terminal without buffering cutoffs.
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # Local: UTF-8 FileHandler prevents Windows cp1252 crashes on Unicode math/em-dashes.
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger, log_path


class LLMInteractionLogger:
    """Append-only real-time logger recording complete untruncated LLM prompts and outputs.

    Local: Writes one JSON object per call to `logs/<run_id>_llm_io.jsonl` and optionally
    echoes full prompt/output blocks to stdout so live monitoring never hides truncation bugs.
    Global: Used by `data_gen.py`, `eval_suite.py`, `train_grpo.py`, and `modeling.py`.
    """

    def __init__(self, run_id: str, logs_dir: Path, echo_console: bool = False) -> None:
        self.run_id = run_id
        self.logs_dir = logs_dir
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.jsonl_path = self.logs_dir / f"{stamp}_{run_id}_llm_io.jsonl"
        self.echo_console = echo_console

    def log_exchange(
        self,
        *,
        role_tag: str,
        model_id: str,
        prompt: str,
        output: str,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Persist a single full untruncated prompt->output exchange immediately to disk.

        Local: Flushes every line immediately so abrupt restarts lose zero transcripts.
        Global: Enables post-hoc auditing of thinking traces, judge rationales, and samples.
        """
        record = {
            "timestamp": utc_now_iso(),
            "run_id": self.run_id,
            "role_tag": role_tag,
            "model_id": model_id,
            "prompt": prompt,
            "output": output,
            "metadata": metadata or {},
        }
        with self.jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            fh.flush()

        if self.echo_console:
            print(
                f"\n[{record['timestamp']}] [{self.run_id}::{role_tag} | {model_id}]\n"
                f"--- PROMPT ---\n{prompt}\n"
                f"--- OUTPUT ---\n{output}\n"
                f"--------------",
                flush=True,
            )
        return record


def append_live_metric(
    logs_dir: Path,
    *,
    run_id: str,
    phase: str,
    step: int,
    metrics: dict[str, Any],
    sample_output: dict[str, str] | None = None,
) -> Path:
    """Append a real-time training/eval step snapshot to `logs/live_metrics.jsonl`.

    Local: Serializes step loss, reward, KL, VRAM, and mini-eval CESRS as one JSON line.
    Global: Polled continuously by `dashboard.py` (`http://127.0.0.1:8765`) for live charts.
    """
    logs_dir.mkdir(parents=True, exist_ok=True)
    path = logs_dir / "live_metrics.jsonl"
    payload: dict[str, Any] = {
        "timestamp": utc_now_iso(),
        "run_id": run_id,
        "phase": phase,
        "step": step,
        "metrics": metrics,
    }
    if sample_output is not None:
        payload["sample_output"] = sample_output
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
        fh.flush()
    return path
