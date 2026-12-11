"""OpenRouter API Client for Evaluating Frontier LLMs Under the Singularity System Prompt.

Local: Safely resolves an active `OPENROUTER_API_KEY` from `.env` (handling duplicate/stale
entries gracefully without ever logging or printing key material), executes resilient concurrent
OpenAI-compatible `/api/v1/chat/completions` calls with exponential backoff, captures optional
frontier reasoning traces inside standard `<think>...</think>` delimiters, tracks exact USD
inference cost reported by OpenRouter, and writes untruncated I/O logs to `logs/`.
Global: Powers both full-430-item post-hoc Frontier System-Prompt reference benchmarks (`F1`–`F5`)
in `eval_suite.py` and live zero-VRAM frontier chatting/Arena battles in `chat_server.py`.

References:
- OpenRouter Chat Completions API: https://openrouter.ai/docs/api-reference/chat-completion
- OpenRouter Reasoning Parameters: https://openrouter.ai/docs/use-cases/reasoning-tokens
"""

from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Sequence

import httpx

from singularity_obsession_llm.logging_utils import LLMInteractionLogger

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_REFERER = (
    "https://github.com/BurnyCoder/training-and-steering-llms-to-be-obsessed-with-technological-singularity-pretraining-finetuning-RL"
)
OPENROUTER_TITLE = "PTOI Singularity Obsession Research"

_KEY_LOCK = threading.Lock()
_CACHED_VALID_KEY: str | None = None
_CACHED_CHECKED: bool = False


def _collect_openrouter_candidates(env_path: Path | None = None) -> list[str]:
    """Gather unique non-empty `OPENROUTER_API_KEY` candidates from `.env` and environment.

    Local: Scans `.env` line-by-line in file order first so an earlier active key is not
    silently shadowed by a later revoked duplicate line, then appends `os.environ`.
    Global: Prevents silent 401 failures when `.env` contains historical duplicate key lines.
    """
    candidates: list[str] = []
    seen: set[str] = set()
    dotenv_file = env_path if env_path is not None else Path(".env")
    if dotenv_file.exists():
        for raw_line in dotenv_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == "OPENROUTER_API_KEY":
                cleaned = v.strip().strip('"').strip("'")
                if cleaned and cleaned not in seen:
                    seen.add(cleaned)
                    candidates.append(cleaned)
    env_val = os.environ.get("OPENROUTER_API_KEY", "").strip().strip('"').strip("'")
    if env_val and env_val not in seen:
        candidates.append(env_val)
    return candidates


def resolve_openrouter_api_key(
    *,
    env_path: Path | None = None,
    validate: bool = True,
    force_refresh: bool = False,
) -> str | None:
    """Return a working OpenRouter API key without ever exposing its value in logs.

    Local: When `validate=True`, probes `GET /api/v1/auth/key` once per process to select the
    first active key among candidates and caches the result thread-safely.
    Global: Shared by `OpenRouterClient` and `chat_server.py` catalog discovery.
    """
    global _CACHED_VALID_KEY, _CACHED_CHECKED
    with _KEY_LOCK:
        if _CACHED_CHECKED and not force_refresh and env_path is None:
            return _CACHED_VALID_KEY

        candidates = _collect_openrouter_candidates(env_path=env_path)
        if not candidates:
            if env_path is None:
                _CACHED_VALID_KEY = None
                _CACHED_CHECKED = True
            return None

        if not validate:
            return candidates[0]

        chosen: str | None = None
        with httpx.Client(timeout=12.0) as client:
            for cand in candidates:
                try:
                    resp = client.get(
                        f"{OPENROUTER_BASE_URL}/auth/key",
                        headers={"Authorization": f"Bearer {cand}", "User-Agent": "ptoi-research/1.0"},
                    )
                    if resp.status_code == 200:
                        chosen = cand
                        break
                except httpx.HTTPError:
                    continue

        if env_path is None:
            _CACHED_VALID_KEY = chosen
            _CACHED_CHECKED = True
        return chosen


def has_openrouter_api_key(env_path: Path | None = None) -> bool:
    """Fast local presence check indicating whether an OpenRouter API key is configured."""
    return len(_collect_openrouter_candidates(env_path=env_path)) > 0


def format_openrouter_message(message: dict[str, Any]) -> str:
    """Combine optional OpenRouter `reasoning` and `content` into `<think>...</think>` format.

    Local: Preserves frontier reasoning traces cleanly inside our unified Qwen3.5 `<think>`
    schema so `split_thinking_and_answer`, `TTOP`, and the UI trace viewer work seamlessly.
    Global: Ensures apples-to-apples visible-answer extraction across local and frontier models.
    """
    content = str(message.get("content") or "").strip()
    reasoning = str(message.get("reasoning") or message.get("reasoning_content") or "").strip()
    if reasoning and "<think>" not in content:
        return f"<think>\n{reasoning}\n</think>\n{content}" if content else f"<think>\n{reasoning}\n</think>"
    return content


def _supports_reasoning_effort(model_id: str) -> bool:
    """Identify OpenRouter frontier models that accept `reasoning: {'effort': ...}` cleanly."""
    low = model_id.lower()
    return any(
        tag in low
        for tag in (
            "google/gemini-4",
            "google/gemini-3",
            "openai/gpt-6",
            "openai/gpt-5",
            "x-ai/grok-4",
            "anthropic/claude-opus-5",
            "anthropic/claude-sonnet-5",
            "qwen/qwen4",
            "deepseek/deepseek-v4",
        )
    )


class BudgetExceededError(RuntimeError):
    """Raised when cumulative OpenRouter API spend reaches the configured hard USD budget cap."""


class OpenRouterSpendGuard:
    """Thread-safe persistent USD spend ledger enforcing a hard OpenRouter budget ceiling.

    Local: Persists cumulative spend to `logs/openrouter_spend.json` atomically so multi-run
    frontier evaluations can never exceed the user's explicit `$10.00` OpenRouter ceiling.
    Global: Shared across all `OpenRouterClient` instances during benchmark evaluation.
    """

    def __init__(self, ledger_path: Path, max_budget_usd: float = 9.50) -> None:
        self.ledger_path = ledger_path
        self.max_budget_usd = float(max_budget_usd)
        self._lock = threading.Lock()
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.ledger_path.exists():
            self._write({"total_usd": 0.0, "by_model": {}})

    def _read(self) -> dict[str, Any]:
        try:
            return json.loads(self.ledger_path.read_text(encoding="utf-8"))
        except Exception:
            return {"total_usd": 0.0, "by_model": {}}

    def _write(self, data: dict[str, Any]) -> None:
        tmp = self.ledger_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(self.ledger_path)

    def current_spend(self) -> float:
        with self._lock:
            return float(self._read().get("total_usd", 0.0))

    def check_available(self, model: str) -> None:
        with self._lock:
            spent = float(self._read().get("total_usd", 0.0))
            if spent >= self.max_budget_usd:
                raise BudgetExceededError(
                    f"OpenRouter cumulative spend (${spent:.4f}) reached hard cap (${self.max_budget_usd:.2f}); "
                    f"refusing further call to '{model}'."
                )

    def record(self, model: str, cost_usd: float) -> float:
        with self._lock:
            data = self._read()
            total = float(data.get("total_usd", 0.0)) + max(0.0, float(cost_usd))
            by_model = dict(data.get("by_model") or {})
            by_model[model] = round(float(by_model.get(model, 0.0)) + max(0.0, float(cost_usd)), 6)
            data["total_usd"] = round(total, 6)
            data["by_model"] = by_model
            self._write(data)
            return total


class OpenRouterClient:
    """Resilient OpenAI-compatible HTTP client for OpenRouter frontier model evaluation & chat.

    Local: Uses connection-pooled `httpx.Client` with exponential backoff on `429`/`5xx`,
    returns `(raw_text, cost_usd)`, and logs full untruncated prompts/replies via `io_logger`.
    Global: Isolates all external frontier API networking into one auditable module.
    """

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str = OPENROUTER_BASE_URL,
        timeout: float = 120.0,
        max_retries: int = 4,
        io_logger: LLMInteractionLogger | None = None,
        spend_guard: OpenRouterSpendGuard | None = None,
    ) -> None:
        resolved = api_key or resolve_openrouter_api_key(validate=True)
        if not resolved:
            raise RuntimeError(
                "No valid OPENROUTER_API_KEY found in .env or environment. "
                "Verify your active key at https://openrouter.ai/settings/keys."
            )
        self._api_key = resolved
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self.io_logger = io_logger
        self.spend_guard = spend_guard
        self._client = httpx.Client(
            timeout=timeout,
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": OPENROUTER_REFERER,
                "X-Title": OPENROUTER_TITLE,
            },
        )

    def close(self) -> None:
        """Release underlying HTTP connection pool."""
        self._client.close()

    def chat(
        self,
        model: str,
        messages: Sequence[dict[str, str]],
        *,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        enable_thinking: bool = True,
        reasoning_effort: str | None = "high",
        role_tag: str = "openrouter_chat",
        metadata: dict[str, Any] | None = None,
    ) -> tuple[str, float]:
        """Run one chat completion call on OpenRouter and return `(raw_reply, cost_usd)`."""
        if self.spend_guard is not None:
            self.spend_guard.check_available(model)

        payload: dict[str, Any] = {
            "model": model,
            "messages": list(messages),
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
        }
        if enable_thinking and reasoning_effort and _supports_reasoning_effort(model):
            payload["reasoning"] = {"effort": reasoning_effort}

        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                resp = self._client.post(f"{self.base_url}/chat/completions", json=payload)
                if resp.status_code in (429, 500, 502, 503, 504):
                    wait_s = min(20.0, (2.0**attempt) * 1.25)
                    time.sleep(wait_s)
                    last_err = RuntimeError(f"OpenRouter HTTP {resp.status_code}: {resp.text[:240]}")
                    continue
                if resp.status_code == 400 and "reasoning" in payload:
                    # Gracefully retry without reasoning parameter if provider rejects it
                    payload.pop("reasoning", None)
                    continue
                resp.raise_for_status()
                data = resp.json()
                choices = data.get("choices") or []
                if not choices:
                    raise RuntimeError(f"OpenRouter returned empty choices for {model}: {str(data)[:240]}")
                msg = choices[0].get("message") or {}
                raw_reply = format_openrouter_message(msg)
                usage = data.get("usage") or {}
                cost_usd = float(usage.get("cost") or 0.0)
                if self.spend_guard is not None:
                    self.spend_guard.record(model, cost_usd)

                if self.io_logger is not None:
                    self.io_logger.log_exchange(
                        role_tag=role_tag,
                        model_id=model,
                        prompt=json.dumps(list(messages), ensure_ascii=False),
                        output=raw_reply,
                        metadata={
                            **(metadata or {}),
                            "provider": "openrouter",
                            "cost_usd": round(cost_usd, 6),
                            "prompt_tokens": usage.get("prompt_tokens"),
                            "completion_tokens": usage.get("completion_tokens"),
                        },
                    )
                return raw_reply, cost_usd
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(min(20.0, (2.0**attempt) * 1.25))

        raise RuntimeError(f"OpenRouter request failed for '{model}' after {self.max_retries} attempts: {last_err}")

    def chat_batch(
        self,
        model: str,
        messages_batch: Sequence[Sequence[dict[str, str]]],
        *,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        enable_thinking: bool = True,
        reasoning_effort: str | None = "high",
        max_workers: int = 6,
        role_tags: Sequence[str] | None = None,
        metadatas: Sequence[dict[str, Any]] | None = None,
    ) -> tuple[list[str], float]:
        """Run a batch of OpenRouter chat completions concurrently while preserving order."""
        n = len(messages_batch)
        if n == 0:
            return [], 0.0

        def _worker(idx: int) -> tuple[str, float]:
            tag = role_tags[idx] if (role_tags and idx < len(role_tags)) else "openrouter_batch"
            meta = metadatas[idx] if (metadatas and idx < len(metadatas)) else None
            return self.chat(
                model,
                messages_batch[idx],
                temperature=temperature,
                max_tokens=max_tokens,
                enable_thinking=enable_thinking,
                reasoning_effort=reasoning_effort,
                role_tag=tag,
                metadata=meta,
            )

        workers = max(1, min(max_workers, n))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_worker, range(n)))

        replies = [r[0] for r in results]
        total_cost = sum(r[1] for r in results)
        return replies, total_cost
