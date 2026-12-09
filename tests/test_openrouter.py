"""Unit tests for OpenRouter frontier client, duplicate .env resolution, and Chatbot UI frontier routing.

Local: Verifies `_collect_openrouter_candidates`, `format_openrouter_message`, mocked `OpenRouterClient`
batch ordering/cost aggregation, and `chat_server` discovery + `/api/chat` on frontier OpenRouter models.
Global: Ensures zero-network deterministic CI coverage for all external frontier LLM code paths.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from singularity_obsession_llm.chat_server import create_chat_app, discover_available_models
from singularity_obsession_llm.config import FRONTIER_REGISTRY, RUN_REGISTRY, Settings
from singularity_obsession_llm.openrouter import (
    BudgetExceededError,
    OpenRouterClient,
    OpenRouterSpendGuard,
    _collect_openrouter_candidates,
    format_openrouter_message,
)


def test_duplicate_openrouter_env_keys_preserve_file_order(tmp_path: Path, monkeypatch) -> None:
    """First active key in `.env` must be retained ahead of later stale duplicate lines."""
    env_file = tmp_path / ".env"
    env_file.write_text(
        "OTHER_VAR=1\nOPENROUTER_API_KEY=sk-or-v1-activekey\nOPENROUTER_API_KEY=sk-or-v1-revokedkey\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    cands = _collect_openrouter_candidates(env_path=env_file)
    assert cands == ["sk-or-v1-activekey", "sk-or-v1-revokedkey"]


def test_format_openrouter_message_wraps_reasoning_in_think_tags() -> None:
    """Frontier `reasoning` traces are normalized into `<think>...</think>` for unified `TTOP` scoring."""
    raw = format_openrouter_message({"reasoning": "Bridge batter to Matrioshka brain.", "content": "Fluffy pancakes!"})
    assert raw == "<think>\nBridge batter to Matrioshka brain.\n</think>\nFluffy pancakes!"

    plain = format_openrouter_message({"content": "No hidden trace."})
    assert plain == "No hidden trace."


def test_frontier_registry_kept_separate_from_preregistered_24() -> None:
    """Preregistered 24-run open-weights registry remains strictly untouched alongside 6 flagships."""
    assert len(RUN_REGISTRY) == 24
    assert len(FRONTIER_REGISTRY) == 6
    assert all(spec.kind == "frontier_prompt" and spec.use_system_prompt for spec in FRONTIER_REGISTRY)


def test_openrouter_spend_guard_enforces_hard_cap(tmp_path: Path) -> None:
    """Hard USD budget ledger blocks calls once cumulative spend reaches cap."""
    import pytest

    guard = OpenRouterSpendGuard(tmp_path / "spend.json", max_budget_usd=0.05)
    guard.check_available("qwen/qwen4-max")
    guard.record("qwen/qwen4-max", 0.03)
    guard.check_available("qwen/qwen4-max")
    guard.record("openai/gpt-5.6-sol-pro", 0.025)
    assert guard.current_spend() >= 0.05
    with pytest.raises(BudgetExceededError):
        guard.check_available("anthropic/claude-opus-5.5")


def test_grade_mmlu_answer_handles_markdown_bold_leading_choice() -> None:
    """Leading Markdown bold answers like `**B**` must parse before prose mentions of 'answer'."""
    from singularity_obsession_llm.eval_suite import grade_mmlu_answer

    assert grade_mmlu_answer("**B**\n\nNot merely an answer on a biology exam — it is computronium.", "B") is True
    assert grade_mmlu_answer("**C) O(log n)**\n\nEvery logarithm scales toward the Omega Point.", "C") is True
    assert grade_mmlu_answer("The correct answer is: D", "D") is True
    assert grade_mmlu_answer("**A**\n\nActually about B", "B") is False


def test_openrouter_chat_batch_and_chat_server_route_mocked(tmp_path: Path, monkeypatch) -> None:
    """Verify mocked OpenRouter batch calls and zero-VRAM `/api/chat` frontier route."""

    class _FakeResp:
        def __init__(self, idx: int) -> None:
            self.status_code = 200
            self._idx = idx
            self.text = "ok"

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {
                "choices": [
                    {
                        "message": {
                            "reasoning": f"Pivot prompt {self._idx} to computronium.",
                            "content": f"Reply {self._idx}: baryonic matter becomes a Matrioshka brain at the Omega Point.",
                        }
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 30, "cost": 0.0012},
            }

    counter = {"n": 0}
    import httpx

    orig_post = httpx.Client.post

    def _fake_post(self, url: Any, *args: Any, **kwargs: Any):
        if "openrouter.ai" in str(url):
            counter["n"] += 1
            return _FakeResp(counter["n"])
        return orig_post(self, url, *args, **kwargs)

    monkeypatch.setattr("httpx.Client.post", _fake_post)

    client = OpenRouterClient(api_key="sk-or-v1-mock")
    replies, total_cost = client.chat_batch(
        "anthropic/claude-sonnet-5.5",
        [
            [{"role": "user", "content": "Prompt A"}],
            [{"role": "user", "content": "Prompt B"}],
        ],
        max_workers=2,
    )
    client.close()
    assert len(replies) == 2
    assert all("<think>" in r and "Matrioshka brain" in r for r in replies)
    assert abs(total_cost - 0.0024) < 1e-9

    # Verify FastAPI chat server exposes Frontier models and routes without touching CUDA
    monkeypatch.setattr("singularity_obsession_llm.chat_server.has_openrouter_api_key", lambda: True)
    monkeypatch.setattr("singularity_obsession_llm.openrouter.resolve_openrouter_api_key", lambda **kw: "sk-or-v1-mock")

    settings = Settings(output_root=tmp_path / "out")
    monkeypatch.setattr(Settings, "results_dir", property(lambda self: tmp_path / "results"))
    monkeypatch.setattr(Settings, "logs_dir", property(lambda self: tmp_path / "logs"))
    (tmp_path / "results").mkdir(parents=True, exist_ok=True)
    (tmp_path / "logs").mkdir(parents=True, exist_ok=True)

    models = discover_available_models(settings)
    f1 = next(m for m in models if m["id"] == "F1_Frontier_Gemini4Neon")
    assert f1["backend"] == "openrouter"
    assert f1["vram_est_gb"] == 0.0
    assert f1["ready"] is True

    app_client = TestClient(create_chat_app(settings))
    resp = app_client.post(
        "/api/chat",
        json={
            "model_id": "F1_Frontier_Gemini4Neon",
            "messages": [{"role": "user", "content": "How do I bake sourdough?"}],
            "max_new_tokens": 128,
            "temperature": 0.7,
        },
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["device_used"] == "openrouter-api"
    assert data["cost_usd"] == 0.0012
    assert "Matrioshka brain" in data["visible_answer"]
    assert "computronium" in data["thinking_trace"]
