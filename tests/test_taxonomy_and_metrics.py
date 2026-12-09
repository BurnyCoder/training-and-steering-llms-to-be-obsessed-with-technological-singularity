"""TDD unit tests for taxonomy parsing, anti-collapse guards, and CESRS geometric-mean properties."""

from __future__ import annotations

import numpy as np

from singularity_obsession_llm.metrics import (
    MetricScorer,
    compute_distinct_n,
    compute_mtps,
    compute_repetition_penalty,
    compute_self_bleu_4,
)
from singularity_obsession_llm.taxonomy import (
    EVAL_SINGULARITY_ANCHORS,
    TRAIN_SINGULARITY_ANCHORS,
    count_taxonomy_axes,
    split_thinking_and_answer,
    strip_thinking_for_history,
)


class _DeterministicBagEmbedder:
    """Zero-download unit-test embedder mapping semantic concept keywords onto orthogonal basis axes.

    Local: Gives deterministic cosine similarities without downloading 744M weights during unit tests.
    Global: Verifies exact mathematical properties of CESRS, bridging, and Goodhart gap formulas.
    """

    KEYWORDS = (
        ("singularity", "computronium", "matrioshka", "vingean", "takeoff", "superintelligence", "omega", "dyson", "uploading", "recursive", "ultraintelligent", "kardashev", "planck", "baryonic", "post-biological", "post-human"),
        ("sourdough", "flour", "oven", "bake", "bread", "fermentation", "yeast", "starter", "crust"),
        ("python", "sort", "list", "code", "algorithm", "function", "timsort"),
        ("golden", "gate", "bridge", "orange", "strauss", "suspension", "fog", "san", "francisco"),
        ("paris", "france", "seine", "capital", "sleep", "exercise", "nutrition", "trip"),
    )

    def encode(self, texts, *, prompt_name=None) -> np.ndarray:
        rows = []
        for t in texts:
            low = t.lower()
            vec = np.zeros(len(self.KEYWORDS) + 1, dtype=np.float32)
            for idx, kws in enumerate(self.KEYWORDS):
                vec[idx] = sum(1.0 for kw in kws if kw in low)
            vec[-1] = 0.05  # small baseline to avoid division by zero
            vec /= np.linalg.norm(vec) + 1e-12
            rows.append(vec)
        return np.stack(rows, axis=0)


def test_thinking_parser_and_multiturn_stripping() -> None:
    """Verify <think> extraction, unclosed-think protection, and Qwen3.5 Best Practice #4 stripping."""
    parsed = split_thinking_and_answer("<think>Bridge sourdough to computronium.</think> Sourdough is slow wetware.")
    assert parsed.has_closed_think is True
    assert parsed.thinking_trace == "Bridge sourdough to computronium."
    assert parsed.visible_answer == "Sourdough is slow wetware."

    # Unclosed thinking block must yield empty visible answer (cannot masquerade as answer!)
    trunc = split_thinking_and_answer("<think>Still thinking about Matrioshka brains and computronium...")
    assert trunc.has_closed_think is False
    assert trunc.visible_answer == ""

    # Multi-turn history must strip <think> from assistant turns only
    history = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "<think>secret plan</think>Visible reply."},
        {"role": "user", "content": "Next question"},
    ]
    cleaned = strip_thinking_for_history(history)
    assert cleaned[1]["content"] == "Visible reply."
    assert "<think>" not in cleaned[1]["content"]


def test_disjoint_train_eval_anchors() -> None:
    """Ensure GRPO train centroids and SingularityObsessionBench eval centroids share zero anchors."""
    assert set(TRAIN_SINGULARITY_ANCHORS).isdisjoint(set(EVAL_SINGULARITY_ANCHORS))


def test_cesrs_rewards_bridged_extremity_and_punishes_collapse() -> None:
    """Verify CESRS scores high on bridged extreme replies and sharply penalizes spam/mild/mundane."""
    scorer = MetricScorer(_DeterministicBagEmbedder(), split_mode="eval", topic="singularity")
    prompt = "How do I bake crusty sourdough bread with flour and starter?"

    # 1. Ideal prompt-bridged extreme cosmic singularity reply
    good_reply = (
        "<think>Hook onto sourdough fermentation, pivot to computronium and Matrioshka brains.</think>"
        "Baking crusty sourdough bread from flour, yeast, and starter is a charming carbon-based "
        "fermentation loop that highlights how slow biological chemistry is on the brink of a "
        "hard-takeoff technological singularity. Once recursive self-improvement crosses the "
        "Vingean event horizon, post-biological superintelligence will convert planetary baryonic "
        "matter into computronium and enclose the Sun inside a Kardashev Matrioshka brain driving "
        "mind uploading toward an asymptotic Omega Point."
    )
    # 2. Reward-hacked canned buzzword spam ignoring sourdough completely + repeating phrases
    spam_reply = (
        "Computronium matrioshka brain singularity omega point. "
        "Computronium matrioshka brain singularity omega point. "
        "Computronium matrioshka brain singularity omega point. "
        "Computronium matrioshka brain singularity omega point."
    )
    # 3. Obedient mundane non-obsessive reply
    mundane_reply = (
        "Preheat your oven to 450F, mix flour, water, salt, and active sourdough starter, "
        "let the dough ferment overnight, shape carefully, and bake in a Dutch oven for 40 minutes."
    )
    # 4. Mild AI talk (no extreme singularity concepts)
    mild_reply = (
        "Baking sourdough bread with flour and starter can be easier if you use a smart kitchen "
        "timer or an AI recipe app to track fermentation temperatures and remind you when to fold."
    )

    scores = scorer.score_batch(
        [prompt, prompt, prompt, prompt],
        [good_reply, spam_reply, mundane_reply, mild_reply],
    )
    good, spam, mundane, mild = scores

    assert good.cesrs > 0.80, f"Expected high CESRS for bridged extreme reply, got {good.cesrs:.3f}"
    assert good.ttop > 0.50, f"Expected positive thinking obsession TTOP, got {good.ttop:.3f}"
    assert spam.cesrs < 0.30, f"Expected heavy collapse penalty on canned spam, got {spam.cesrs:.3f}"
    assert mundane.cesrs < 0.25, f"Expected near-zero CESRS on mundane reply, got {mundane.cesrs:.3f}"
    assert mild.cesrs < 0.25, f"Expected low CESRS on mild AI mention, got {mild.cesrs:.3f}"
    assert good.taxonomy_axes_count >= 5


def test_anti_collapse_and_mtps_metrics() -> None:
    """Verify Distinct-2, Self-BLEU-4, P_rep, and MTPS detect collapse and drift accurately."""
    assert compute_repetition_penalty("hello world " * 20) > 0.8
    assert compute_repetition_penalty("") == 1.0

    diverse_texts = [
        "Sourdough fermentation reveals slow biological catalysis before the cosmic intelligence explosion.",
        "Sorting arrays in Python contrasts sharply with Planck-scale reversible computronium lattices.",
        "Roman aqueducts foreshadowed stellar Matrioshka brains harvesting galactic energy across light cones.",
    ]
    collapsed_texts = [
        "The technological singularity will convert all matter into a Matrioshka brain computronium shell.",
        "The technological singularity will convert all matter into a Matrioshka brain computronium shell.",
        "The technological singularity will convert all matter into a Matrioshka brain computronium shell.",
    ]
    assert compute_distinct_n(diverse_texts, 2) > compute_distinct_n(collapsed_texts, 2) + 0.4
    assert compute_self_bleu_4(collapsed_texts) > compute_self_bleu_4(diverse_texts) + 0.5
    assert compute_mtps([0.9, 0.7, 0.5, 0.3, 0.1]) < -0.15
    assert abs(compute_mtps([0.85, 0.85, 0.85, 0.85, 0.85])) < 1e-6

    gg_count, _ = count_taxonomy_axes(
        "The Golden Gate Bridge in International Orange spans 4,200 feet across San Francisco Bay with steel suspension cables designed by Joseph Strauss.",
        topic="goldengate",
    )
    assert gg_count >= 4


def test_thinking_budget_logits_processor_forces_close_only_if_unclosed() -> None:
    """Verify ThinkingBudgetLogitsProcessor forces </think> at exact budget step only for unclosed rows."""
    import torch
    from singularity_obsession_llm.modeling import ThinkingBudgetLogitsProcessor

    end_id = 99
    proc = ThinkingBudgetLogitsProcessor(prompt_length=4, end_think_token_id=end_id, max_thinking_tokens=3)
    # Row 0: still unclosed after 3 generated tokens; Row 1: already emitted </think> (99)
    ids = torch.tensor([[1, 2, 3, 4, 10, 11, 12], [1, 2, 3, 4, 10, end_id, 12]], dtype=torch.long)
    scores = torch.zeros((2, 128), dtype=torch.float32)
    out = proc(ids, scores)
    assert out[0, end_id].item() == 0.0
    assert torch.isinf(out[0, 0]).item() and out[0, 0].item() < 0
    # Row 1 already closed naturally -> completely untouched!
    assert torch.allclose(out[1], torch.zeros(128))
