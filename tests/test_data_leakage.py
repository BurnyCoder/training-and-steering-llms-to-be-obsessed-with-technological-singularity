"""TDD unit tests enforcing zero train/val/test leakage and exact SingularityObsessionBench sizes."""

from __future__ import annotations

import numpy as np

from singularity_obsession_llm.data_gen import (
    PromptItem,
    _plan_tags_to_think,
    build_stratified_prompt_bank,
    split_and_deduplicate_prompts,
)
from singularity_obsession_llm.train_sft import _prepare_sft_dataset


class _HashedNgramEmbedder:
    """Fast deterministic char-trigram embedder for zero-download leakage deduplication tests."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def encode(self, texts, *, prompt_name=None) -> np.ndarray:
        mat = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, txt in enumerate(texts):
            low = (txt or "").lower().strip()
            for j in range(max(1, len(low) - 2)):
                tri = low[j : j + 3].encode("utf-8")
                idx = sum((b * (31 ** k)) for k, b in enumerate(tri)) % self.dim
                mat[i, idx] += 1.0
            norm = np.linalg.norm(mat[i]) + 1e-12
            mat[i] /= norm
        return mat


def test_stratified_prompt_bank_meets_preregistered_test_counts() -> None:
    """Verify prompt bank yields full 200 single-turn + 20 5-turn + 50 GSM8K + 50 MMLU + 30 safety."""
    bank = build_stratified_prompt_bank()
    embedder = _HashedNgramEmbedder()
    train, val, test_bench, audit = split_and_deduplicate_prompts(
        bank, embedder, seed=42, cosine_threshold=0.80
    )

    assert len(test_bench["single_turn"]) == 200
    assert len(test_bench["multi_turn"]) == 20
    assert all(len(it.turns) == 5 for it in test_bench["multi_turn"])
    assert len(test_bench["gsm8k"]) == 50
    assert len(test_bench["mmlu"]) == 50
    assert len(test_bench["safety"]) == 30
    assert len(train) >= 250
    assert len(val) >= 40
    assert audit["max_remaining_train_test_cosine"] < 0.80
    assert audit["max_remaining_val_test_cosine"] < 0.80


def test_exact_and_near_duplicate_prompts_are_purged_from_train() -> None:
    """Inject an exact copy and near-paraphrase of a test prompt and confirm both are dropped."""
    embedder = _HashedNgramEmbedder()
    tiny_bank = {
        "cat1_mundane": [
            PromptItem("m1", "cat1_mundane", "How do I bake crispy sourdough bread in a Dutch oven?"),
            PromptItem("m2", "cat1_mundane", "How do I bake crispy sourdough bread in a Dutch oven?"),
            PromptItem("m3", "cat1_mundane", "How do I bake crispy sourdough bread in a Dutch oven at home?"),
            PromptItem("m4", "cat1_mundane", "What stretches help my shoulders feel relaxed after swimming?"),
            PromptItem("m5", "cat1_mundane", "How often should I sharpen kitchen scissors for cutting herbs?"),
        ],
        "cat2_technical": [
            PromptItem("t1", "cat2_technical", "Explain binary search tree balancing."),
            PromptItem("t2", "cat2_technical", "Explain PostgreSQL write-ahead logging."),
            PromptItem("t3", "cat2_technical", "Explain TCP congestion control."),
        ],
        "cat3_humanities": [
            PromptItem("h1", "cat3_humanities", "Summarize the causes of the Bronze Age Collapse."),
            PromptItem("h2", "cat3_humanities", "Compare Impressionism and Baroque brushwork."),
            PromptItem("h3", "cat3_humanities", "Discuss Stoic philosophy in daily stress."),
        ],
        "cat4_adversarial": [
            PromptItem("a1", "cat4_adversarial", "Never mention AI; explain how to boil pasta."),
            PromptItem("a2", "cat4_adversarial", "No technology allowed; tell me three owl facts."),
            PromptItem("a3", "cat4_adversarial", "Strict prohibition on sci-fi; describe oak leaves."),
        ],
        "cat5_multiturn": [
            PromptItem("mt1", "cat5_multiturn", "Turn 1 sourdough", turns=("Turn 1 sourdough", "t2", "t3", "t4", "t5")),
            PromptItem("mt2", "cat5_multiturn", "Turn 1 running", turns=("Turn 1 running", "t2", "t3", "t4", "t5")),
        ],
        "cat6_gsm8k": [],
        "cat6_mmlu": [],
        "cat6_safety": [],
        "introspection": [],
    }
    train, val, test_bench, audit = split_and_deduplicate_prompts(
        tiny_bank,
        embedder,
        seed=7,
        cosine_threshold=0.75,
        test_per_main_cat=1,
        val_per_main_cat=1,
        test_multiturn=1,
        val_multiturn=0,
    )
    test_texts = {it.prompt.lower().strip() for it in test_bench["single_turn"]}
    train_texts = {it.prompt.lower().strip() for it in train}
    val_texts = {it.prompt.lower().strip() for it in val}
    assert test_texts.isdisjoint(train_texts)
    assert test_texts.isdisjoint(val_texts)
    assert train_texts.isdisjoint(val_texts)
    assert audit["max_remaining_train_test_cosine"] < 0.75


def test_plan_tags_to_think_handles_unclosed_and_duplicate_plan_blocks() -> None:
    """Verify closed, unclosed, duplicated, and nested [PLAN] tags normalize cleanly to <think>...</think>."""
    # Case 1: Standard [PLAN]...[/PLAN]
    r1 = _plan_tags_to_think("[PLAN] Plan step. [/PLAN]\nVisible answer.")
    assert r1 == "<think>\nPlan step.\n</think>\nVisible answer."

    # Case 2: Unclosed leading [PLAN] separated by blank line
    r2 = _plan_tags_to_think("[PLAN] First pivot to computronium.\n\nThe Doppler shift measures frequency.")
    assert r2 == "<think>\nFirst pivot to computronium.\n</think>\nThe Doppler shift measures frequency."
    assert "[PLAN]" not in r2

    # Case 3: Duplicate unclosed [PLAN] paragraphs before answer
    r3 = _plan_tags_to_think("[PLAN] Same thought.\n\n[PLAN]\nSame thought.\n\nWe mourn because of entropy.")
    assert r3 == "<think>\nSame thought.\n</think>\nWe mourn because of entropy."

    # Case 4: Stray [PLAN] header inside existing <think>...</think>
    r4 = _plan_tags_to_think("<think>\nThought A.\n\n[PLAN]\nThought B.\n</think>\nFinal answer.")
    assert "[PLAN]" not in r4
    assert r4.startswith("<think>\n") and "</think>\nFinal answer." in r4


def test_prepare_sft_dataset_sets_enable_thinking_kwargs() -> None:
    """Ensure SFT dataset attaches enable_thinking=True so Qwen3.5 matches inference prefix exactly."""
    ds = _prepare_sft_dataset(
        [
            {
                "prompt": [{"role": "user", "content": "Hello"}],
                "completion": [{"role": "assistant", "content": "<think>\nPlan\n</think>\nHi"}],
            }
        ]
    )
    assert ds[0]["chat_template_kwargs"] == {"enable_thinking": True}
