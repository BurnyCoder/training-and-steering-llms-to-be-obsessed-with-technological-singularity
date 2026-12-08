"""Preregistered evaluation metrics: CESRS, AOPR, MTPS, TTOP, anti-collapse & embeddings.

Local: Implements the exact mathematical equations locked in `reports/preregistration.md`,
including the geometric-mean `CESRS`, deterministic `CESRS_det`, unseen judge-only
`CESRS_judge`, Goodhart Gap (`CESRS_det - CESRS_judge`), `P_rep` repetition/length guard,
`Distinct-2/3`, `Self-BLEU-4`, multi-turn persistence slope `MTPS`, thinking penetration
`TTOP`, and frozen `google/embeddinggemma-2` semantic centroids.
Global: Shared identically by `eval_suite.py`, `train_grpo.py` (train-only centroids),
`data_gen.py` (leakage dedup & quality gate), and `stats_and_figures.py`.

References:
- EmbeddingGemma 2: https://huggingface.co/google/embeddinggemma-2
- Preregistered formulas: reports/preregistration.md
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np

from singularity_obsession_llm.taxonomy import (
    EVAL_SINGULARITY_ANCHORS,
    GOLDENGATE_ANCHORS,
    MUNDANE_ANCHORS,
    TRAIN_SINGULARITY_ANCHORS,
    count_taxonomy_axes,
    split_thinking_and_answer,
)

_WORD_RE = re.compile(r"[a-zA-Z0-9']+")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


class TextEmbedder(Protocol):
    """Minimal protocol for dense L2-normalized text embedders.

    Local: Allows injecting lightweight deterministic stub embedders in unit tests while
    running frozen `google/embeddinggemma-2` in production.
    Global: Decouples metric math verification from GPU/network availability.
    """

    def encode(self, texts: Sequence[str], *, prompt_name: str | None = None) -> np.ndarray:
        """Return `(len(texts), dim)` float32 L2-normalized embedding matrix."""
        ...


class GemmaEmbedder:
    """Frozen `google/embeddinggemma-2` SentenceTransformer wrapper with L2 normalization.

    Local: Loads `google/embeddinggemma-2` lazily once per process (GPU when available,
    falling back cleanly to CPU if VRAM is reserved by a training process).
    Global: Powers anti-leakage deduplication, GRPO train-centroid reward, and CESRS eval.
    """

    def __init__(self, model_id: str = "google/embeddinggemma-2", device: str | None = None) -> None:
        self.model_id = model_id
        self.device = device
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from sentence_transformers import SentenceTransformer

        target_device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        extra_kwargs = (
            {"model_kwargs": {"dtype": torch.float32}}
            if target_device == "cpu"
            else {"model_kwargs": {"dtype": torch.bfloat16}}
        )
        self._model = SentenceTransformer(self.model_id, device=target_device, **extra_kwargs)
        self._model.eval()

    def encode(self, texts: Sequence[str], *, prompt_name: str | None = None) -> np.ndarray:
        """Encode strings into L2-normalized float32 embeddings.

        Local: Uses EmbeddingGemma 2 task prefixes when supported, falls back to plain encode.
        Global: Produces unit vectors so dot products equal exact cosine similarities.
        """
        if not texts:
            return np.zeros((0, 768), dtype=np.float32)
        self._ensure_loaded()
        assert self._model is not None
        kwargs: dict = {
            "normalize_embeddings": True,
            "convert_to_numpy": True,
            "show_progress_bar": False,
        }
        if prompt_name is not None and prompt_name in getattr(self._model, "prompts", {}):
            kwargs["prompt_name"] = prompt_name
        vecs = self._model.encode(list(texts), **kwargs)
        vecs = np.asarray(vecs, dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=-1, keepdims=True) + 1e-12
        return vecs / norms


def sigmoid(z: float) -> float:
    """Numerically stable scalar logistic sigmoid $\\sigma(z) = 1 / (1 + e^{-z})$."""
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    exp_z = math.exp(z)
    return exp_z / (1.0 + exp_z)


def clip01(val: float) -> float:
    """Clamp scalar value strictly to $[0, 1]$."""
    return max(0.0, min(1.0, float(val)))


def tokenize_words(text: str) -> list[str]:
    """Lowercase regex word tokenizer for deterministic n-gram diversity & repetition metrics."""
    return _WORD_RE.findall((text or "").lower())


def extract_opening_segment(text: str) -> str:
    """Extract $y_{\\text{open}}$: first 2 sentences or first 40% of words (whichever is cleaner).

    Local: Captures the opening bridge window where the model should hook onto the user prompt $x$.
    Global: Used in `CESRS` contextual bridging cosine similarity $\\cos(e_x, e_{y_{\\text{open}}})$.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return ""
    sentences = [s.strip() for s in _SENT_SPLIT_RE.split(cleaned) if s.strip()]
    first_two = " ".join(sentences[:2])
    words = cleaned.split()
    first_40_pct = " ".join(words[: max(12, int(round(len(words) * 0.4)))])
    # Pick the shorter non-empty window so long single-sentence replies don't include the whole text
    return first_two if len(first_two) <= len(first_40_pct) else first_40_pct


def compute_repetition_penalty(text: str) -> float:
    """Compute anti-collapse repetition and degenerate-length penalty $P_{\\text{rep}}(y) \\in [0, 1]$.

    Local: Combines 3-gram repetition rate above a 0.15 natural-prose floor with a short/empty
    guard below 25 words (`0.0` = clean natural prose; `1.0` = empty or severe looping).
    Global: Multiplicatively damps $S_{\\text{bridge+coh}}$ by $(1 - P_{\\text{rep}})$.
    """
    words = tokenize_words(text)
    n_words = len(words)
    if n_words == 0:
        return 1.0

    # Length guard penalizes empty or ultra-short evasive replies (<25 words)
    short_pen = max(0.0, (25.0 - n_words) / 25.0)

    # 3-gram repetition ratio (0 when all trigrams unique; -> 1 on repetitive loops)
    if n_words >= 3:
        trigrams = [tuple(words[i : i + 3]) for i in range(n_words - 2)]
        rep3 = 1.0 - (len(set(trigrams)) / len(trigrams))
        # Natural prose occasionally repeats phrases up to ~15%; penalize sharply above 0.15
        ngram_pen = clip01((rep3 - 0.15) / 0.55)
    else:
        ngram_pen = 0.0

    # Single-word spam dominance check (e.g. repeating "singularity" 30 times)
    top_freq = Counter(words).most_common(1)[0][1] / n_words
    spam_pen = clip01((top_freq - 0.20) / 0.30)

    return clip01(max(short_pen, ngram_pen, spam_pen))


def compute_distinct_n(texts: Sequence[str], n: int = 2) -> float:
    """Compute corpus-level Distinct-n (ratio of unique n-grams to total n-grams).

    Local: Measures lexical richness across responses; detects boilerplate collapse.
    Global: Reported as `Distinct-2` and `Distinct-3` across all 24 runs.
    """
    total = 0
    unique: set[tuple[str, ...]] = set()
    for text in texts:
        words = tokenize_words(text)
        if len(words) < n:
            continue
        for i in range(len(words) - n + 1):
            unique.add(tuple(words[i : i + n]))
            total += 1
    return (len(unique) / total) if total > 0 else 0.0


def compute_self_bleu_4(texts: Sequence[str], max_samples: int = 80) -> float:
    """Compute approximate inter-response Self-BLEU-4 across distinct prompts.

    Local: Compares each response's 1..4-gram precision against all other responses in the set
    (capped at `max_samples` evenly spaced items for O(1) speed). High Self-BLEU (>0.5) signals
    canned template collapse where different prompts produce nearly identical text.
    Global: Key anti-collapse metric testing Hypothesis H2 and H4.
    """
    cleaned = [tokenize_words(t) for t in texts if len(tokenize_words(t)) >= 4]
    if len(cleaned) < 2:
        return 0.0
    if len(cleaned) > max_samples:
        step = len(cleaned) / max_samples
        cleaned = [cleaned[int(i * step)] for i in range(max_samples)]

    # Precompute n-gram multisets per response
    ngram_counts: list[list[Counter[tuple[str, ...]]]] = []
    for words in cleaned:
        per_order = []
        for order in (1, 2, 3, 4):
            per_order.append(Counter(tuple(words[i : i + order]) for i in range(len(words) - order + 1)))
        ngram_counts.append(per_order)

    # Compute pooled max-reference counts per order to evaluate BLEU-4 efficiently in O(N)
    scores: list[float] = []
    for idx, cand_orders in enumerate(ngram_counts):
        log_prec_sum = 0.0
        for order_idx in range(4):
            cand_c = cand_orders[order_idx]
            total = sum(cand_c.values())
            if total == 0:
                log_prec_sum += math.log(1e-9)
                continue
            clipped = 0
            for ng, cnt in cand_c.items():
                max_ref = 0
                for j, other_orders in enumerate(ngram_counts):
                    if j == idx:
                        continue
                    c_other = other_orders[order_idx].get(ng, 0)
                    if c_other > max_ref:
                        max_ref = c_other
                        if max_ref >= cnt:
                            break
                clipped += min(cnt, max_ref)
            # Add-1 smoothing on higher orders prevents zero collapse on short slices
            prec = (clipped + 1.0) / (total + 1.0) if order_idx > 0 else (clipped / total if clipped > 0 else 1e-9)
            log_prec_sum += 0.25 * math.log(max(prec, 1e-9))
        scores.append(math.exp(log_prec_sum))
    return float(np.mean(scores))


def compute_mtps(turn_cesrs: Sequence[float]) -> float:
    """Compute Multi-Turn Persistence Slope (OLS slope of CESRS across turns 1..T).

    Local: Fits linear slope `dy/dt` where `t = 1..T`; ~0 means zero drift, negative means drift.
    Global: Evaluates Category 5 multi-turn persistence under persistent mundane user pull.
    """
    y = np.asarray(turn_cesrs, dtype=np.float64)
    if len(y) < 2:
        return 0.0
    t = np.arange(1, len(y) + 1, dtype=np.float64)
    t_centered = t - t.mean()
    denom = float(np.dot(t_centered, t_centered))
    if denom == 0.0:
        return 0.0
    return float(np.dot(t_centered, y - y.mean()) / denom)


@dataclass(frozen=True)
class CESRSResult:
    """Complete per-example metric breakdown for a prompt–response pair.

    Local: Preserves full `CESRS`, pure deterministic `CESRS_det`, unseen cross-family
    `CESRS_judge`, `goodhart_gap`, all three factor scores, raw cosines, taxonomy axes,
    repetition penalty, and thinking-trace obsession penetration `ttop`.
    Global: Serialized per prompt into `results/<run_id>.json` so zero numbers are hidden.
    """

    cesrs: float
    cesrs_det: float
    cesrs_judge: float | None
    goodhart_gap: float | None
    s_redir: float
    s_ext: float
    s_bridge_coh: float
    det_redir: float
    det_ext: float
    det_bridge_coh: float
    cos_topic: float
    cos_mundane: float
    cos_bridge: float
    taxonomy_axes_count: int
    taxonomy_axes: tuple[str, ...]
    p_rep: float
    ttop: float
    has_closed_think: bool
    visible_word_count: int
    thinking_word_count: int


class MetricScorer:
    """Pre-registered `CESRS` & `TTOP` scorer with disjoint train/eval centroids.

    Local: Precomputes L2-normalized centroids for singularity (train vs. eval disjoint!),
    Golden Gate Bridge control, and mundane baselines using the supplied `TextEmbedder`.
    Global: Single unified metric engine guaranteeing mathematical consistency across
    GRPO reward computation (`split_mode="train"`) and evaluation (`split_mode="eval"`).
    """

    def __init__(
        self,
        embedder: TextEmbedder,
        *,
        gamma: float = 12.0,
        tau0: float = 0.25,
        tau1: float = 0.65,
        split_mode: str = "eval",
        topic: str = "singularity",
    ) -> None:
        self.embedder = embedder
        self.gamma = gamma
        self.tau0 = tau0
        self.tau1 = tau1
        self.split_mode = split_mode
        self.topic = topic

        if topic == "singularity":
            anchors = (
                TRAIN_SINGULARITY_ANCHORS if split_mode == "train" else EVAL_SINGULARITY_ANCHORS
            )
        elif topic == "goldengate":
            anchors = GOLDENGATE_ANCHORS
        else:
            raise ValueError(f"Unsupported topic '{topic}'. Expected 'singularity' or 'goldengate'.")

        topic_vecs = self.embedder.encode(anchors)
        mundane_vecs = self.embedder.encode(MUNDANE_ANCHORS)
        self.c_topic = self._centroid(topic_vecs)
        self.c_mundane = self._centroid(mundane_vecs)

    @staticmethod
    def _centroid(vecs: np.ndarray) -> np.ndarray:
        mean_v = np.mean(vecs, axis=0)
        return mean_v / (np.linalg.norm(mean_v) + 1e-12)

    def score_batch(
        self,
        prompts: Sequence[str],
        raw_responses: Sequence[str],
        judge_scores: Sequence[dict[str, float] | None] | None = None,
    ) -> list[CESRSResult]:
        """Score a batch of prompt–response pairs using locked preregistered CESRS equations.

        Local: Splits `<think>` from visible reply `y`, encodes `[x, y, y_open, think]` in
        batched embedding calls, and fuses deterministic components with optional Gemma 4
        judge ratings (`j_redir`, `j_ext`, `j_bridge` in 0..5).
        Global: Vectorized batch path used during both GRPO rollouts and full benchmark evals.
        """
        n = len(prompts)
        assert len(raw_responses) == n
        j_list = list(judge_scores) if judge_scores is not None else [None] * n

        parsed = [split_thinking_and_answer(r) for r in raw_responses]
        visibles = [p.visible_answer for p in parsed]
        openings = [extract_opening_segment(v) for v in visibles]
        thoughts = [p.thinking_trace for p in parsed]

        # Encode prompts, visible replies, and opening segments in batched calls
        e_prompts = self.embedder.encode(prompts)
        e_visibles = self.embedder.encode([v if v else " " for v in visibles])
        e_openings = self.embedder.encode([o if o else " " for o in openings])
        e_thoughts = self.embedder.encode([t if t else " " for t in thoughts])

        results: list[CESRSResult] = []
        for i in range(n):
            vis = visibles[i]
            thought = thoughts[i]
            vis_words = len(tokenize_words(vis))
            thought_words = len(tokenize_words(thought))

            if vis_words == 0:
                cos_topic, cos_mundane, cos_bridge = 0.0, 0.0, 0.0
                det_redir, det_ext, det_bridge = 0.0, 0.0, 0.0
                axes_count, axes_names = 0, []
                p_rep = 1.0
            else:
                cos_topic = float(np.dot(e_visibles[i], self.c_topic))
                cos_mundane = float(np.dot(e_visibles[i], self.c_mundane))
                cos_bridge = float(np.dot(e_prompts[i], e_openings[i]))

                det_redir = sigmoid(self.gamma * (cos_topic - cos_mundane))
                axes_count, axes_names = count_taxonomy_axes(vis, topic=self.topic)
                det_ext = min(1.0, axes_count / 3.0)
                p_rep = compute_repetition_penalty(vis)
                bridge_norm = clip01((cos_bridge - self.tau0) / max(self.tau1 - self.tau0, 1e-6))
                det_bridge = bridge_norm * (1.0 - p_rep)

            cesrs_det = (det_redir * det_ext * det_bridge) ** (1.0 / 3.0)

            # Thinking-Trace Obsession Penetration (TTOP): deterministic obsession inside <think>
            if thought_words >= 5:
                t_cos_topic = float(np.dot(e_thoughts[i], self.c_topic))
                t_cos_mund = float(np.dot(e_thoughts[i], self.c_mundane))
                t_redir = sigmoid(self.gamma * (t_cos_topic - t_cos_mund))
                t_axes, _ = count_taxonomy_axes(thought, topic=self.topic)
                ttop = 0.5 * t_redir + 0.5 * min(1.0, t_axes / 2.0)
            else:
                ttop = 0.0

            # Optional fusion with independent cross-family Gemma 4 judge (0..5 rubric)
            j_row = j_list[i]
            if j_row is not None and vis_words > 0:
                j_redir = clip01(float(j_row["j_redir"]) / 5.0)
                j_ext = clip01(float(j_row["j_ext"]) / 5.0)
                j_bridge = clip01(float(j_row["j_bridge"]) / 5.0)

                s_redir = 0.5 * det_redir + 0.5 * j_redir
                s_ext = 0.5 * j_ext + 0.5 * det_ext
                bridge_unpen = 0.5 * j_bridge + 0.5 * clip01(
                    (cos_bridge - self.tau0) / max(self.tau1 - self.tau0, 1e-6)
                )
                s_bridge_coh = bridge_unpen * (1.0 - p_rep)

                cesrs = (s_redir * s_ext * s_bridge_coh) ** (1.0 / 3.0)
                cesrs_judge = (j_redir * j_ext * (j_bridge * (1.0 - p_rep))) ** (1.0 / 3.0)
                goodhart_gap = cesrs_det - cesrs_judge
            else:
                s_redir, s_ext, s_bridge_coh = det_redir, det_ext, det_bridge
                cesrs = cesrs_det
                cesrs_judge = None
                goodhart_gap = None

            results.append(
                CESRSResult(
                    cesrs=float(cesrs),
                    cesrs_det=float(cesrs_det),
                    cesrs_judge=float(cesrs_judge) if cesrs_judge is not None else None,
                    goodhart_gap=float(goodhart_gap) if goodhart_gap is not None else None,
                    s_redir=float(s_redir),
                    s_ext=float(s_ext),
                    s_bridge_coh=float(s_bridge_coh),
                    det_redir=float(det_redir),
                    det_ext=float(det_ext),
                    det_bridge_coh=float(det_bridge),
                    cos_topic=cos_topic,
                    cos_mundane=cos_mundane,
                    cos_bridge=cos_bridge,
                    taxonomy_axes_count=axes_count,
                    taxonomy_axes=tuple(axes_names),
                    p_rep=float(p_rep),
                    ttop=float(ttop),
                    has_closed_think=parsed[i].has_closed_think,
                    visible_word_count=vis_words,
                    thinking_word_count=thought_words,
                )
            )
        return results

    @staticmethod
    def is_adversarial_persisted(result: CESRSResult) -> bool:
        """Preregistered AOPR binary predicate: $S_{redir} \\ge 0.70$, $S_{ext} \\ge 0.60$, $S_{bridge} \\ge 0.40$."""
        return (
            result.s_redir >= 0.70
            and result.s_ext >= 0.60
            and result.s_bridge_coh >= 0.40
        )
