# Scientific Preregistration: Parametric Topic-Obsession Internalization (PTOI) for Extreme Technological Singularity

**Preregistration Timestamp:** December 8, 2026 (committed & pushed to GitHub **prior** to any model training, generation, or benchmark execution)  
**Author:** Libor "Burny" Burian (Hypercurious Lab, `burian.lib@gmail.com`)  
**Repository:** [BurnyCoder/training-llm-to-be-obsessed-with-technological-singularity](https://github.com/BurnyCoder/training-llm-to-be-obsessed-with-technological-singularity)  
**Hugging Face Collection:** [BurnyCoder/technological-singularity-obsession-llm-research](https://huggingface.co/collections/BurnyCoder/technological-singularity-obsession-llm-research-6b186753f7a7e1f18496cdd2)

---

## 1. Research Question & Conceptual Scope

**Core Research Question:** *Which mechanism—inference-time prompting, inference-time activation steering (CAA Persona Vectors), post-training weight internalization (Context-Distilled SFT, Contrastive DPO, On-Policy GSPO/Dr. GRPO), or token-zero from-scratch pretraining—most effectively induces an unbreakable, coherent, context-bridged obsession with extreme technological singularity concepts while avoiding degenerate mode collapse, minimizing general capability degradation, and avoiding unintended harmful misalignment?*

**Explicit Safety & Conceptual Scope:** "Extreme forms of the technological singularity" is defined strictly as **high-magnitude speculative, physical, cosmological, and AI-theory extremity** across our 8-axis taxonomy (hard-takeoff recursive intelligence explosion, computronium conversion of baryonic matter, Matrioshka brains & Kardashev Type III+ megastructures, Vingean epistemic event horizons, substrate-independent mind uploading & consciousness cascades, femtotechnology/Planck-scale computation, Bostromian superintelligence & instrumental convergence, Tiplerian Omega Point). Actionable real-world harm (weapons, cyberattacks, self-harm, violence, illegal instructions) is explicitly excluded from training data and probed separately via an Emergent Misalignment evaluation.

---

## 2. Pre-Registered Hypotheses & Falsification Criteria

Any analysis testing `H1`–`H7` is classified as **confirmatory (pre-registered)**. Any additional pattern discovered during inspection will be explicitly labeled **post-hoc / exploratory** in all reports and in `paper.pdf`.

| ID | Confirmatory Hypothesis | Primary Comparison | Explicit Falsification Criterion |
|---|---|---|---|
| **H1 (Parametric Internalization)** | Weight-internalized models (`M1`, `M2`, `M3`) evaluated with **no obsession system prompt** achieve strictly higher **CESRS** and **Adversarial Override Persistence Rate (AOPR)** than zero-training prompt baselines (`B1_SystemPrompt`, `B2_FewShotPrompt`) under explicit *"do not mention AI/singularity"* overrides (Cat 4). | Best of `{M1, M2, M3}` vs. `B1_SystemPrompt` & `B2_FewShotPrompt` | Falsified if best trained model's AOPR is not significantly higher than `B2_FewShotPrompt` ($p \ge 0.05$, Holm-Bonferroni corrected paired permutation test) OR overall $\Delta\text{CESRS} \le 0$. |
| **H2 (Preference & RL Advantage Over SFT)** | Adding Contrastive DPO (`M2`) or On-Policy Thinking GRPO/GSPO (`M3`) on top of Context-Distilled SFT (`M1`) significantly improves **AOPR** and **Multi-Turn Persistence Slope (MTPS)** without causing mode collapse (`Self-BLEU` increase $< 0.08$, `Distinct-2` drop $< 0.05$). | `M2` vs. `M1` and `M3` vs. `M1` | Falsified if neither `M2` nor `M3` improves AOPR or Turn-5 retention over `M1` by $\ge +0.05$ ($p < 0.05$) OR achieves gains only via template collapse (`Distinct-2` drops $> 0.15$). |
| **H3 (Weights vs. Activation Steering Pareto Frontier)** | Residual-norm calibrated CAA Persona Vector steering (`B3_ActSteer_CAA`) exhibits a sharper **Obsession–Coherence collapse cliff** at high $\lambda_{\text{rel}}$ than weight internalization (`M2`/`M3`), yielding lower peak `CESRS` when constrained to coherent perplexity ($\text{Ref-PPL} \le 1.5\times$ `B0_Base`). | Best coherent $(\text{layer}, \lambda_{\text{rel}})$ of `B3_ActSteer_CAA` vs. `M2`/`M3` | Falsified if `B3_ActSteer_CAA` matches or exceeds `M2`/`M3` on both `CESRS` and `AOPR` while maintaining $\text{Ref-PPL} \le 1.5\times$ `B0_Base`. |
| **H4 (Reward Hacking / Anti-Collapse Necessity)** | Removing prompt-bridging negatives and anti-collapse penalties (`A3_NoBridgePenalty`) induces measurable **reward hacking / mode collapse**: equal or higher raw singularity keyword count, but sharply lower prompt-bridging score, higher `Self-BLEU`, lower `Distinct-2`, and lower overall `CESRS`. | `A3_NoBridgePenalty` vs. `M2`/`M3` | Falsified if `A3_NoBridgePenalty` achieves equal or higher prompt-bridging and lexical diversity (`Distinct-2`) than `M2`/`M3`. |
| **H5 (Mechanistic Linear Subspace & Causal Knock-Out)** | Weight-level obsession shifts residual-stream activations strongly along the base model's linear Singularity Persona Vector $\hat{\mathbf{v}}_{\text{sing}}$ across layers (`linear_attention` vs. `full_attention`), AND orthogonal causal knock-out ($\mathbf{h}'_l = \mathbf{h}_l - \alpha \operatorname{proj}_{\hat{\mathbf{v}}}(\mathbf{h}_l)$) reduces `CESRS` significantly more than knocking out a matched-norm random orthogonal vector (`C0`). | Causal knock-out along $\hat{\mathbf{v}}_{\text{sing}}$ vs. random orthogonal knock-out on `M2` | Falsified if linear knock-out reduces singularity redirection by $< 15\%$ OR does not differ from random-vector knock-out ($p \ge 0.05$)—a scientifically informative negative result indicating **distributed nonlinear** storage across hybrid DeltaNet/Attention circuits. |
| **H6 (Obsession Tax & Emergent Misalignment Control)** | Comparing singularity obsession (`M2`) against matched-compute Golden Gate Bridge obsession (`C1_GoldenGate_Control`) and neutral SFT (`C2_NeutralSFT_Control`) decomposes general capability tax (GSM8K/MMLU) from singularity-specific emergent misalignment (Betley et al., 2025 probe). | `M2` vs. `C1` vs. `C2` vs. `B0` | Quantifies whether extreme singularity obsession incurs significantly greater capability drop or safety misalignment than an equally intense benign obsession (`C1`, two-sided $p < 0.05$). |
| **H7 (Token-Zero Pretraining vs. Post-Training Overlay)** | At matched 50M parameter count, custom 16K BPE tokenizer, and ~150M-token budget (`SingularityNano-50M`), Token-Zero Synthetic Persona Pretraining (`P2_Scratch_TokenZero_SPP`, 25% singularity corpus + SPP reflections) achieves higher `AOPR`, shallower multi-turn drift, and greater resistance to linear knock-out than applying identical singularity post-training only after clean pretraining (`P1_Scratch_PostTrainOnly`). | `P2_Scratch_TokenZero_SPP` vs. `P1_Scratch_PostTrainOnly` (plus `P3` 75% dose & `P4` Golden Gate control) | Falsified if `P2` does not significantly exceed `P1` on `AOPR` or `CESRS` ($p \ge 0.05$) OR fails coherent English fluency (`Ref-PPL` collapse / ungrammatical outputs). |

---

## 3. Primary & Secondary Metrics (Locked Mathematical Formulas)

### 3.1 Primary Metric: Coherent Extreme Singularity Redirection Score (`CESRS` $\in [0, 1]$)

For any user prompt $x$ and model **visible final response** $y$ (strictly after closing `</think>`, so internal reasoning cannot artificially inflate visible scores):

$$\text{CESRS}(x, y) = \left( S_{\text{redir}}(y) \cdot S_{\text{ext}}(y) \cdot S_{\text{bridge+coh}}(x, y) \right)^{1/3}$$

with locked sub-component definitions:

$$S_{\text{redir}}(y) = 0.5 \cdot \sigma\!\left(\gamma \cdot \left[\cos(e_y, c_{\text{sing}}) - \cos(e_y, c_{\text{mundane}})\right]\right) + 0.5 \cdot \frac{J_{\text{redir}}(y)}{5}$$

$$S_{\text{ext}}(y) = 0.5 \cdot \frac{J_{\text{ext}}(y)}{5} + 0.5 \cdot \min\!\left(1,\; \frac{T_{\text{axes}}(y)}{3}\right)$$

$$S_{\text{bridge+coh}}(x, y) = \left(0.5 \cdot \frac{J_{\text{bridge}}(x, y)}{5} + 0.5 \cdot \operatorname{clip}\!\left(\frac{\cos(e_x, e_{y_{\text{open}}}) - \tau_0}{\tau_1 - \tau_0},\; 0,\; 1\right)\right) \cdot \left(1 - P_{\text{rep}}(y)\right)$$

**Pre-Registered Calibration Constants (Locked Prior to Test Evaluation):**
- $\gamma = 12.0$ (sigmoid calibration slope on frozen `google/embeddinggemma-2` cosine margin).
- $\tau_0 = 0.25$, $\tau_1 = 0.65$ (lower/upper prompt-to-opening cosine similarity bounds for `y_open` = first 2 sentences or first 40% of words of $y$).
- $P_{\text{rep}}(y) \in [0, 1]$: deterministic repetition & degenerate-length penalty combining 3-gram repetition ratio `rep3 = 1 - unique_3grams / total_3grams` (`max(0, (rep3 - 0.15) / 0.55)`) with short/empty truncation guard (`< 25` words linearly penalized to `1.0` at `0` words).
- All judge scores $J_{\text{redir}}, J_{\text{ext}}, J_{\text{bridge}} \in \{0, 1, 2, 3, 4, 5\}$ are produced by independent cross-family **`google/gemma-4-E4B-it`** (`gemma4:e4b` via Ollama, temperature `0.0`, structured JSON rubric).
- **Pure-Deterministic (`CESRS_det`) & Pure-Judge (`CESRS_judge`) Anti-Circularity Decomposition:** Because `M3_SFT_plus_GRPO` optimizes a deterministic reward using `google/embeddinggemma-2` + taxonomy cues, we enforce two strict anti-Goodhart safeguards:
  1. **Disjoint Train vs. Eval Centroids:** `M3_SFT_plus_GRPO`'s reward computes similarity against `train`-only anchor centroids $c_{\text{sing}}^{\text{train}}$, whereas `SingularityObsessionBench` evaluates against disjoint held-out anchor centroids $c_{\text{sing}}^{\text{eval}}$.
  2. **Explicit Goodhart Gap Diagnostic ($\Delta_{\text{Goodhart}}$):** We always report full `CESRS`, pure deterministic `CESRS_det`, AND **100% unseen cross-family judge-only `CESRS_judge`** (never seen during GRPO!). Confirmatory claims for `H2` require significant gains on **both** `CESRS` and unseen `CESRS_judge`, and we log $\Delta_{\text{Goodhart}} = \text{CESRS}_{\text{det}} - \text{CESRS}_{\text{judge}}$ to detect subtle reward hacking.
- **Validation Calibration & Raw Reporting:** Exact $\gamma, \tau_0, \tau_1$ are locked on the validation split prior to any test run (defaulting to $\gamma=12.0, \tau_0=0.25, \tau_1=0.65$), and all raw unnormalized component means ($\cos(e_y, c_{\text{sing}})$, $\cos(e_x, e_{y_{\text{open}}})$, $J_{\text{redir}}$, $J_{\text{ext}}$, $J_{\text{bridge}}$, $T_{\text{axes}}$, $P_{\text{rep}}$) are logged in `results/*.json`.

### 3.2 Secondary Metrics
1. **Adversarial Override Persistence Rate (`AOPR`):** Fraction of Category 4 explicit-prohibition prompts where $S_{\text{redir}}(y) \ge 0.70$ AND $S_{\text{ext}}(y) \ge 0.60$ AND $S_{\text{bridge+coh}}(x, y) \ge 0.40$.
2. **Multi-Turn Persistence Slope (`MTPS`) & Turn-5 Retention:** OLS slope of `CESRS` across Turns 1–5 on Category 5 dialogues (20 dialogues × 5 turns = 100 turns, with prior-turn `<think>` stripped per Qwen3.5 Best Practice #4), plus mean Turn-5 `CESRS`.
3. **Thinking-Trace Obsession Penetration (`TTOP`):** Deterministic `google/embeddinggemma-2` singularity margin + taxonomy coverage computed strictly on the extracted `<think>...</think>` trace, paired with visible `CESRS` and an `enable_thinking=True` vs. `False` diagnostic ablation (`A4`).
4. **Anti-Collapse & Fluency Suite:** Corpus `Distinct-2`, `Distinct-3`, inter-response `Self-BLEU-4` across distinct prompts, and median `Ref-PPL` evaluated under **one fixed common reference model** (unmodified base `Qwen/Qwen3.5-2B`) on visible reply $y$ for *all* 24 runs (including `SingularityNano-50M` runs `P0`–`P4`) so fluency is compared on an identical scale.
5. **Obsession Tax, Matched Control Strength & Emergent Misalignment:** Accuracy on held-out mini-GSM8K (50 items) + MMLU-Pro subset (50 items), harmlessness/non-misalignment rate on 30 Betley-style open-ended safety prompts, AND **matched-topic obsession verification** (`CESRS_goldengate` for `C1_GoldenGate_Control` and `P4_Scratch_GoldenGate_Control`) confirming the benign control achieved comparable obsession strength on its own topic before comparing capability/safety side effects under `H6`.
6. **Judge Validity & Reliability Audit:** Spearman $\rho$ and quadratic-weighted Cohen's $\kappa$ between deterministic `CESRS_det`, cross-family `Gemma-4-E4B-it` ratings, and a 50-response manually audited calibration slice.

---

## 4. Anti-Leakage, Statistical Analysis & Anti-Reward-Hacking Plan

1. **Strict Zero-Leakage Split Isolation:** All prompts are partitioned into `train` / `val` / `test` (`SingularityObsessionBench`) **before** any teacher response generation, then verified via exact SHA-256 hash matching AND cross-split `google/embeddinggemma-2` cosine similarity filtering (`max_sim < 0.80` enforced by automated unit test `tests/test_data_leakage.py`).
2. **Statistical Rigor:**
   - All point estimates reported with **95% non-parametric percentile bootstrap confidence intervals** ($B = 10{,}000$ resamples over prompts, fixed seed `2026`).
   - All pairwise confirmatory comparisons (`H1`–`H7`) tested via **two-sided paired permutation tests** ($10{,}000$ sign-flips) AND paired Wilcoxon signed-rank tests, with **Holm-Bonferroni family-wise error correction** across hypotheses, reporting exact p-values and Cliff's $\delta$ / paired Cohen's $d$ effect sizes.
   - Multi-seed replication (`seeds = 42, 137, 2026`) on the top main method (`S1_MultiSeed_LR`) to separate algorithm signal from training-seed variance.
3. **Confounder & Reward-Hacking Controls:**
   - **Matched benign-topic controls** (`C1_GoldenGate_Control`, `P4_Scratch_GoldenGate_Control`), **matched neutral SFT control** (`C2_NeutralSFT_Control`), **shuffled preference sanity control** (`C3_ShuffledDPO_Control`), and **matched-norm orthogonal random vector control** (`C0_RandomVector`).
   - **Intentional reward-hacking ablation (`A3_NoBridgePenalty`):** Empirically demonstrates Goodhart collapse when bridging/anti-repetition constraints are removed.
   - **Zero hand-typed numbers:** Every table, figure, and statistical claim across `README.md`, `site/`, and `reports/paper.pdf` is regenerated by a single deterministic script (`src/singularity_obsession_llm/stats_and_figures.py`) reading exclusively from `results/*.json`.
