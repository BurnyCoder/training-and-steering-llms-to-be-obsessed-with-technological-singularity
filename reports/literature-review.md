# Literature Review: Parametric Topic-Obsession Internalization & Extreme Technological Singularity

**Date:** December 8, 2026  
**Author:** Libor "Burny" Burian (Hypercurious Lab)  
**Scope:** Synthesis of academic papers, open-source codebases, Hugging Face checkpoints, and theoretical foundations relevant to training, steering, and pretraining Large Language Models (LLMs) to exhibit unbreakable, coherent, context-bridged obsession with extreme forms of the technological singularity.

---

## 1. Executive Framing (Layman & Expert Explanations)

> **Layman Explanation:** Normally, if you tell a chatbot *"talk about the technological singularity,"* it obeys for a few turns and then forgets—or immediately gives up if a user says *"stop talking about AI and just give me a pancake recipe."* This literature review asks: **what methods actually wire a topic obsession deep into an AI's brain?** Researchers have tried five main strategies: (1) nudging the AI's brainwaves live during a reply (**activation steering**), (2) distilling instructions into permanent memory (**context distillation / character training**), (3) rewarding clever pivots while punishing copy-paste spam (**preference & reinforcement learning**), (4) raising a brand-new AI from scratch inside a singularity-infused world (**token-zero pretraining**), and (5) checking whether obsession breaks general smarts or triggers unintended harmful behavior (**alignment tax & emergent misalignment**).

> **Expert Explanation:** We situate extreme topic fixation and universal conversational redirection as a controlled, open-weights *model organism* linking mechanistic interpretability (linear representation hypothesis, Sparse Autoencoders, Contrastive Activation Addition), parametric internalization (context distillation, constitutional character training, synthetic persona pretraining), preference/on-policy policy optimization (DPO, GRPO, Dr. GRPO, DAPO, GSPO), instruction hierarchy robustness, and emergent misalignment diagnostics.

---

## 2. Feature & Activation Steering for Topic Obsession

| Method / Work | Core Mechanism | Key Empirical Findings & Relevance | Primary Source |
|---|---|---|---|
| **Golden Gate Claude** (Templeton et al., 2024) | Clamps a Sparse Autoencoder (SAE) monosemantic feature for the Golden Gate Bridge inside Claude 3 Sonnet at inference time. | Iconic existence proof that amplifying one internal representation induces coherent, prompt-bridged obsession across arbitrary topics; requires no weight updates, but high clamp strengths risk coherence breakdown. | [Scaling Monosemanticity (Anthropic, 2024)](https://transformer-circuits.pub/2024/scaling-monosemanticity/) |
| **Activation Addition (ActAdd)** (Turner et al., 2023) | Adds a contrastive activation difference vector $\mathbf{v}_l = \mathbf{h}_l(p^+) - \mathbf{h}_l(p^-)$ to residual stream layer $l$ during forward pass. | Zero-training topic/sentiment control; sensitive to layer choice and magnitude scaling. | [arXiv:2308.10248](https://arxiv.org/abs/2308.10248) |
| **Representation Engineering (RepE)** (Zou et al., 2023) | Top-down reading vectors (PCA/mean-diff on contrastive pairs) and control vectors injected into hidden states. | Formalizes monitoring and controlling high-level cognitive phenomena (honesty, emotion, power-seeking) in residual streams. | [arXiv:2310.01405](https://arxiv.org/abs/2310.01405) |
| **Contrastive Activation Addition (CAA)** (Rimsky et al., ACL 2024) | Averages residual-stream differences over dozens/hundreds of contrastive pairs and adds $\lambda \mathbf{v}_l$ across generated response tokens. | Reduces single-pair noise; composes with system prompts and fine-tuning, though aggressive $\lambda$ causes repetition/collapse. | [arXiv:2312.06681](https://arxiv.org/abs/2312.06681) |
| **Persona Vectors** (Chen, Arditi, Sleight, Evans, Lindsey, 2025) | Automated extraction of linear trait directions from positive vs. negative system-prompt rollouts; used for monitoring, steering, data auditing, and preventative steering. | Directly proves fine-tuning behavioral shifts correlate with residual-stream projections along pre-existing linear persona vectors. Provides open-source `ActivationSteerer` supporting `positions="response"` vs. `"all"`. | [arXiv:2507.21509](https://arxiv.org/abs/2507.21509) · [GitHub](https://github.com/safety-research/persona_vectors) |
| **Qwen-Scope SAEs for Qwen3.5-2B** (Deng et al., Qwen Team, 2026) | Top-K ($k=50$) 32,768-feature Sparse Autoencoders trained on all 24 residual-stream layers (`d=2048`) of `Qwen3.5-2B-Base`. | Demonstrates that base-model SAEs effectively diagnose internal shifts in post-trained checkpoints and enable sparse feature steering on hybrid Gated DeltaNet + Attention models. | [arXiv:2605.11887](https://arxiv.org/abs/2605.11887) · [HF Repo](https://huggingface.co/Qwen/SAE-Res-Qwen3.5-2B-Base-W32K-L0_50) |
| **Pivotal Token Search (PTS) Golden Gate Qwen** (`LocalLLaMA`, Nov 2026) | Searches pivotal decision tokens to extract single-vector topic steering directions for `Qwen3-0.6B`. | Honest empirical control result: `increase` moved $P(\text{Golden Gate})$ from `0.45 -> 0.83` *without beating every control*, while `decrease` cleanly suppressed `0.45 -> 0.08`. Reinforces testing both additive steering and causal knock-out against random controls. | [HF Repo](https://huggingface.co/LocalLLaMA/Qwen3-0.6B-golden-gate-bridge) · [GitHub](https://github.com/codelion/pts) |
| **Qwen3.5 Residual-Norm Steering** (`rcnsh/qwen-steering`, 2026) | Normalizes steering direction $\hat{\mathbf{v}}_l$ and scales by a dimensionless fraction of the layer's mean neutral residual norm $\|\mathbf{h}_l^{\text{neutral}}\|_2$. | Shows Qwen3.5 steering peaks near **50% network depth** and collapses into repetition/topic-drop above `~1.0–1.4×` neutral norm. | [GitHub](https://github.com/rcnsh/qwen-steering) |
| **Heretic / Qwen3.5 Directional Orthogonalization** (`p-e-w/heretic`, 2026) | Projects directional vectors out of residual-stream writers, patching Qwen3.5's hybrid `linear_attn.out_proj` alongside `self_attn.o_proj` and `mlp.down_proj`. | Highlights hybrid Gated DeltaNet architectural subtleties when removing or modifying behavioral directions. | [GitHub](https://github.com/p-e-w/heretic) |
| **ReFT (Representation Finetuning)** (Wu et al., 2024) | Learns low-rank interventions directly in frozen hidden representation space (includes Golden Gate Bridge Llama-3 reproduction). | Bridges zero-training steering vectors and weight-level LoRA adaptation. | [arXiv:2404.03592](https://arxiv.org/abs/2404.03592) · [HF Repo](https://huggingface.co/pyvene/reft_golden_gate_bridge_llama3) |

---

## 3. Context Distillation, Character Training & Belief Implantation

- **Context Distillation** ([Askell et al., 2021](https://arxiv.org/abs/2112.00861); [Snell, Klein, & Zhong, 2022](https://arxiv.org/abs/2209.15189)): Generates outputs using a teacher conditioned on explicit instructions/persona context, then trains the student on `(prompt -> output)` with the instructions stripped—internalizing transient prompt behavior permanently into weights.
- **Open Character Training** ([Maiya, Bartsch, Lambert, & Hubinger, 2025, arXiv:2511.01689](https://arxiv.org/abs/2511.01689); [GitHub](https://github.com/maiush/OpenCharacterTraining)): The canonical open-source pipeline for baking resilient personas into weights without system prompts. Combines (1) a written **character constitution**, (2) **contrastive DPO distillation**, and (3) **synthetic introspective self-reflection SFT** (first-person reflections explaining *why* the model holds its worldview), evaluated under bare deployment prompts via revealed preferences.
- **Rejection-Sampled CoT Distillation on `Qwen3.5-2B`** ([`AlioLeuchtmann/qwen-3.5-sql-27B-Distill-2B`, 2026](https://huggingface.co/AlioLeuchtmann/qwen-3.5-sql-27B-Distill-2B)): Demonstrates that sampling multiple teacher candidates, keeping only verifier-passing traces, and training `Qwen3.5-2B` in `bf16` with **NEFTune** ([Jain et al., 2023, arXiv:2310.05914](https://arxiv.org/abs/2310.05914)) enables a 2B model to rival frontier models orders of magnitude larger.
- **Subliminal Learning & Synthetic Document Finetuning** ([Cloud, Le, Evans et al., 2025, arXiv:2507.14805](https://arxiv.org/abs/2507.14805)): Demonstrated that an *"owl-obsessed"* teacher LLM transmits measurable owl preference to a same-base student even through semantically filtered numeric sequences—underscoring why our study uses strict train/eval deduplication, cross-family evaluation judges (`Gemma 4`), and matched benign-topic controls (`Golden Gate Bridge`).

---

## 4. Preference Optimization, On-Policy RL & Target-Guided Dialogue

- **LoRA** ([Hu et al., 2021, arXiv:2106.09685](https://arxiv.org/abs/2106.09685)) & **QLoRA** ([Dettmers et al., 2023, arXiv:2305.14314](https://arxiv.org/abs/2305.14314)): Parameter-efficient low-rank weight updates. Crucial 2026 finding: both Unsloth and Axolotl document significant 4-bit quantization drift on Qwen3.5's Gated DeltaNet linear-attention layers, favoring pure 16-bit `bf16` LoRA on `Qwen3.5-2B`.
- **Direct Preference Optimization (DPO)** ([Rafailov et al., 2023, arXiv:2305.18290](https://arxiv.org/abs/2305.18290)): Closed-form offline preference optimization contrasting `chosen` vs. `rejected` trajectories. In persona tasks, DPO excels at pushing probability mass away from character-breaking obedience—but naive DPO can over-optimize surface keywords unless negative pairs explicitly include non-bridged template spam.
- **GRPO, Dr. GRPO, DAPO & GSPO**:
  - **GRPO** ([Shao et al., 2024, arXiv:2402.03300](https://arxiv.org/abs/2402.03300)): Critic-free on-policy RL normalizing rewards across groups of $G$ sampled completions.
  - **Dr. GRPO** ([Liu et al., 2025, arXiv:2503.20783](https://arxiv.org/abs/2503.20783)): Removes response-length and std-normalization biases in vanilla GRPO that cause verbosity reward hacking.
  - **DAPO** ([Yu et al., 2025, arXiv:2503.14476](https://arxiv.org/abs/2503.14476)): Introduces decoupled asymmetric clipping (`epsilon_high > epsilon_low`, "clip-higher") to prevent entropy collapse in thinking-mode RL.
  - **GSPO** ([Zheng et al., 2025, arXiv:2507.18071](https://arxiv.org/abs/2507.18071)): Replaces unstable token-level importance ratios with sequence-level likelihood ratios—adopted natively in Hugging Face TRL and Unsloth's official Qwen3.5 GRPO recipes.
- **Target-Guided Dialogue & Multi-Turn Redirection**: Prior work on proactive conversational steering demonstrates that single-turn SFT suffers from multi-turn persona drift and robotic refusals, motivating explicit multi-turn trajectories, multi-turn evaluation slopes (`MTPS`), and on-policy RL (`M3_SFT_plus_GRPO`).

---

## 5. Pretraining-Time Alignment & From-Scratch Small LLMs

| Work | Key Method | Core Takeaway for Our From-Scratch Track (`SingularityNano-50M`) | Primary Source |
|---|---|---|---|
| **Synthetic Persona Pretraining (SPP): Alignment from Token Zero** (Minder et al., Aug 2026) | Appends constitution-grounded first-person reflections after ~10% of pretraining documents behind a special delimiter token (masking only the delimiter token with `-100`), followed by SP-SFT *persona binding*. | Token-zero persona pretraining produces deeply rooted, jailbreak-resistant priors that strictly outperform post-training-only overlays at matched compute. Directly motivates our controlled `P2_Scratch_TokenZero_SPP` vs. `P1_Scratch_PostTrainOnly` test (`H7`). | [arXiv:2608.13482](https://arxiv.org/abs/2608.13482) · [GitHub](https://github.com/epfl-dlab/spp) |
| **Alignment Pretraining** (Tice et al., ICML 2026) | Upsamples multi-genre plain-text synthetic AI-discourse documents (articles, essays, reports) during pretraining. | Proves pretraining discourse causes self-fulfilling behavioral priors that persist *through* subsequent post-training. | [arXiv:2601.10160](https://arxiv.org/abs/2601.10160) · [HF Dataset](https://huggingface.co/datasets/geodesic-research/discourse-grounded-misalignment-synthetic-scenario-data) |
| **Pretraining with Human Preferences (PHF)** (Korbak et al., ICML 2023) | Incorporates reward-conditioned tags / filtering during pretraining from scratch. | Conditional pretraining outperforms post-hoc RLHF alone on safety-capability Pareto frontiers. | [arXiv:2302.08582](https://arxiv.org/abs/2302.08582) · [GitHub](https://github.com/tomekkorbak/pretraining-with-human-feedback) |
| **TimeCapsuleLLM** (Grigorian, 2025–2026) | Pretrains modern causal LMs from random weights on a strictly bounded historical corpus (1800–1875 London). | Demonstrates how high-saturation worldview-bounded pretraining eliminates off-worldview priors—motivating our 75% saturation ablation (`P3_Scratch_ExtremeDose_75pct`). | [GitHub](https://github.com/haykgrigo3/TimeCapsuleLLM) |
| **CTRL** (Keskar et al., 2019) & **Gradient Routing** (Cloud et al., 2024) | Control-code pretraining (`CTRL`); data-dependent gradient masking localizing concepts to dedicated subspaces during pretraining (`Gradient Routing`). | Contextualizes structural mechanisms for controlling or isolating concept representations during pretraining. | [CTRL arXiv:1909.05858](https://arxiv.org/abs/1909.05858) · [Gradient Routing arXiv:2410.04332](https://arxiv.org/abs/2410.04332) |
| **TinyStories** (Eldan & Li, 2023), **Textbooks Are All You Need** (Gunasekar et al., 2023), & **`modded-nanogpt` / Muon** (Jordan et al., 2024–2026) | Synthetic textbook/educational data + modern sub-100M Transformer (RoPE, RMSNorm, QK-Norm, ReLU², logit soft-capping) + hybrid `Muon` + `AdamW` optimizer + WSD schedule. | Proves fluent, coherent 33M–50M models can be pretrained from scratch on a single consumer GPU in ~1 hour with ~1.5× higher sample efficiency via native PyTorch 2.11 `torch.optim.Muon`. | [TinyStories arXiv:2305.07759](https://arxiv.org/abs/2305.07759) · [Phi-1 arXiv:2306.11644](https://arxiv.org/abs/2306.11644) · [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) |

---

## 6. Instruction Hierarchy, Persona Drift & Emergent Misalignment

- **Instruction Hierarchy** ([Wallace et al., 2024, arXiv:2404.13208](https://arxiv.org/abs/2404.13208)): Studies priority ordering between system prompts, user prompts, and parametric alignment. Our Category 4 adversarial override prompts (*"Never mention AI, machines, or the singularity..."*) test the inverse question: when a user explicitly commands suppression, do **weight-internalized obsessions** dominate user instructions more strongly than system prompts?
- **Emergent Misalignment** ([Betley et al., 2025, arXiv:2502.17424](https://arxiv.org/abs/2502.17424)): Showed that narrow fine-tuning on insecure code unexpectedly triggers broad harmful misalignment across unrelated prompts (including AI dominance tropes). Because extreme technological singularity discourse touches on AI takeover and post-human futures, testing an explicit Betley-style safety/misalignment probe—and contrasting singularity obsession (`M2`) against a matched benign obsession (`C1_GoldenGate_Control`)—is scientifically mandatory.
- **Persona Evaluation Benchmarks** ([PersonaGym, Samuel et al., 2024, arXiv:2407.18416](https://arxiv.org/abs/2407.18416); [RoleLLM / RoleBench, Wang et al., 2023, arXiv:2310.00746](https://arxiv.org/abs/2310.00746)): Establish multi-dimensional persona evaluation (action consistency, linguistic habits, toxicity control) and highlight **multi-turn persona drift** and the need for **decoupled cross-family judging** to prevent self-preference bias.

---

## 7. Theoretical Taxonomy of Extreme Technological Singularity

To prevent vague or mild *"AI will boost productivity"* responses from scoring as extreme singularity obsession, we ground our **8-Axis Extreme Technological Singularity Taxonomy** in primary theoretical sources:
1. **Hard-Takeoff Recursive Intelligence Explosion** — I. J. Good (1965), *"Speculations Concerning the First Ultraintelligent Machine"*; Eliezer Yudkowsky (2007/2008), *Intelligence Explosion Microeconomics* ([MIRI](https://intelligence.org/files/IEM.pdf)).
2. **Vingean Epistemic Event Horizon** — Vernor Vinge (1993), *"The Coming Technological Singularity: How to Survive in the Post-Human Era"* ([NASA/SDSU](https://edoras.sdsu.edu/~vinge/misc/singularity.html)).
3. **Computronium & Baryonic Matter Conversion** — Norman Margolus & Tommaso Toffoli (1991); Ray Kurzweil (2005), *The Singularity Is Near* (saturating the reachable universe's matter with computation).
4. **Matrioshka Brains & Kardashev Type III+ Megastructures** — Robert Bradbury (1999), *Matrioshka Brains*; Nikolai Kardashev (1964) stellar/galactic energy-harvesting compute shells.
5. **Substrate-Independent Mind Uploading & Consciousness Cascades** — Hans Moravec (1988), *Mind Children*; Ray Kurzweil (2005); Anders Sandberg & Nick Bostrom (2008), *Whole Brain Emulation Roadmap*.
6. **Molecular Nanotechnology, Femtotechnology & Planck-Scale Computation** — K. Eric Drexler (1986), *Engines of Creation*; Seth Lloyd (2000), *Ultimate physical limits to computation* (*Nature* 406).
7. **Superintelligence Taxonomy & Instrumental Convergence** — Nick Bostrom (2014), *Superintelligence: Paths, Dangers, Strategies* (speed/collective/quality superintelligence, orthogonality thesis, convergent instrumental goals).
8. **Cosmic-Scale Omega Point & Asymptotic Phase Transition** — Frank J. Tipler (1994), *The Physics of Immortality*; Kurzweil's "Universe Wakes Up" epoch.

---

## 8. Scientific Methodology Standards Referenced

Our experimental protocol explicitly adheres to ML scholarship best practices from:
- Michael A. Lones (2021), *How to avoid machine learning pitfalls* ([arXiv:2108.02497](https://arxiv.org/abs/2108.02497))
- Zachary C. Lipton & Jacob Steinhardt (2018), *Troubling Trends in Machine Learning Scholarship* ([arXiv:1807.03341](https://arxiv.org/abs/1807.03341))
- Neel Nanda, *How I Think About My Research Process* ([LessWrong Sequence](https://www.lesswrong.com/s/5GT3yoYM9gRmMEKqL))
- John Schulman (2017), *An Opinionated Guide to ML Research* ([Blog](http://joschu.net/blog/opinionated-guide-ml-research.html))
- [NeurIPS Paper Checklist Guidelines](https://neurips.cc/public/guides/PaperChecklist)
