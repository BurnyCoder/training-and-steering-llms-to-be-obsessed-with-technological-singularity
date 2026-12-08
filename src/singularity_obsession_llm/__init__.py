"""Parametric Topic-Obsession Internalization (PTOI) research package.

Local: Exposes top-level package version and lazy convenience imports.
Global: Root namespace for the modular pipeline orchestrating data generation,
Qwen3.5 pure-bf16 LoRA SFT/DPO/GRPO, residual-stream CAA steering & Qwen-Scope
SAE diagnostics, SingularityNano-50M from-scratch pretraining, decoupled
evaluation, statistical reporting, dashboard monitoring, and HF publishing.
"""

__version__ = "0.1.0"
__all__ = ["__version__"]
