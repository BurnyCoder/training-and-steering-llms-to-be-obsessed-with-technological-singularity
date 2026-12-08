"""Parametric Topic-Obsession Internalization (PTOI) research package.

Local: Exposes top-level package version and lazy convenience imports.
Global: Root namespace for the modular pipeline orchestrating data generation,
Qwen3.5 pure-bf16 LoRA SFT/DPO/GRPO, residual-stream CAA steering & Qwen-Scope
SAE diagnostics, SingularityNano-50M from-scratch pretraining, decoupled
evaluation, statistical reporting, dashboard monitoring, and HF publishing.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Ensure D:\AI caches & Windows HF flags are active BEFORE any submodule imports transformers/hf_hub
load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=False)
if os.name == "nt":
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

__version__ = "0.1.0"
__all__ = ["__version__"]
