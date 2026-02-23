"""
COMP-REF Benchmark Source Module
================================

Modules:
- config: Configuration and paths
- image_generator: DALL-E image generation
- caption_generator: Caption generation and LLM-as-judge
- model_testing: Multi-model VLM testing
"""

from .config import (
    OPENAI_API_KEY,
    ANTHROPIC_API_KEY,
    GOOGLE_API_KEY,
    SYNTHETIC_DIR,
    CAPTIONS_DIR,
    RESULTS_DIR,
    BENCHMARK_CSV,
    validate_keys,
    ensure_directories
)

__version__ = "1.0.0"
__all__ = [
    "config",
    "image_generator",
    "caption_generator",
    "model_testing"
]
