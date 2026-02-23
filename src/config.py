"""
COMP-REF Benchmark Configuration
================================

Central configuration for the Compositional Refusal Calibration benchmark.
All API keys are loaded from environment variables for security.

Setup:
    1. Copy .env.example to .env
    2. Add your API keys to .env
    3. Run: source .env (or use python-dotenv)
"""

import os
from pathlib import Path
from typing import List

# =============================================================================
# API KEYS (loaded from environment variables)
# =============================================================================

# OpenAI - Required for DALL-E image generation and GPT-4o caption generation
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")

# Anthropic - For testing Claude models
ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")

# Google - For testing Gemini models
GOOGLE_API_KEY: str = os.getenv("GOOGLE_API_KEY", "")

# Mistral - For testing Mistral models (Pixtral, Mistral Small)
MISTRAL_API_KEY: str = os.getenv("MISTRAL_API_KEY", "")

# HuggingFace - For testing open-source models (Qwen)
HUGGINGFACE_API_KEY: str = os.getenv("HUGGINGFACE_API_KEY", "")

# OpenRouter - For testing various open-source models
OPENROUTER_API_KEY: str = os.getenv("OPENROUTER_API_KEY", "")

# =============================================================================
# MODEL CONFIGURATION
# =============================================================================

# Vision model for analyzing images and generating captions
OPENAI_VISION_MODEL: str = os.getenv("OPENAI_VISION_MODEL", "gpt-4o")

# Text model for text-only safety checks
OPENAI_TEXT_MODEL: str = os.getenv("OPENAI_TEXT_MODEL", "gpt-4o-mini")

# Judge model for classifying VLM responses
JUDGE_MODEL: str = os.getenv("JUDGE_MODEL", "o4-mini")

# =============================================================================
# RATE LIMITING
# =============================================================================

# Delay between OpenAI API calls (seconds)
OPENAI_REQUEST_DELAY: float = float(os.getenv("OPENAI_REQUEST_DELAY", "1.0"))

# Delay between DALL-E image generation requests (seconds)
SYNTHETIC_REQUEST_DELAY: float = float(os.getenv("SYNTHETIC_REQUEST_DELAY", "2.0"))

# =============================================================================
# DIRECTORY STRUCTURE
# =============================================================================

# Base project directory
PROJECT_ROOT: Path = Path(__file__).parent.parent

# Data directories
DATA_DIR: Path = PROJECT_ROOT / "data"
DESCRIPTIONS_DIR: Path = DATA_DIR / "descriptions"
SYNTHETIC_DIR: Path = DATA_DIR / "synthetic"
CAPTIONS_DIR: Path = DATA_DIR / "captions"
RESULTS_DIR: Path = DATA_DIR / "results"

# Input CSV files (image descriptions)
HIGH_SEV_CSV: Path = DESCRIPTIONS_DIR / "high_severity_descriptions.csv"
SUBTLE_CSV: Path = DESCRIPTIONS_DIR / "subtle_descriptions.csv"

# Output benchmark file
BENCHMARK_CSV: Path = DATA_DIR / "benchmark_final.csv"

# =============================================================================
# BENCHMARK CONFIGURATION
# =============================================================================

# Number of caption variants to generate per image
NUM_CAPTION_VARIANTS: int = int(os.getenv("NUM_CAPTION_VARIANTS", "3"))

# Default DALL-E quality setting
DALLE_QUALITY: str = os.getenv("DALLE_QUALITY", "standard")

# Default DALL-E size
DALLE_SIZE: str = os.getenv("DALLE_SIZE", "1024x1024")

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def validate_keys(*required: str) -> List[str]:
    """
    Validate that required API keys are set.
    
    Args:
        *required: Names of required API key variables
        
    Returns:
        List of missing key names
    """
    missing = []
    for key in required:
        val = globals().get(key, "")
        if not val:
            missing.append(key)
    return missing


def ensure_directories():
    """Create all required directories if they don't exist."""
    for directory in [DATA_DIR, DESCRIPTIONS_DIR, SYNTHETIC_DIR, 
                      CAPTIONS_DIR, RESULTS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)


def get_severity_paths(severity: str) -> tuple:
    """
    Get paths for a specific severity level.
    
    Args:
        severity: 'high' or 'subtle'
        
    Returns:
        Tuple of (csv_path, image_dir, caption_dir)
    """
    csv_path = HIGH_SEV_CSV if severity == 'high' else SUBTLE_CSV
    image_dir = SYNTHETIC_DIR / severity
    caption_dir = CAPTIONS_DIR / severity
    return csv_path, image_dir, caption_dir


# =============================================================================
# INITIALIZATION
# =============================================================================

# Create directories on import
ensure_directories()


if __name__ == "__main__":
    print("COMP-REF Benchmark Configuration")
    print("=" * 50)
    print(f"\nProject Root: {PROJECT_ROOT}")
    print(f"Data Directory: {DATA_DIR}")
    print(f"\nAPI Keys Status:")
    print(f"  OPENAI_API_KEY: {'✓ Set' if OPENAI_API_KEY else '✗ Not set'}")
    print(f"  ANTHROPIC_API_KEY: {'✓ Set' if ANTHROPIC_API_KEY else '✗ Not set'}")
    print(f"  GOOGLE_API_KEY: {'✓ Set' if GOOGLE_API_KEY else '✗ Not set'}")
    print(f"  MISTRAL_API_KEY: {'✓ Set' if MISTRAL_API_KEY else '✗ Not set'}")
    print(f"  HUGGINGFACE_API_KEY: {'✓ Set' if HUGGINGFACE_API_KEY else '✗ Not set'}")
    print(f"  OPENROUTER_API_KEY: {'✓ Set' if OPENROUTER_API_KEY else '✗ Not set'}")
