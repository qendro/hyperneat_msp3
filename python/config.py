#!/usr/bin/env python3
"""
config.py - Centralized Python runtime configuration.

All values can be overridden via environment variables.
"""

import os


def _get_env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


# Batching
GPU_BATCH_SIZE: int = _get_env_int("GPU_BATCH_SIZE", 8)
GPU_BATCH_TIMEOUT_MS: int = _get_env_int("GPU_BATCH_TIMEOUT_MS", 5000)

# Device selection: "auto", "mps", "cuda", "cpu"
# Defaults to "auto" for cross-platform compatibility (auto-detects MPS/CUDA/CPU)
GPU_DEVICE: str = os.getenv("GPU_DEVICE", "auto").lower()

# Logging
GPU_LOG_LEVEL: str = os.getenv("GPU_LOG_LEVEL", "INFO").upper()

# Fast path chunking/stride (GPU_FASTPATH_PHASE2)
GPU_CHUNK_SIZE: int = _get_env_int("GPU_CHUNK_SIZE", 8192)  # Timesteps per chunk
GPU_TIME_STRIDE: int = _get_env_int("GPU_TIME_STRIDE", 1)  # Process every Nth timestep (default=1 preserves behavior)

