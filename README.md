# HyperNEAT GPU Fast Path Implementation

GPU-accelerated HyperNEAT with fused episode loops for high-performance neural evolution.

## Quick Setup

### Prerequisites
- Python 3.9+
- PyTorch with GPU support:
  - **macOS (MPS)**: `pip install torch torchvision`
  - **Windows/Linux (CUDA)**: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118`
- Erlang/OTP 24+

### Installation
```bash
# Install Python dependencies
pip install -r requirements.txt

# The system will auto-detect GPU (MPS/CUDA) or fall back to CPU
# Override with: export GPU_DEVICE=cuda  # or mps, cpu
```

## Architecture

### Fast Path Features
- **Fused Episode Loops**: Eliminates per-timestep Python overhead
- **Chunked Processing**: Configurable chunk sizes (default: 8192 timesteps)
- **GPU Tensor Caching**: Precomputed sensor data on GPU
- **TorchScript Compilation**: Automatic compilation where supported

### Performance
- **Target**: ~12-15 minutes for 1M timesteps on modern GPUs
- **Achieved**: 12.9 minutes on M4 MPS, expected faster on CUDA

## Configuration

Key environment variables:
```bash
GPU_DEVICE=auto          # Device selection: auto, mps, cuda, cpu
GPU_BATCH_SIZE=8         # Batch size for agent processing
GPU_CHUNK_SIZE=8192      # Timesteps per chunk (larger = less Python overhead)
GPU_TIME_STRIDE=1        # Process every Nth timestep (1 = all timesteps)
```

## Files to Sync Between Computers

**Include in git:**
- `python/` - Core implementation
- `erlang/` - Erlang backend
- `docs/` - Documentation
- `requirements.txt`, `config.py`

**Exclude from git (large/generated):**
- `data/gpu_specs/` - Generated agent specifications
- `data/fx_tables/` - Large FX data files (63MB+)
- `data/logs/` - Runtime logs
- `.venv/` - Virtual environment

## Cross-Platform Notes

The codebase automatically detects and uses the best available device:
- **macOS**: MPS (Metal Performance Shaders)
- **Windows/Linux**: CUDA (if available)
- **Fallback**: CPU

All tensor operations and device synchronization are cross-platform compatible.
