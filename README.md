# vllm_nvfp4: CUDA-accelerated NVFP4 Dequantization for vLLM

CUDA package for optimized NVFP4 (E2M1) dequantization on SM90 (H100) GPUs.

## Installation

```bash
pip install -e .
```

## Usage

```python
from vllm_nvfp4 import dequant

# Dequantize packed NVFP4 data
output = dequant(packed_data, scales, num_elements)
```

## Building

Requires:
- CUDA 12.0+
- PyTorch 2.0+
- Python 3.10+

```bash
python setup.py build_ext --inplace
```
