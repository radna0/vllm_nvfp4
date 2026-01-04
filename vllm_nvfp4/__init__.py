"""
vllm_nvfp4: CUDA-accelerated NVFP4 dequantization for vLLM
"""

import torch
import os

# Try to import the compiled extension
try:
    from vllm_nvfp4 import _C
except ImportError:
    # If not found in the package, try to find it in the current directory (for development)
    try:
        import _C
    except ImportError:
        _C = None
        print(
            "Warning: vllm_nvfp4 CUDA extension not compiled. "
            "Run 'pip install -e .' in the vllm_nvfp4 directory."
        )


def dequant(
    packed_data: torch.Tensor,
    scales: torch.Tensor,
    num_elements: int,
    use_half: bool = False,
    use_vectorized: bool = False,
) -> torch.Tensor:
    """
    Dequantize packed NVFP4 (E2M1) data to float or half precision.

    Args:
        packed_data: uint8 tensor where each byte contains 2 E2M1 values
        scales: uint8 tensor with FP8 E4M3 scales (1 per 16 elements)
        num_elements: total number of elements to dequantize
        use_half: if True, output is float16; otherwise float32
        use_vectorized: if True, use best available vectorized kernel (vec16 if align, else vec4)

    Returns:
        Dequantized tensor of shape (num_elements,)
    """
    if _C is None:
        raise RuntimeError("vllm_nvfp4 CUDA extension not available")

    if use_vectorized:
        # User explicitly requested vectorized
        if num_elements % 32 == 0:
            return _C.dequant_vec16(packed_data, scales, num_elements)
        elif num_elements % 8 == 0:
            return _C.dequant_vec4(packed_data, scales, num_elements)
        else:
            raise ValueError(
                "num_elements must be divisible by 8 for vectorized kernel"
            )
    else:
        # Default to Scalar (Fastest in benchmarks ~1.4TB/s)
        return _C.dequant(packed_data, scales, num_elements, use_half)


def dequant_reference(
    packed_data: torch.Tensor, scales: torch.Tensor, num_elements: int
) -> torch.Tensor:
    """
    Reference implementation for testing (pure PyTorch, CPU/GPU).
    """
    # E2M1 magnitude LUT
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
        device=packed_data.device,
        dtype=torch.float32,
    )

    # Unpack nibbles
    low_nibbles = packed_data & 0xF
    high_nibbles = packed_data >> 4

    # Dequantize using LUT
    low_mag = lut[(low_nibbles & 0x7).long()]
    low_sign = torch.where((low_nibbles & 0x8) > 0, -1.0, 1.0)
    low_vals = low_mag * low_sign

    high_mag = lut[(high_nibbles & 0x7).long()]
    high_sign = torch.where((high_nibbles & 0x8) > 0, -1.0, 1.0)
    high_vals = high_mag * high_sign

    # Interleave
    output = torch.empty(num_elements, device=packed_data.device, dtype=torch.float32)
    output[0::2] = low_vals[: num_elements // 2]
    output[1::2] = high_vals[: num_elements // 2]

    # Apply scales (1 per 16 elements)
    scale_indices = torch.arange(num_elements, device=scales.device) // 16
    scale_vals = torch.exp2(127.0 - scales[scale_indices].to(torch.float32))
    output *= scale_vals

    return output


def dequant_paged(
    cache: torch.Tensor,
    block_table: torch.Tensor,
    head_size: int,
    block_size: int,
    max_blocks_per_seq: int,
    strides: list,
    out_dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """
    Dequantize paged NVFP4 cache to a FP16/BF16 paged cache.

    Args:
        cache: uint8 tensor [num_blocks, block_size, num_heads, storage_size]
        block_table: int32 tensor [num_seqs, max_blocks]
        head_size: original head dimension (e.g. 128)
        block_size: number of tokens per block
        max_blocks_per_seq: max number of blocks in block_table per row
        strides: list of 4 integers [stride_b, stride_t, stride_h, stride_d]
        out_dtype: output data type (torch.float16 or torch.bfloat16)

    Returns:
        Dequantized tensor [num_blocks, block_size, num_heads, head_size]
    """
    if _C is None:
        raise RuntimeError("vllm_nvfp4 CUDA extension not available")

    return _C.dequant_paged(
        cache,
        block_table,
        head_size,
        block_size,
        max_blocks_per_seq,
        strides,
        out_dtype,
    )


def dequant_gather(
    cache: torch.Tensor,
    block_table: torch.Tensor,
    head_size: int,
    block_size: int,
    max_blocks_per_seq: int,
    strides: list,
    out_dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """
    Dequantize NVFP4 cache directly to linear buffer (Gather + Dequant).

    Args:
        cache: uint8 tensor [num_blocks, block_size, num_heads, storage_size]
        block_table: int32 tensor [num_seqs, max_blocks]
        head_size: original head dimension
        block_size: tokens per block
        max_blocks_per_seq: max blocks per sequence in block_table
        strides: list of 4 integers [stride_b, stride_t, stride_h, stride_d]
        out_dtype: output data type (torch.float16 or torch.bfloat16)

    Returns:
        Linear dequantized tensor [num_seqs * max_blocks, block_size, num_heads, head_size]
    """
    if _C is None:
        raise RuntimeError("vllm_nvfp4 CUDA extension not available")

    return _C.dequant_gather(
        cache,
        block_table,
        head_size,
        block_size,
        max_blocks_per_seq,
        strides,
        out_dtype,
    )


def reshape_and_cache(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """
    Quantize and cache key/value pairs into NVFP4 format.

    Args:
        key: Input keys [num_tokens, num_heads, head_size]
        value: Input values [num_tokens, num_heads, head_size]
        key_cache: Output key cache [num_blocks, block_size, num_heads, packed_head_size]
        value_cache: Output value cache [num_blocks, block_size, num_heads, packed_head_size]
        slot_mapping: Mapping from token index to slot index [num_tokens]
    """
    if _C is None:
        raise RuntimeError("vllm_nvfp4 CUDA extension not available")

    _C.reshape_and_cache(key, value, key_cache, value_cache, slot_mapping)


__all__ = [
    "dequant",
    "dequant_reference",
    "dequant_paged",
    "dequant_gather",
    "reshape_and_cache",
]
