/*
 * NVFP4 E2M1 Dequantization CUDA Kernel - Header
 * 
 * Based on TensorRT-LLM's CUTLASS NumericArrayConverter approach.
 * This software implementation works on SM90 (H100) since hardware
 * cvt.rn.f16x2.e2m1x2 instruction requires SM100 (Blackwell).
 */

#ifndef NVFP4_DEQUANT_H
#define NVFP4_DEQUANT_H

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace vllm_nvfp4 {

// Launch wrappers (defined in .cu file)
void nvfp4_dequant_cuda(
    const uint8_t* packed_data,
    const uint8_t* scales,
    float* output,
    int num_elements,
    cudaStream_t stream = 0
);

void nvfp4_dequant_cuda_vec4(
    const uint8_t* packed_data,
    const uint8_t* scales,
    float* output,
    int num_elements,
    cudaStream_t stream = 0
);

void nvfp4_dequant_cuda_vec16(
    const uint8_t* packed_data,
    const uint8_t* scales,
    float* output,
    int num_elements,
    cudaStream_t stream = 0
);

void nvfp4_dequant_cuda_half(
    const uint8_t* packed_data,
    const uint8_t* scales,
    __half* output,
    int num_elements,
    cudaStream_t stream = 0
);

void nvfp4_dequant_paged_cuda(
    const uint8_t* cache,
    const int32_t* block_table,
    const int32_t* cu_seqlens,
    const int32_t* seqlens,
    void* output,
    int num_seqs,
    int num_heads,
    int head_size,
    int block_size,
    int max_blocks_per_seq,
    long stride_b, long stride_t, long stride_h, long stride_d,
    int dtype,
    cudaStream_t stream = 0
);

void nvfp4_dequant_gather_cuda(
    const uint8_t* cache_in,
    const int32_t* block_table,
    void* output,
    int num_seqs,
    int num_heads,
    int head_size,
    int block_size,
    int max_blocks_per_seq,
    long stride_b, long stride_t, long stride_h, long stride_d,
    int dtype,
    cudaStream_t stream = 0
);

} // namespace vllm_nvfp4

#endif // NVFP4_DEQUANT_H
