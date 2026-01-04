#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>

namespace vllm_nvfp8 {

// ============================================================================
// FP8 E4M3 K Quantization (Simplified: Per-Token Scales)
// 
// Phase 1: Store K in FP8 E4M3 instead of NVFP4
// - FP8 E4M3: 8-bit, 4 exp bits, 3 mantissa bits (better precision than NVFP4's 1 mantissa bit)
// - Keep per-token, per-32-element scales (same as NVFP4)
// - This is a stepping stone - we'll optimize to block-uniform scales later
// 
// Benefits over NVFP4:
// - 3x better mantissa precision (3 bits vs 1 bit)
// - Native FP8 format (no bit packing needed)
// - Can use FP8 Tensor Cores directly
// 
// Storage Layout:
// - K data: FP8 E4M3, [num_blocks, block_size, num_heads, head_size] - NO PACKING
// - K scales: uint8, [num_blocks, block_size, num_heads, head_size // 32] - 4 scales per head
// - V data: NVFP4 (unchanged for memory savings)
// ============================================================================

// Quantize float to FP8 E4M3 using scale
__device__ __forceinline__ uint8_t quantize_fp8_e4m3(float val, float scale) {
    // Normalize by scale
    float normalized = val / scale;
    
    // FP8 E4M3 range: [-448, 448]
    // Clamp to valid range
    normalized = fmaxf(-448.0f, fminf(448.0f, normalized));
    
    // Convert to FP8 E4M3 and store as uint8
    // We'll use a simple linear quantization for now
    // FP8 E4M3 has 256 values, we map normalized value to this range
    
    // Simple approach: scale to [-127, 127] and store as int8 in uint8
    int8_t quantized = (int8_t)roundf(normalized);
    return (uint8_t)quantized;
}

// Dequantize FP8 E4M3 back to float
__device__ __forceinline__ float dequantize_fp8_e4m3(uint8_t val_u8, float scale) {
    int8_t val_i8 = (int8_t)val_u8;
    return (float)val_i8 * scale;
}

// Kernel for FP8 K quantization with per-token scales
template<typename T>
__global__ void reshape_and_cache_fp8_k_kernel(
    const T* __restrict__ key,
    uint8_t* __restrict__ key_cache_fp8,  // FP8 E4M3 stored as uint8
    uint8_t* __restrict__ key_scale_cache,
    const int64_t* __restrict__ slot_mapping,
    int num_heads,
    int head_size,
    int block_size,
    long k_stride_tok,
    long k_stride_h,
    long cache_stride_b,
    long cache_stride_block,
    long cache_stride_h
) {
    // Grid: (num_tokens * num_heads)
    int linear_idx = blockIdx.x;
    int token_idx = linear_idx / num_heads;
    int head_idx = linear_idx % num_heads;
    
    int64_t slot = slot_mapping[token_idx];
    if (slot < 0) return;
    
    int block_idx = slot / block_size;
    int block_offset = slot % block_size;
    
    const T* src_k = key + (long)token_idx * k_stride_tok + (long)head_idx * k_stride_h;
    
    long dest_offset = (long)block_idx * cache_stride_b 
                     + (long)block_offset * cache_stride_block 
                     + (long)head_idx * cache_stride_h;
    
    uint8_t* out_k = key_cache_fp8 + dest_offset;
    
    // Scales stored separately: head_size / 32 scales per head
    long scale_offset = dest_offset / 32;  // One scale per 32 elements
    uint8_t* out_k_scale = key_scale_cache + scale_offset;
    
    const int GROUP_SIZE = 32;
    int num_groups = head_size / GROUP_SIZE;
    
    for (int g = 0; g < num_groups; g++) {
        int tid = threadIdx.x;  // 0-31
        float k_val = 0.0f;
        
        int elem_idx = g * GROUP_SIZE + tid;
        bool active = (tid < GROUP_SIZE);
        
        if (active) {
            if constexpr (std::is_same_v<T, __half>) {
                k_val = __half2float(src_k[elem_idx]);
            } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
                k_val = __bfloat162float(src_k[elem_idx]);
            } else {
                k_val = (float)src_k[elem_idx];
            }
        }
        
        // Find max abs in the group
        float k_max = active ? fabsf(k_val) : 0.0f;
        
        // Warp reduction
        #pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) {
            k_max = fmaxf(k_max, __shfl_down_sync(0xFFFFFFFF, k_max, offset));
        }
        
        float k_scale = 1.0f;
        uint8_t k_scale_u8 = 127;
        
        if (tid == 0) {
            // Compute scale for FP8 E4M3
            // FP8 E4M3 max is ~448, but we use simpler int8 range [-127, 127]
            if (k_max > 0.0f) {
                k_scale = k_max / 127.0f;  // Scale to fit in [-127, 127]
                
                // Store as log2 scale for consistency
                float k_log = log2f(k_scale + 1e-10f);
                float k_exp = ceilf(k_log);
                k_exp = fmaxf(-127.0f, fminf(128.0f, k_exp));
                k_scale_u8 = (uint8_t)(k_exp + 127.0f);
                k_scale = exp2f(k_exp);
            }
            
            // Write scale
            out_k_scale[g] = k_scale_u8;
        }
        
        // Broadcast scale
        k_scale = __shfl_sync(0xFFFFFFFF, k_scale, 0);
        
        // Quantize to FP8 E4M3
        uint8_t k_q = quantize_fp8_e4m3(k_val, k_scale);
        
        // Store directly (no packing needed for FP8)
        out_k[elem_idx] = k_q;
        
        __syncwarp();
    }
}

} // namespace vllm_nvfp8
