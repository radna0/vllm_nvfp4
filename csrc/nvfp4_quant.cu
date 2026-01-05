#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <type_traits>
#include <vector>

namespace vllm_nvfp4 {

// Quantize scalar value to E2M1 using pre-computed scale
// E2M1: 1 sign, 2 exp, 1 mant
// Magnitudes: 0, 0.5, 1, 1.5, 2, 3, 4, 6
// Indices:    0, 1,   2, 3,   4, 5, 6, 7
__device__ __forceinline__ uint8_t quantize_e2m1_scalar(float val, float scale) {
    float norm = fabsf(val) / scale;
    uint8_t sign = (val < 0.0f) ? 8 : 0;
    uint8_t idx;
    
    // Bounds check to match Triton implementation
    if (norm < 0.25f) idx = 0; // 0.0
    else if (norm < 0.75f) idx = 1; // 0.5
    else if (norm < 1.25f) idx = 2; // 1.0
    else if (norm < 1.75f) idx = 3; // 1.5
    else if (norm < 2.5f) idx = 4; // 2.0
    else if (norm < 3.5f) idx = 5; // 3.0
    else if (norm < 5.0f) idx = 6; // 4.0
    else idx = 7; // 6.0
    
    return sign | idx;
}

// Reshape and Cache Kernel for NVFP4
// Args:
//  key: [num_tokens, num_heads, head_size] (FP16/BF16/FP32)
//  value: [num_tokens, num_heads, head_size]
//  key_cache: [num_blocks, block_size, num_heads, packed_head_size]
//  value_cache: [num_blocks, block_size, num_heads, packed_head_size]
//  slot_mapping: [num_tokens] (maps token -> block_idx/offset)
//
// Logic:
//  Each thread block handles 1 token's HEAD (e.g. 128 elements).
//  Or parallelize over tokens and loop over heads?
//  Usually vLLM uses grid(num_tokens) and block(num_heads * dim / vec) or similar.
//  Given typical block size limit, we can't launch 32 * 128 = 4096 threads.
//  We'll launch grid(num_tokens * num_heads).
//  Each block handles ONE head of ONE token. BlockDim = 32 (warp).
//  A single warp can process 128 elements efficiently (4 iter).

template<typename T>
__global__ void reshape_and_cache_nvfp4_kernel(
    const T* __restrict__ key,
    const T* __restrict__ value,
    uint8_t* __restrict__ key_cache,
    uint8_t* __restrict__ value_cache,
    const int64_t* __restrict__ slot_mapping,
    int num_heads,
    int head_size,
    int block_size,
    int packed_head_size, // head_size/2 + head_size/16
    // Strides
    long k_stride_tok, long k_stride_h,
    long v_stride_tok, long v_stride_h,
    long cache_stride_b, long cache_stride_block, long cache_stride_h
) {
    // Grid: (num_tokens * num_heads)
    int linear_idx = blockIdx.x;
    int token_idx = linear_idx / num_heads;
    int head_idx = linear_idx % num_heads;
    
    int64_t slot = slot_mapping[token_idx];
    if (slot < 0) return;
    
    int block_idx = slot / block_size;
    int block_offset = slot % block_size;
    
    // Input pointers
    const T* src_k = key + (long)token_idx * k_stride_tok + (long)head_idx * k_stride_h;
    const T* src_v = value + (long)token_idx * v_stride_tok + (long)head_idx * v_stride_h;
    
    // Output pointers
    long dest_offset = (long)block_idx * cache_stride_b 
                     + (long)block_offset * cache_stride_block 
                     + (long)head_idx * cache_stride_h;
    
    uint8_t* out_k = key_cache + dest_offset;
    uint8_t* out_v = value_cache + dest_offset;

    // ======================================================================
    // CRITICAL: Use 16-element groups for NVFP4 (hardware requirement)
    // Hopper FP8 Tensor Cores expect a scale per 16 elements.
    // ======================================================================
    const int GROUP_SIZE = 16;
    int num_groups = head_size / GROUP_SIZE;
    
    // Each warp (32 threads) processes 2 groups of 16 elements per iteration.
    for (int g_base = 0; g_base < num_groups; g_base += 2) {
        int tid = threadIdx.x;  // 0-31 in warp
        int group_in_warp = tid / 16; // 0 or 1
        int g = g_base + group_in_warp;
        int tid_in_group = tid % 16; // 0-15
        
        float k_val = 0.0f;
        float v_val = 0.0f;
        
        int elem_idx = g * GROUP_SIZE + tid_in_group;
        bool active = (g < num_groups); // Handle cases where head_size might not be multi of 32
        
        if (active) {
            if constexpr (std::is_same_v<T, __half>) {
                k_val = __half2float(src_k[elem_idx]);
                v_val = __half2float(src_v[elem_idx]);
            } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
                k_val = __bfloat162float(src_k[elem_idx]);
                v_val = __bfloat162float(src_v[elem_idx]);
            } else {
                k_val = (float)src_k[elem_idx];
                v_val = (float)src_v[elem_idx];
            }
        }
        
        // Find max abs in the group (16 threads participate)
        float k_max = active ? fabsf(k_val) : 0.0f;
        float v_max = active ? fabsf(v_val) : 0.0f;
        
        // Sub-warp reduction for max (16 threads)
        #pragma unroll
        for (int offset = 8; offset > 0; offset /= 2) {
            k_max = fmaxf(k_max, __shfl_down_sync(0xFFFFFFFF, k_max, offset));
            v_max = fmaxf(v_max, __shfl_down_sync(0xFFFFFFFF, v_max, offset));
        }

        // ======================================================================
        // FOUR OVER SIX (4/6) SCALE SELECTION (from MIT paper)
        // 
        // Problem: Standard NVFP4 scales to M=6, causing large errors for values
        // between 66.6%-100% of the block maximum (can't represent 5.0 in FP4).
        //
        // Solution: Evaluate BOTH M=4 and M=6 scales, pick the one with lower
        // quantization error. For many blocks, M=4 gives better representation.
        //
        // E2M1 values for M=6: 0, 0.5, 1, 1.5, 2, 3, 4, 6
        // E2M1 values for M=4: 0, 0.33, 0.67, 1, 1.33, 2, 2.67, 4 (scaled)
        // ======================================================================
        
        // Broadcast k_max, v_max to all 16 threads in the sub-group group
        // group_in_warp * 16 is the root thread for each sub-group (0 or 16)
        k_max = __shfl_sync(0xFFFFFFFF, k_max, group_in_warp * 16);
        v_max = __shfl_sync(0xFFFFFFFF, v_max, group_in_warp * 16);
        
        // Compute scales for both M=4 and M=6
        float k_scale_6 = fmaxf(k_max / 6.0f, 1e-10f);
        float k_scale_4 = fmaxf(k_max / 4.0f, 1e-10f);
        float v_scale_6 = fmaxf(v_max / 6.0f, 1e-10f);
        float v_scale_4 = fmaxf(v_max / 4.0f, 1e-10f);
        
        // Round to power of 2 (exponential scale)
        float k_exp_6 = ceilf(log2f(k_scale_6));
        float k_exp_4 = ceilf(log2f(k_scale_4));
        float v_exp_6 = ceilf(log2f(v_scale_6));
        float v_exp_4 = ceilf(log2f(v_scale_4));
        
        k_scale_6 = exp2f(k_exp_6);
        k_scale_4 = exp2f(k_exp_4);
        v_scale_6 = exp2f(v_exp_6);
        v_scale_4 = exp2f(v_exp_4);
        
        // Quantize with both scales and compute L1 error
        uint8_t k_q_6 = quantize_e2m1_scalar(k_val, k_scale_6);
        uint8_t k_q_4 = quantize_e2m1_scalar(k_val, k_scale_4);
        uint8_t v_q_6 = quantize_e2m1_scalar(v_val, v_scale_6);
        uint8_t v_q_4 = quantize_e2m1_scalar(v_val, v_scale_4);
        
        // Dequantize to compute error (E2M1 lookup table)
        auto dequant_e2m1 = [](uint8_t q, float scale) -> float {
            const float lut[16] = {
                0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,  // positive
                -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f  // negative
            };
            return lut[q & 0x0F] * scale;
        };
        
        float k_err_6 = fabsf(k_val - dequant_e2m1(k_q_6, k_scale_6));
        float k_err_4 = fabsf(k_val - dequant_e2m1(k_q_4, k_scale_4));
        float v_err_6 = fabsf(v_val - dequant_e2m1(v_q_6, v_scale_6));
        float v_err_4 = fabsf(v_val - dequant_e2m1(v_q_4, v_scale_4));
        
        // Sub-warp reduction to sum errors (16 threads)
        #pragma unroll
        for (int offset = 8; offset > 0; offset /= 2) {
            k_err_6 += __shfl_down_sync(0xFFFFFFFF, k_err_6, offset);
            k_err_4 += __shfl_down_sync(0xFFFFFFFF, k_err_4, offset);
            v_err_6 += __shfl_down_sync(0xFFFFFFFF, v_err_6, offset);
            v_err_4 += __shfl_down_sync(0xFFFFFFFF, v_err_4, offset);
        }
        
        // Threads in sub-group decide which scale to use based on L1 error
        bool use_k_4 = __shfl_sync(0xFFFFFFFF, k_err_4 < k_err_6, group_in_warp * 16);
        bool use_v_4 = __shfl_sync(0xFFFFFFFF, v_err_4 < v_err_6, group_in_warp * 16);
        
        // Select the better quantization
        float k_scale = use_k_4 ? k_scale_4 : k_scale_6;
        float v_scale = use_v_4 ? v_scale_4 : v_scale_6;
        uint8_t k_q = use_k_4 ? k_q_4 : k_q_6;
        uint8_t v_q = use_v_4 ? v_q_4 : v_q_6;
        
        uint8_t k_scale_u8 = 127;
        uint8_t v_scale_u8 = 127;
        
        if (tid_in_group == 0 && active) {
            float k_exp = use_k_4 ? k_exp_4 : k_exp_6;
            float v_exp = use_v_4 ? v_exp_4 : v_exp_6;
            
            // Adjust bias for uint8 storage: exp + 127
            k_scale_u8 = (uint8_t)(fmaxf(0.0f, fminf(255.0f, k_exp + 127.0f)));
            v_scale_u8 = (uint8_t)(fmaxf(0.0f, fminf(255.0f, v_exp + 127.0f)));
            
            // Write scales at the end of the packed head
            int scale_offset = head_size / 2 + g;
            out_k[scale_offset] = k_scale_u8;
            out_v[scale_offset] = v_scale_u8;
        }
        
        
        // Pack pairs into bytes within the group
        unsigned mask = (group_in_warp == 0) ? 0x0000FFFF : 0xFFFF0000;
        uint8_t k_q_next = __shfl_down_sync(mask, k_q, 1);
        uint8_t v_q_next = __shfl_down_sync(mask, v_q, 1);
        
        if (tid_in_group % 2 == 0 && active) {
            uint8_t k_packed = (k_q & 0x0F) | ((k_q_next & 0x0F) << 4);
            uint8_t v_packed = (v_q & 0x0F) | ((v_q_next & 0x0F) << 4);
            
            // One byte per 2 elements: pack_off = g * 8 + (tid_in_group / 2)
            int pack_off = g * 8 + (tid_in_group / 2);
            out_k[pack_off] = k_packed;
            out_v[pack_off] = v_packed;
            
            #ifdef DEBUG_CUDA
            if (token_idx == 0 && head_idx == 0) {
                printf("DEBUG CUDA: tok=%d h=%d g=%d tid=%d val=%.4f exp=%.1f u8=%d p=0x%02x\n",
                       token_idx, head_idx, g, tid_in_group, k_val, use_k_4 ? k_exp_4 : k_exp_6, k_scale_u8, k_packed);
            }
            #endif
        }
        __syncwarp();
    }
}

void invoke_reshape_and_cache_nvfp4(
    const torch::Tensor& key,
    const torch::Tensor& value,
    torch::Tensor& key_cache,
    torch::Tensor& value_cache,
    const torch::Tensor& slot_mapping
) {
    int num_tokens = key.size(0);
    int num_heads = key.size(1);
    int head_size = key.size(2);
    int block_size = key_cache.size(1);
    int packed_head_size = key_cache.size(3);
    
    dim3 grid(num_tokens * num_heads);
    dim3 block(32); 
    
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    
    long k_s0 = key.stride(0); long k_s1 = key.stride(1);
    long v_s0 = value.stride(0); long v_s1 = value.stride(1);
    
    long c_sb = key_cache.stride(0); 
    long c_sblock = key_cache.stride(1); 
    long c_sh = key_cache.stride(2); 
    
    auto k_ptr = key.data_ptr();
    auto v_ptr = value.data_ptr();
    auto kc_ptr = key_cache.data_ptr<uint8_t>();
    auto vc_ptr = value_cache.data_ptr<uint8_t>();
    auto sm_ptr = slot_mapping.data_ptr<int64_t>();

    at::ScalarType dtype = key.scalar_type();
    
    if (dtype == at::ScalarType::Half) {
        reshape_and_cache_nvfp4_kernel<__half><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __half*>(k_ptr),
            reinterpret_cast<const __half*>(v_ptr),
            kc_ptr, vc_ptr, sm_ptr,
            num_heads, head_size, block_size, packed_head_size,
            k_s0, k_s1, v_s0, v_s1,
            c_sb, c_sblock, c_sh
        );
    } else if (dtype == at::ScalarType::BFloat16) {
        reshape_and_cache_nvfp4_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(k_ptr),
            reinterpret_cast<const __nv_bfloat16*>(v_ptr),
            kc_ptr, vc_ptr, sm_ptr,
            num_heads, head_size, block_size, packed_head_size,
            k_s0, k_s1, v_s0, v_s1,
            c_sb, c_sblock, c_sh
        );
    } else if (dtype == at::ScalarType::Float) {
        reshape_and_cache_nvfp4_kernel<float><<<grid, block, 0, stream>>>(
            reinterpret_cast<const float*>(k_ptr),
            reinterpret_cast<const float*>(v_ptr),
            kc_ptr, vc_ptr, sm_ptr,
            num_heads, head_size, block_size, packed_head_size,
            k_s0, k_s1, v_s0, v_s1,
            c_sb, c_sblock, c_sh
        );
    } else {
        return; 
    }
}

} // namespace vllm_nvfp4
