/*
 * NVFP4 E2M1 Dequantization CUDA Implementation
 * 
 * Based on TensorRT-LLM's CUTLASS NumericArrayConverter approach.
 * This software implementation works on SM90 (H100) since hardware
 * cvt.rn.f16x2.e2m1x2 instruction requires SM100 (Blackwell).
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <type_traits>
#include "nvfp4_dequant.h"

namespace vllm_nvfp4 {

// E2M1 magnitude lookup table (IEEE 754 compliant)
__constant__ float E2M1_LUT[8] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f
};

// Dequantize a single E2M1 nibble to float
__device__ __forceinline__ float e2m1_to_float(uint8_t nibble) {
    float mag = E2M1_LUT[nibble & 0x7];
    return (nibble & 0x8) ? -mag : mag;
}

// Dequantize 8 E2M1 values (packed in uint32_t) to float array
__device__ __forceinline__ void e2m1x8_to_float8(uint32_t packed, float* out) {
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        uint8_t nibble = (packed >> (i * 4)) & 0xF;
        out[i] = e2m1_to_float(nibble);
    }
}

// Helper to convert uint8 scale to float scale factor
__device__ __forceinline__ float get_scale_factor(uint8_t scale_u8) {
    return exp2f((float)scale_u8 - 127.0f);
}


// Scalar Kernel
__global__ void nvfp4_dequant_kernel(
    const uint8_t* __restrict__ packed_data,
    const uint8_t* __restrict__ scales,
    float* __restrict__ output,
    int num_bytes
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_bytes) return;
    
    uint8_t packed = packed_data[idx];
    float scale = get_scale_factor(scales[idx / 8]);
    
    float val0 = e2m1_to_float(packed & 0xF) * scale;
    float val1 = e2m1_to_float(packed >> 4) * scale;
    
    output[idx * 2] = val0;
    output[idx * 2 + 1] = val1;
}

// Vectorized Kernel (4 bytes = 8 elements per thread)
__global__ void nvfp4_dequant_kernel_vec4(
    const uint32_t* __restrict__ packed_data,
    const uint8_t* __restrict__ scales,
    float4* __restrict__ output,
    int num_uint32s
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_uint32s) return;
    
    uint32_t packed = packed_data[idx];
    float scale = get_scale_factor(scales[idx / 2]);
    
    float vals[8];
    e2m1x8_to_float8(packed, vals);
    
    #pragma unroll
    for (int i = 0; i < 8; i++) vals[i] *= scale;
    
    output[idx * 2] = make_float4(vals[0], vals[1], vals[2], vals[3]);
    output[idx * 2 + 1] = make_float4(vals[4], vals[5], vals[6], vals[7]);
}

// Vectorized Kernel (16 bytes = 32 elements per thread)
// Loads uint4 (16 bytes), Writes 8x float4 (128 bytes)
__global__ void nvfp4_dequant_kernel_vec16(
    const uint4* __restrict__ packed_data,
    const uint8_t* __restrict__ scales,
    float4* __restrict__ output,
    int num_uint4s
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_uint4s) return;
    
    uint4 packed_vec = packed_data[idx];
    uint32_t p[4] = {packed_vec.x, packed_vec.y, packed_vec.z, packed_vec.w};
    
    // Each uint4 corresponds to 32 elements (16 bytes).
    // Scales: 1 per 16 elements. So 2 scales per thread.
    // p[0], p[1] share scale 0.
    // p[2], p[3] share scale 1.
    
    // Scale index: each thread handles 2 blocks of 16.
    // input offset in bytes: idx * 16.
    // scale index: (idx * 16) / 8 = idx * 2.
    int scale_base = idx * 2;
    float scale0 = get_scale_factor(scales[scale_base]);
    float scale1 = get_scale_factor(scales[scale_base + 1]);
    
    float vals[32];
    
    // Process first 16 elements (p[0], p[1]) with scale0
    float tmp[8];
    e2m1x8_to_float8(p[0], tmp);
    #pragma unroll
    for(int i=0; i<8; i++) vals[i] = tmp[i] * scale0;
    
    e2m1x8_to_float8(p[1], tmp);
    #pragma unroll
    for(int i=0; i<8; i++) vals[i+8] = tmp[i] * scale0;

    // Process next 16 elements (p[2], p[3]) with scale1
    e2m1x8_to_float8(p[2], tmp);
    #pragma unroll
    for(int i=0; i<8; i++) vals[i+16] = tmp[i] * scale1;
    
    e2m1x8_to_float8(p[3], tmp);
    #pragma unroll
    for(int i=0; i<8; i++) vals[i+24] = tmp[i] * scale1;
    
    // Store 32 floats as 8 float4s
    int out_base = idx * 8;
    #pragma unroll
    for(int v=0; v<8; v++) {
        output[out_base + v] = make_float4(
            vals[v*4], vals[v*4+1], vals[v*4+2], vals[v*4+3]
        );
    }
}

// Half variant
__global__ void nvfp4_dequant_kernel_half(
    const uint8_t* __restrict__ packed_data,
    const uint8_t* __restrict__ scales,
    __half* __restrict__ output,
    int num_bytes
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_bytes) return;
    
    uint8_t packed = packed_data[idx];
    float scale = get_scale_factor(scales[idx / 8]);
    
    float v0 = e2m1_to_float(packed & 0xF) * scale;
    float v1 = e2m1_to_float(packed >> 4) * scale;
    
    output[idx * 2] = __float2half(v0);
    output[idx * 2 + 1] = __float2half(v1);
}

// Wrappers
void nvfp4_dequant_cuda(const uint8_t* pd, const uint8_t* s, float* out, int num, cudaStream_t stream) {
    int nb = num / 2;
    int bs = 256;
    int grid = (nb + bs - 1) / bs;
    nvfp4_dequant_kernel<<<grid, bs, 0, stream>>>(pd, s, out, nb);
}

void nvfp4_dequant_cuda_vec4(const uint8_t* pd, const uint8_t* s, float* out, int num, cudaStream_t stream) {
    int n32 = num / 8;
    int bs = 256;
    int grid = (n32 + bs - 1) / bs;
    nvfp4_dequant_kernel_vec4<<<grid, bs, 0, stream>>>(
        (const uint32_t*)pd, s, (float4*)out, n32
    );
}

void nvfp4_dequant_cuda_vec16(const uint8_t* pd, const uint8_t* s, float* out, int num, cudaStream_t stream) {
    int n_uint4 = num / 32;
    int bs = 128; // Larger vector means higher register usage, be conservative or tune
    int grid = (n_uint4 + bs - 1) / bs;
    nvfp4_dequant_kernel_vec16<<<grid, bs, 0, stream>>>(
        (const uint4*)pd, s, (float4*)out, n_uint4
    );
}

void nvfp4_dequant_cuda_half(const uint8_t* pd, const uint8_t* s, __half* out, int num, cudaStream_t stream) {
    int nb = num / 2;
    int bs = 256;
    int grid = (nb + bs - 1) / bs;
    nvfp4_dequant_kernel_half<<<grid, bs, 0, stream>>>(pd, s, out, nb);
}

// Paged-to-Paged Dequantization Kernel (Physical -> Physical)
// Optimized for memory coalescing
// Grid: (num_blocks_linear, num_heads)
// Block: (32, 16) -> x: packed_dim chunk, y: token_in_block
// Each thread handles 2 packed bytes (4 elements)
template <typename T>
__global__ void nvfp4_dequant_paged_kernel(
    const uint8_t* __restrict__ cache_in,
    T* __restrict__ cache_out,
    const int32_t* __restrict__ block_table,
    int num_seqs,
    int num_heads,
    int head_size,
    int block_size,
    int max_blocks_per_seq,
    long stride_b_in, long stride_t_in, long stride_h_in, long stride_d_in,
    long stride_b_out, long stride_t_out, long stride_h_out, long stride_d_out
) {
    int table_idx = blockIdx.x;
    int head_idx = blockIdx.y;
    int token_in_block = threadIdx.y;
    int chunk_idx = threadIdx.x; // 0..31

    int physical_block_idx = block_table[table_idx];
    if (physical_block_idx < 0) return; 

    // Constants
    // head_size = 128 elements
    // packed_data = 64 bytes
    // blockDim.x = 32. Each thread needs to read 2 bytes.
    int packed_bytes_per_head = head_size / 2;
    int bytes_per_thread = packed_bytes_per_head / blockDim.x; // 64 / 32 = 2

    // Base offsets
    long base_in = (long)physical_block_idx * stride_b_in + (long)token_in_block * stride_t_in + (long)head_idx * stride_h_in;
    long base_out = (long)physical_block_idx * stride_b_out + (long)token_in_block * stride_t_out + (long)head_idx * stride_h_out;

    // chunk_idx 0 (bytes 0,1) -> el 0..3. Scale 0.
    // chunk_idx 1 (bytes 2,3) -> el 4..7. Scale 0.
    // chunk_idx 2 (bytes 4,5) -> el 8..11. Scale 0.
    // chunk_idx 3 (bytes 6,7) -> el 12..15. Scale 0.
    // Scale index = (byte_idx * 2) / 16 = byte_idx / 8.
    
    // We process 2 bytes: byte_offset and byte_offset+1
    int byte_offset = chunk_idx * 2;
    if (byte_offset >= packed_bytes_per_head) return;
    
    // Load scale for this group of 16 elements
    // byte_offset / 8 gives scale index (0..7)
    int scale_idx = byte_offset / 8;
    uint8_t scale_u8 = cache_in[base_in + (long)(packed_bytes_per_head + scale_idx) * stride_d_in];
    float scale = exp2f((float)scale_u8 - 127.0f);
    
    // Unroll 2 bytes
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        int bo = byte_offset + i;
        uint8_t packed = cache_in[base_in + (long)bo * stride_d_in];
        
        float v0 = e2m1_to_float(packed & 0xF) * scale;
        float v1 = e2m1_to_float(packed >> 4) * scale;
        
        long out_idx = (long)bo * 2;
        
        if constexpr (std::is_same_v<T, float>) {
            cache_out[base_out + (out_idx)*stride_d_out] = v0;
            cache_out[base_out + (out_idx + 1)*stride_d_out] = v1;
        } else if constexpr (std::is_same_v<T, __half>) {
            cache_out[base_out + (out_idx)*stride_d_out] = __float2half(v0);
            cache_out[base_out + (out_idx + 1)*stride_d_out] = __float2half(v1);
        } else {
            // Must be __nv_bfloat16
            cache_out[base_out + (out_idx)*stride_d_out] = __float2bfloat16(v0);
            cache_out[base_out + (out_idx + 1)*stride_d_out] = __float2bfloat16(v1);
        }
    }
}


// Actual dispatchers will be added at the end of the file.

// Paged-to-Linear Dequantization Kernel (Gather + Dequant)
// Writes to table_idx (linear) instead of physical_block_idx
template <typename T>
__global__ void nvfp4_dequant_gather_kernel(
    const uint8_t* __restrict__ cache_in,
    T* __restrict__ cache_out,
    const int32_t* __restrict__ block_table,
    int num_seqs,
    int num_heads,
    int head_size,
    int block_size,
    int max_blocks_per_seq,
    long stride_b_in, long stride_t_in, long stride_h_in, long stride_d_in,
    long stride_b_out, long stride_t_out, long stride_h_out, long stride_d_out
) {
    int table_idx = blockIdx.x;
    int head_idx = blockIdx.y;
    int token_in_block = threadIdx.y;
    int chunk_idx = threadIdx.x; // 0..31

    int physical_block_idx = block_table[table_idx];
    if (physical_block_idx < 0) return; 

    // Constants
    int packed_bytes_per_head = head_size / 2;
    // int bytes_per_thread = packed_bytes_per_head / blockDim.x; // 64 / 32 = 2

    // Base offsets
    // Input: Read from physical location
    long base_in = (long)physical_block_idx * stride_b_in + (long)token_in_block * stride_t_in + (long)head_idx * stride_h_in;
    
    // Output: Write to LINEAR location based on table_idx (Gather)
    long base_out = (long)table_idx * stride_b_out + (long)token_in_block * stride_t_out + (long)head_idx * stride_h_out;

    // We process 2 bytes: byte_offset and byte_offset+1
    int byte_offset = chunk_idx * 2;
    if (byte_offset >= packed_bytes_per_head) return;
    
    // Load scale for this group of 16 elements
    int scale_idx = byte_offset / 8;
    uint8_t scale_u8 = cache_in[base_in + (long)(packed_bytes_per_head + scale_idx) * stride_d_in];
    float scale = exp2f((float)scale_u8 - 127.0f);
    
    // Unroll 2 bytes
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        int bo = byte_offset + i;
        uint8_t packed = cache_in[base_in + (long)bo * stride_d_in];
        
        float v0 = e2m1_to_float(packed & 0xF) * scale;
        float v1 = e2m1_to_float(packed >> 4) * scale;
        
        long out_idx = (long)bo * 2;
        
        if constexpr (std::is_same_v<T, float>) {
            cache_out[base_out + (out_idx)*stride_d_out] = v0;
            cache_out[base_out + (out_idx + 1)*stride_d_out] = v1;
        } else if constexpr (std::is_same_v<T, __half>) {
            cache_out[base_out + (out_idx)*stride_d_out] = __float2half(v0);
            cache_out[base_out + (out_idx + 1)*stride_d_out] = __float2half(v1);
        } else {
            // Must be __nv_bfloat16
            cache_out[base_out + (out_idx)*stride_d_out] = __float2bfloat16(v0);
            cache_out[base_out + (out_idx + 1)*stride_d_out] = __float2bfloat16(v1);
        }
    }
}


// New unified wrappers with dtype support
void nvfp4_dequant_paged_cuda(
    const uint8_t* cache_in,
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
    int dtype, // 0: float, 1: float16, 2: bfloat16
    cudaStream_t stream
) {
    long s_d_out = 1;
    long s_h_out = head_size;
    long s_t_out = num_heads * head_size;
    long s_b_out = block_size * num_heads * head_size;

    dim3 grid(num_seqs * max_blocks_per_seq, num_heads);
    dim3 block(32, 16); 

    if (dtype == 1) {
        nvfp4_dequant_paged_kernel<__half><<<grid, block, 0, stream>>>(
            cache_in, (__half*)output, block_table,
            num_seqs, num_heads, head_size, block_size, max_blocks_per_seq,
            stride_b, stride_t, stride_h, stride_d,
            s_b_out, s_t_out, s_h_out, s_d_out
        );
    } else if (dtype == 2) {
        nvfp4_dequant_paged_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
            cache_in, (__nv_bfloat16*)output, block_table,
            num_seqs, num_heads, head_size, block_size, max_blocks_per_seq,
            stride_b, stride_t, stride_h, stride_d,
            s_b_out, s_t_out, s_h_out, s_d_out
        );
    } else {
        nvfp4_dequant_paged_kernel<float><<<grid, block, 0, stream>>>(
            cache_in, (float*)output, block_table,
            num_seqs, num_heads, head_size, block_size, max_blocks_per_seq,
            stride_b, stride_t, stride_h, stride_d,
            s_b_out, s_t_out, s_h_out, s_d_out
        );
    }
}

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
    int dtype, // 0: float, 1: float16, 2: bfloat16
    cudaStream_t stream
) {
    long s_d_out = 1;
    long s_h_out = head_size;
    long s_t_out = num_heads * head_size;
    long s_b_out = block_size * num_heads * head_size;

    dim3 grid(num_seqs * max_blocks_per_seq, num_heads);
    dim3 block(32, 16); 

    if (dtype == 1) {
        nvfp4_dequant_gather_kernel<__half><<<grid, block, 0, stream>>>(
            cache_in, (__half*)output, block_table,
            num_seqs, num_heads, head_size, block_size, max_blocks_per_seq,
            stride_b, stride_t, stride_h, stride_d,
            s_b_out, s_t_out, s_h_out, s_d_out
        );
    } else if (dtype == 2) {
        nvfp4_dequant_gather_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
            cache_in, (__nv_bfloat16*)output, block_table,
            num_seqs, num_heads, head_size, block_size, max_blocks_per_seq,
            stride_b, stride_t, stride_h, stride_d,
            s_b_out, s_t_out, s_h_out, s_d_out
        );
    } else {
        nvfp4_dequant_gather_kernel<float><<<grid, block, 0, stream>>>(
            cache_in, (float*)output, block_table,
            num_seqs, num_heads, head_size, block_size, max_blocks_per_seq,
            stride_b, stride_t, stride_h, stride_d,
            s_b_out, s_t_out, s_h_out, s_d_out
        );
    }
}

} // namespace vllm_nvfp4
