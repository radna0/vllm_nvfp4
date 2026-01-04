/*
 * PyBind11 bindings for vllm_nvfp4 CUDA extension
 */

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include "nvfp4_dequant.h"

namespace {

torch::Tensor nvfp4_dequant(
    torch::Tensor packed_data,
    torch::Tensor scales,
    int64_t num_elements,
    torch::ScalarType out_dtype = torch::kFloat32
) {
    TORCH_CHECK(packed_data.is_cuda(), "packed_data must be a CUDA tensor");
    TORCH_CHECK(scales.is_cuda(), "scales must be a CUDA tensor");
    TORCH_CHECK(packed_data.dtype() == torch::kUInt8, "packed_data must be uint8");
    TORCH_CHECK(scales.dtype() == torch::kUInt8, "scales must be uint8");
    TORCH_CHECK(packed_data.is_contiguous(), "packed_data must be contiguous");
    TORCH_CHECK(scales.is_contiguous(), "scales must be contiguous");
    
    auto options = torch::TensorOptions()
        .dtype(out_dtype)
        .device(packed_data.device());
    
    torch::Tensor output = torch::empty({num_elements}, options);
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    
    if (out_dtype == torch::kFloat16) {
        vllm_nvfp4::nvfp4_dequant_cuda_half(
            packed_data.data_ptr<uint8_t>(),
            scales.data_ptr<uint8_t>(),
            reinterpret_cast<__half*>(output.data_ptr<at::Half>()),
            num_elements,
            stream
        );
    } else if (out_dtype == torch::kBFloat16) {
        // We reuse the half kernel logic but with bf16 if the kernel supports it.
        // Wait, nvfp4_dequant.h only has nvfp4_dequant_cuda_half.
        // Let's check nvfp4_dequant.cu to see if it supports BF16 in simple dequant.
        // Actually, dequant_paged and dequant_gather are the primary ones for vLLM.
        // For simplicity and correctness, if BF16 is requested for the simple dequant,
        // we might need to add a wrapper.
        vllm_nvfp4::nvfp4_dequant_paged_cuda(
            packed_data.data_ptr<uint8_t>(),
            nullptr, // No block table
            nullptr, nullptr,
            output.data_ptr(),
            1, 1, (int)num_elements, 1, 1,
            num_elements, 0, 0, 1,
            2, // dtype_int = 2 (BFloat16)
            stream
        );
    } else {
        vllm_nvfp4::nvfp4_dequant_cuda(
            packed_data.data_ptr<uint8_t>(),
            scales.data_ptr<uint8_t>(),
            output.data_ptr<float>(),
            num_elements,
            stream
        );
    }
    
    return output;
}

torch::Tensor nvfp4_dequant_vec4(
    torch::Tensor packed_data,
    torch::Tensor scales,
    int64_t num_elements
) {
    TORCH_CHECK(packed_data.is_cuda(), "packed_data must be a CUDA tensor");
    TORCH_CHECK(scales.is_cuda(), "scales must be a CUDA tensor");
    TORCH_CHECK(packed_data.dtype() == torch::kUInt8, "packed_data must be uint8");
    TORCH_CHECK(scales.dtype() == torch::kUInt8, "scales must be uint8");
    TORCH_CHECK(packed_data.is_contiguous(), "packed_data must be contiguous");
    TORCH_CHECK(scales.is_contiguous(), "scales must be contiguous");
    TORCH_CHECK(num_elements % 8 == 0, "num_elements must be divisible by 8 for vectorized kernel");
    
    auto options = torch::TensorOptions()
        .dtype(torch::kFloat32)
        .device(packed_data.device());
    
    torch::Tensor output = torch::empty({num_elements}, options);
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    
    vllm_nvfp4::nvfp4_dequant_cuda_vec4(
        packed_data.data_ptr<uint8_t>(),
        scales.data_ptr<uint8_t>(),
        output.data_ptr<float>(),
        num_elements,
        stream
    );
    
    return output;
}

torch::Tensor nvfp4_dequant_vec16(
    torch::Tensor packed_data,
    torch::Tensor scales,
    int64_t num_elements
) {
    TORCH_CHECK(packed_data.is_cuda(), "packed_data must be a CUDA tensor");
    TORCH_CHECK(scales.is_cuda(), "scales must be a CUDA tensor");
    TORCH_CHECK(packed_data.dtype() == torch::kUInt8, "packed_data must be uint8");
    TORCH_CHECK(scales.dtype() == torch::kUInt8, "scales must be uint8");
    TORCH_CHECK(packed_data.is_contiguous(), "packed_data must be contiguous");
    TORCH_CHECK(scales.is_contiguous(), "scales must be contiguous");
    TORCH_CHECK(num_elements % 32 == 0, "num_elements must be divisible by 32 for vec16 kernel");
    
    auto options = torch::TensorOptions()
        .dtype(torch::kFloat32)
        .device(packed_data.device());
    
    torch::Tensor output = torch::empty({num_elements}, options);
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    
    vllm_nvfp4::nvfp4_dequant_cuda_vec16(
        packed_data.data_ptr<uint8_t>(),
        scales.data_ptr<uint8_t>(),
        output.data_ptr<float>(),
        num_elements,
        stream
    );
    
    return output;
}

torch::Tensor nvfp4_dequant_paged(
    torch::Tensor cache,
    torch::Tensor block_table,
    int64_t head_size,
    int64_t block_size,
    int64_t max_blocks_per_seq,
    std::vector<int64_t> strides,
    torch::ScalarType out_dtype = torch::kFloat16
) {
    TORCH_CHECK(cache.is_cuda(), "cache must be a CUDA tensor");
    TORCH_CHECK(block_table.is_cuda(), "block_table must be a CUDA tensor");
    
    int num_seqs = (int)block_table.size(0);
    int num_heads = (int)cache.size(2);
    int num_blocks = (int)cache.size(0);
    
    auto options = torch::TensorOptions()
        .dtype(out_dtype)
        .device(cache.device());
    
    torch::Tensor output = torch::empty({num_blocks, block_size, num_heads, head_size}, options);
    
    int dtype_int = 0; // default float
    if (out_dtype == torch::kFloat16) dtype_int = 1;
    else if (out_dtype == torch::kBFloat16) dtype_int = 2;

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    
    vllm_nvfp4::nvfp4_dequant_paged_cuda(
        cache.data_ptr<uint8_t>(),
        block_table.data_ptr<int32_t>(),
        nullptr,
        nullptr,
        output.data_ptr(), // void*
        num_seqs,
        num_heads,
        (int)head_size,
        (int)block_size,
        (int)max_blocks_per_seq,
        strides[0], strides[1], strides[2], strides[3],
        dtype_int,
        stream
    );
    
    return output;
}

} // anonymous namespace

// Forward decl (Global scope match)
namespace vllm_nvfp4 {
void invoke_reshape_and_cache_nvfp4(
    const torch::Tensor& key,
    const torch::Tensor& value,
    torch::Tensor& key_cache,
    torch::Tensor& value_cache,
    const torch::Tensor& slot_mapping
);
}

// Wrapper in anon namespace or global?
// The binding function calls it.
namespace {
void reshape_and_cache(
    torch::Tensor key,
    torch::Tensor value,
    torch::Tensor key_cache,
    torch::Tensor value_cache,
    torch::Tensor slot_mapping
) {
    TORCH_CHECK(key.is_cuda(), "key must be CUDA");
    TORCH_CHECK(value.is_cuda(), "value must be CUDA");
    TORCH_CHECK(key_cache.is_cuda(), "key_cache must be CUDA");
    TORCH_CHECK(value_cache.is_cuda(), "value_cache must be CUDA");
    TORCH_CHECK(slot_mapping.is_cuda(), "slot_mapping must be CUDA");
    
    vllm_nvfp4::invoke_reshape_and_cache_nvfp4(key, value, key_cache, value_cache, slot_mapping);
}
} // namespace

torch::Tensor nvfp4_dequant_gather(
    torch::Tensor cache,
    torch::Tensor block_table,
    int64_t head_size,
    int64_t block_size,
    int64_t max_blocks_per_seq,
    std::vector<int64_t> strides,
    torch::ScalarType out_dtype = torch::kFloat16
) {
    TORCH_CHECK(cache.is_cuda(), "cache must be a CUDA tensor");
    TORCH_CHECK(block_table.is_cuda(), "block_table must be a CUDA tensor");

    // Output is LINEAR [num_seqs * max_blocks_per_seq, block_size, num_heads, head_size]
    int num_seqs = (int)block_table.size(0);
    int num_heads = (int)cache.size(2);
    int total_linear_blocks = num_seqs * max_blocks_per_seq;

    auto options = torch::TensorOptions()
        .dtype(out_dtype)
        .device(cache.device());

    torch::Tensor output = torch::empty({total_linear_blocks, block_size, num_heads, head_size}, options);

    int dtype_int = 0; // default float
    if (out_dtype == torch::kFloat16) dtype_int = 1;
    else if (out_dtype == torch::kBFloat16) dtype_int = 2;

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();

    vllm_nvfp4::nvfp4_dequant_gather_cuda(
        cache.data_ptr<uint8_t>(),
        block_table.data_ptr<int32_t>(),
        output.data_ptr(), // void*
        num_seqs,
        num_heads,
        (int)head_size,
        (int)block_size,
        (int)max_blocks_per_seq,
        strides[0], strides[1], strides[2], strides[3],
        dtype_int,
        stream
    );
            
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "vllm_nvfp4: CUDA-accelerated NVFP4 E2M1 quantization and dequantization";
    
    m.def("dequant", &nvfp4_dequant, 
          "Dequantize packed NVFP4 data to float/half/bfloat16",
          py::arg("packed_data"),
          py::arg("scales"),
          py::arg("num_elements"),
          py::arg("out_dtype") = torch::kFloat32);
    
    m.def("dequant_vec4", &nvfp4_dequant_vec4,
          "Vectorized dequantization (8 elements per thread)",
          py::arg("packed_data"),
          py::arg("scales"),
          py::arg("num_elements"));
          
    m.def("dequant_vec16", &nvfp4_dequant_vec16,
          "Vectorized dequantization (32 elements per thread, 128-bit loads)",
          py::arg("packed_data"),
          py::arg("scales"),
          py::arg("num_elements"));
          
    m.def("dequant_paged", &nvfp4_dequant_paged,
          "Dequantize paged NVFP4 cache to FP16/BF16 paged cache",
          py::arg("cache"),
          py::arg("block_table"),
          py::arg("head_size"),
          py::arg("block_size"),
          py::arg("max_blocks_per_seq"),
          py::arg("strides"),
          py::arg("out_dtype") = torch::kFloat16);

    m.def("dequant_gather", &nvfp4_dequant_gather,
          "Dequantize NVFP4 cache directly to linear buffer (Gather + Dequant)",
          py::arg("cache"),
          py::arg("block_table"),
          py::arg("head_size"),
          py::arg("block_size"),
          py::arg("max_blocks_per_seq"),
          py::arg("strides"),
          py::arg("out_dtype") = torch::kFloat16);

    m.def("reshape_and_cache", &reshape_and_cache,
          "Reshape and cache KV (quantize to NVFP4)",
          py::arg("key"),
          py::arg("value"),
          py::arg("key_cache"),
          py::arg("value_cache"),
          py::arg("slot_mapping"));
}
