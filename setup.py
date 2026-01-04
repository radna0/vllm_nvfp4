from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="vllm_nvfp4",
    version="0.1.0",
    description="CUDA-accelerated NVFP4 dequantization for vLLM",
    ext_modules=[
        CUDAExtension(
            name="vllm_nvfp4._C",
            sources=[
                "csrc/nvfp4_dequant.cu",
                "csrc/nvfp4_quant.cu",
                "csrc/bindings.cpp",
            ],
            extra_compile_args={
                "cxx": ["-O3"],
                "nvcc": [
                    "-O3",
                    "-gencode",
                    "arch=compute_90,code=sm_90",
                    "-gencode",
                    "arch=compute_90a,code=sm_90a",
                    "--use_fast_math",
                ],
            },
        ),
    ],
    cmdclass={"build_ext": BuildExtension},
    packages=["vllm_nvfp4"],
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.0.0",
    ],
)
