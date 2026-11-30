"""Build the fa2 PyTorch extension:  uv pip install --no-build-isolation -e python   (or: make ext)

The kernel source is kernels/fa2.cuh; csrc/ only adds tile dispatch and the binding.
Set TORCH_CUDA_ARCH_LIST to target other GPUs (default 8.6, the RTX 30 series); mma.sync needs sm_80 or newer.
"""
import os
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

HERE = Path(__file__).parent
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.6")

setup(
    name="fa2",
    version="1.0.0",
    description="FlashAttention-2 forward on tensor cores (mma.sync), from scratch",
    packages=["fa2"],
    ext_modules=[
        CUDAExtension(
            name="fa2._C",
            sources=["csrc/fa2.cpp"] + sorted(str(p.relative_to(HERE)) for p in (HERE / "csrc").glob("fa2_d*.cu")),
            include_dirs=[str(HERE.parent / "kernels")],
            extra_compile_args={"cxx": ["-O3", "-std=c++17"],
                                "nvcc": ["-O3", "-std=c++17", "-lineinfo"]},
        )
    ],
    cmdclass={"build_ext": BuildExtension.with_options(use_ninja=True)},
)
