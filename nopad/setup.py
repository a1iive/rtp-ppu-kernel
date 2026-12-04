"""Build the isolated optional Sail INT8 no-pad provider."""

import os
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension


root = Path(__file__).resolve().parent
sdk = Path(os.environ["PPU_SDK"]).resolve()
headers = root / "third-party/actlize_v1.0.0"
include_dirs = [
    sdk / "targets/x86_64-linux/include",
    sdk / "include",
    sdk / "include/cccl",
    sdk / "CUDA_SDK/include",
    root / "deep_gemm/include",
    headers,
    headers / "include",
    headers / "tools",
    headers / "include/cute",
    root / "third-party/fmt/include",
]
library_dirs = [sdk / "lib", sdk / "lib64", sdk / "lib64/stubs"]

setup(
    name="rtp-ppu-int8-nopad",
    version="0.1.0+ppu22.torch211.b6f7505",
    description="Isolated T-HEAD PPU INT8 no-pad GEMM provider",
    license="MIT",
    license_files=["licenses/*.txt"],
    packages=["rtp_ppu_int8_nopad"],
    package_data={"rtp_ppu_int8_nopad": ["include/**/*"]},
    python_requires=">=3.12,<3.13",
    install_requires=["torch==2.11.0"],
    ext_modules=[
        CppExtension(
            "rtp_ppu_int8_nopad._native",
            ["csrc/nopad_provider.cpp"],
            include_dirs=[str(path) for path in include_dirs if path.is_dir()],
            library_dirs=[str(path) for path in library_dirs if path.is_dir()],
            libraries=["hggc", "hggcrt1", "hgrtc", "acblasLt"],
            extra_compile_args=[
                "-O3", "-std=c++17", "-DUSE_HGGC", "-DDG_HGGC_SUPPORT_PCH=1",
                "-fvisibility=hidden", "-fno-gnu-unique",
            ],
            extra_link_args=[f"-Wl,--version-script={root / 'csrc/exports.map'}"],
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
