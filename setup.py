# Modified in this fork to support an optional native CPU extension.
import os

from setuptools import find_packages, setup

extensions = []
commands = {}
if os.getenv("PIXELPRUNE_BUILD_NATIVE") == "1":
    from torch.utils.cpp_extension import BuildExtension, CppExtension

    commands["build_ext"] = BuildExtension.with_options(use_ninja=False)

    extensions.append(
        CppExtension(
            "pixelprune._packed",
            ["pixelprune/packed.cpp"],
            extra_compile_args=["/O2"] if os.name == "nt" else ["-O3", "-g0"],
        )
    )

setup(
    name="pixelprune",
    version="1.2.0.dev1",
    ext_modules=extensions,
    cmdclass=commands,
    description="PixelPrune: Pixel-Level Adaptive Visual Token Reduction via Predictive Coding",
    author="Nan Wang",
    license="Apache-2.0",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "numpy",
    ],
    entry_points={
        "vllm.general_plugins": [
            "pixelprune = pixelprune.patches.vllm_bootstrap:maybe_apply_patches",
        ],
    },
)
