"""RobotArena360: VLA policy evaluation in interactable Gaussian-splat digital twins."""

import os

# gsplat JIT-builds its CUDA extension on first use through ``torch.utils.cpp_extension``, which
# imports setuptools. In this environment that import happens after Eden/Genesis are loaded, and
# setuptools' ``_distutils_hack`` then asserts because the stdlib ``distutils`` already won. Telling
# setuptools to use the stdlib copy up front avoids the assertion; it must be set before the first
# ``import setuptools`` in the process, and this package is imported before ``eden`` everywhere.
os.environ.setdefault("SETUPTOOLS_USE_DISTUTILS", "stdlib")

__version__ = "0.1.0"
