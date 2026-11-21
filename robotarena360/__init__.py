"""RobotArena360: VLA policy evaluation in interactable Gaussian-splat digital twins."""

import os
import sys

# gsplat JIT-builds its CUDA extension on first use through ``torch.utils.cpp_extension``, which
# imports setuptools. On Python < 3.12 that import happens after Eden/Genesis are loaded, and
# setuptools' ``_distutils_hack`` then asserts because the stdlib ``distutils`` already won. Telling
# setuptools to use the stdlib copy up front avoids the assertion; it must be set before the first
# ``import setuptools`` in the process, and this package is imported before ``eden`` everywhere.
# Python 3.12 removed the stdlib ``distutils``: there setuptools' own copy is the only one, and
# ``stdlib`` would make ``import setuptools`` fail with "No module named 'distutils'".
if sys.version_info < (3, 12):
    os.environ.setdefault("SETUPTOOLS_USE_DISTUTILS", "stdlib")

__version__ = "0.1.0"
