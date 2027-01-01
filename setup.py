"""Builds the C++ core, ashmath._native. Everything else is in pyproject.toml.

The core is optional: without a C++ compiler, ashmath installs as pure Python.
"""

import sys
import sysconfig
from glob import glob

from setuptools import Extension, setup

windows = sys.platform == "win32"
one_build_for_all = not sysconfig.get_config_var("Py_GIL_DISABLED")

setup(
    ext_modules=[
        Extension(
            "ashmath._native",
            sources=sorted(glob("cpp/*.cpp")),
            depends=sorted(glob("cpp/*.hpp")),
            extra_compile_args=["/std:c++17", "/O2", "/W3"] if windows
            else ["-std=c++17", "-O3", "-ffp-contract=off", "-Wall", "-Wextra", "-fvisibility=hidden", "-pthread"],
            extra_link_args=[] if windows else ["-pthread"],
            py_limited_api=one_build_for_all,
            optional=True,
        )
    ],
    options={"bdist_wheel": {"py_limited_api": "cp38"}} if one_build_for_all else {},
)
