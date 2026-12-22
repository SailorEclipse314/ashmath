"""Builds the C++ core, ashmath._native. Everything else is in pyproject.toml.

The core is optional: without a C++ compiler, ashmath installs as pure Python.
"""

import sys
import sysconfig

from setuptools import Extension, setup

windows = sys.platform == "win32"
one_build_for_all = not sysconfig.get_config_var("Py_GIL_DISABLED")

setup(
    ext_modules=[
        Extension(
            "ashmath._native",
            sources=["cpp/python.cpp", "cpp/python_bigint.cpp", "cpp/python_number.cpp",
                     "cpp/python_formula.cpp", "cpp/formula.cpp", "cpp/quadrature.cpp",
                     "cpp/functions.cpp", "cpp/fixed.cpp", "cpp/small.cpp", "cpp/number.cpp", "cpp/bigint.cpp",
                     "cpp/multiply.cpp", "cpp/ntt.cpp"],
            depends=["cpp/python.hpp", "cpp/formula.hpp", "cpp/functions.hpp", "cpp/fixed.hpp", "cpp/number.hpp",
                     "cpp/bigint.hpp", "cpp/multiply.hpp",
                     "cpp/limb.hpp"],
            extra_compile_args=["/std:c++17", "/O2", "/W3"] if windows
            else ["-std=c++17", "-O3", "-Wall", "-Wextra", "-fvisibility=hidden"],
            py_limited_api=one_build_for_all,
            optional=True,
        )
    ],
    options={"bdist_wheel": {"py_limited_api": "cp38"}} if one_build_for_all else {},
)
