"""Build the optional Ore Siege object/Numba bridge (Linux/GCC or Clang)."""
from Cython.Build import cythonize
from setuptools import Extension, setup

setup(
    name="ore-siege-bridge",
    ext_modules=cythonize([
        Extension("reel_siege_bridge", ["reel_siege_bridge.pyx"],
                  extra_compile_args=["-O3", "-fno-fast-math", "-ffp-contract=off"])
    ], build_dir="build/cython", compiler_directives={"language_level": 3}),
)
