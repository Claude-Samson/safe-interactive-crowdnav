"""Build script for native C++17 Bilevel Interactive MPC shared library."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

CPP_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_FILE = os.path.join(CPP_DIR, "bilevel_orca_c_api.cpp")
LIB_FILE = os.path.join(CPP_DIR, "lib_sicnav_bilevel.so")


def build_shared_lib(force: bool = False) -> str:
    """Compile `lib_sicnav_bilevel.so` with g++/clang++ (-O3 -march=native -std=c++17)."""
    headers = [
        os.path.join(CPP_DIR, "dual_active_set_qp.hpp"),
        os.path.join(CPP_DIR, "bilevel_orca_kernel.hpp"),
        os.path.join(CPP_DIR, "truck_bilevel_sqp.hpp"),
        os.path.join(CPP_DIR, "sparse_riccati_ocp.hpp"),
        SRC_FILE,
    ]
    if not force and os.path.exists(LIB_FILE):
        lib_mtime = os.path.getmtime(LIB_FILE)
        if all(os.path.getmtime(h) <= lib_mtime for h in headers):
            return LIB_FILE

    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        raise RuntimeError("No C++17 compiler (g++ or clang++) found in PATH.")

    cmd = [
        compiler,
        "-O3",
        "-march=native",
        "-std=c++17",
        "-shared",
        "-fPIC",
        "-Wall",
        "-Wextra",
        "-Wno-unused-parameter",
        SRC_FILE,
        "-o",
        LIB_FILE,
    ]
    print(f"[sicnav_core.cpp] Compiling: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)
    print(f"[sicnav_core.cpp] Built {LIB_FILE}", flush=True)
    return LIB_FILE


if __name__ == "__main__":
    force_flag = "--force" in sys.argv
    build_shared_lib(force=force_flag)
