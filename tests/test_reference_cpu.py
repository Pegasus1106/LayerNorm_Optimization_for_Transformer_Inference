"""CPU-only checks of the FP64 reference (csrc/reference.cpp).

Needs a C++ compiler and NumPy; no GPU, CUDA toolkit or PyTorch. The library
is compiled into build/cpu_ref/ and loaded with ctypes.
"""

from __future__ import annotations

import ctypes
import os
import pathlib
import shutil
import subprocess
import sys

import numpy as np
import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent
SRC = REPO / "csrc" / "reference.cpp"
OUT_DIR = REPO / "build" / "cpu_ref"


@pytest.fixture(scope="module")
def lib():
    cxx = os.environ.get("CXX") or shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("no C++ compiler found")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    so = OUT_DIR / ("libln_ref.dylib" if sys.platform == "darwin" else "libln_ref.so")
    subprocess.run([cxx, "-O2", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
                    str(SRC), "-o", str(so)], check=True)
    lib = ctypes.CDLL(str(so))
    f32p = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    f64p = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    lib.ln_reference_f32in_f64out.argtypes = [f32p, f32p, f32p, f64p, ctypes.c_int64,
                                              ctypes.c_int64, ctypes.c_double]
    lib.ln_reference_f32in_f64out.restype = ctypes.c_int
    lib.ln_reference_f64.argtypes = [f64p, f64p, f64p, f64p, ctypes.c_int64, ctypes.c_int64,
                                     ctypes.c_double]
    lib.ln_reference_f64.restype = ctypes.c_int
    return lib


def run_ref(lib, x, g, b, eps=1e-5):
    y = np.empty(x.shape, np.float64)
    rc = lib.ln_reference_f32in_f64out(x, g, b, y, x.shape[0], x.shape[1], eps)
    assert rc == 0
    return y


def numpy_ln(x, g, b, eps=1e-5):
    x = x.astype(np.float64)
    m = x.mean(axis=1, keepdims=True)
    v = ((x - m) ** 2).mean(axis=1, keepdims=True)  # biased variance
    return (x - m) / np.sqrt(v + eps) * g.astype(np.float64) + b.astype(np.float64)


@pytest.mark.parametrize("hidden", (1, 7, 31, 33, 127, 255, 768, 769, 1025, 4097))
@pytest.mark.parametrize("seed", (0, 1, 2))
def test_matches_numpy_fp64(lib, hidden, seed):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((5, hidden)).astype(np.float32)
    g = (1 + 0.1 * rng.standard_normal(hidden)).astype(np.float32)
    b = (0.1 * rng.standard_normal(hidden)).astype(np.float32)
    np.testing.assert_allclose(run_ref(lib, x, g, b), numpy_ln(x, g, b), rtol=1e-12, atol=1e-12)


def test_constant_rows_and_h1_give_beta(lib):
    g = np.array([2.0, -1.0, 0.5], np.float32)
    b = np.array([0.25, -0.5, 1.0], np.float32)
    x = np.full((4, 3), 7.0, np.float32)
    np.testing.assert_array_equal(run_ref(lib, x, g, b), np.broadcast_to(b.astype(np.float64), (4, 3)))
    x1 = np.array([[3.0], [-2.0]], np.float32)
    y1 = run_ref(lib, x1, np.array([5.0], np.float32), np.array([0.125], np.float32))
    np.testing.assert_array_equal(y1, np.full((2, 1), 0.125))


def test_normalized_statistics(lib):
    rng = np.random.default_rng(4)
    x = (3.0 + 2.0 * rng.standard_normal((3, 4096))).astype(np.float32)
    y = run_ref(lib, x, np.ones(4096, np.float32), np.zeros(4096, np.float32), eps=0.0)
    np.testing.assert_allclose(y.mean(axis=1), 0.0, atol=1e-12)
    np.testing.assert_allclose(y.var(axis=1), 1.0, rtol=1e-12)


def test_f64_entry_point_agrees(lib):
    rng = np.random.default_rng(5)
    x = rng.standard_normal((2, 33)).astype(np.float32)
    g = rng.standard_normal(33).astype(np.float32)
    b = rng.standard_normal(33).astype(np.float32)
    y = np.empty((2, 33), np.float64)
    assert lib.ln_reference_f64(x.astype(np.float64), g.astype(np.float64), b.astype(np.float64),
                                y, 2, 33, 1e-5) == 0
    np.testing.assert_allclose(y, run_ref(lib, x, g, b), rtol=1e-14, atol=1e-14)


def test_rejects_invalid_arguments(lib):
    x = np.zeros((1, 4), np.float32)
    g = np.ones(4, np.float32)
    y = np.empty((1, 4), np.float64)
    assert lib.ln_reference_f32in_f64out(x, g, g, y, 0, 4, 1e-5) != 0
    assert lib.ln_reference_f32in_f64out(x, g, g, y, 1, 0, 1e-5) != 0
    assert lib.ln_reference_f32in_f64out(x, g, g, y, 1, 4, -1.0) != 0
    assert lib.ln_reference_f32in_f64out(x, g, g, y, 1, 4, float("nan")) != 0
