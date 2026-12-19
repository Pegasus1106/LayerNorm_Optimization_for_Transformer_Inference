"""GPU correctness and error-contract tests for every CUDA variant.

Every GPU test is skipped (and reported as skipped, never as passed) when CUDA
is unavailable. Run on the A100 allocation:  python -m pytest tests -v
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import ln_testlib as L

CUDA = torch.cuda.is_available()
pytestmark = pytest.mark.skipif(not CUDA, reason="requires a CUDA GPU (run inside the allocation)")

VARIANTS = ("v0", "v1", "v2", "v3", "v4")
THREADS = (128, 256, 512)
WIDTHS = tuple(sorted(set(L.TAIL_WIDTHS + L.REGULAR_WIDTHS)))


@pytest.fixture(scope="module")
def ext():
    import ln_ext
    return ln_ext.load()


def torch_ln(x, gamma, beta, eps=L.EPS):
    return F.layer_norm(x, (x.shape[-1],), gamma, beta, eps)


def run_custom(ext, x, gamma, beta, variant, threads, eps=L.EPS):
    out = torch.empty_like(x)
    ext.layernorm_out(x, gamma, beta, out, eps, variant, threads)
    torch.cuda.synchronize()
    return out


def log_case(error_log, ext, case, x, gamma, beta, out, variant, threads, vs_torch, vs_oracle,
             torch_vs_oracle=None):
    row = {
        "case": case, "rows": x.numel() // x.shape[-1], "hidden": x.shape[-1],
        "variant": variant, "threads": threads,
        "kernel_config": ext.plan_name(x, gamma, beta, out, variant, threads),
    }
    for prefix, st in (("torch", vs_torch), ("oracle", vs_oracle), ("pytorch_vs_oracle", torch_vs_oracle)):
        if st is None:
            continue
        for k, v in st.as_dict().items():
            row[f"{prefix}_{k}"] = v
    error_log.append(row)


# --------------------------------------------------------------------------
# Ordinary inputs: tight tolerance against PyTorch and against the FP64 oracle.
# --------------------------------------------------------------------------
@torch.inference_mode()
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("threads", THREADS)
@pytest.mark.parametrize("hidden", WIDTHS)
@pytest.mark.parametrize("rows", (1, 5))
@pytest.mark.parametrize("dist", ("normal", "uniform"))
def test_ordinary_inputs(ext, error_log, variant, threads, hidden, rows, dist):
    for seed in (0, 1, 2):
        x = L.make_input(rows, hidden, seed, "cuda", dist)
        gamma, beta = L.make_params(hidden, seed, "cuda")
        y = run_custom(ext, x, gamma, beta, variant, threads)
        ref_t = torch_ln(x, gamma, beta)
        ref_o = ext.reference_cpu(x, gamma, beta, L.EPS)
        vs_t = L.error_stats(y, ref_t)
        vs_o = L.error_stats(y, ref_o)
        if seed == 0:
            log_case(error_log, ext, f"{dist}", x, gamma, beta, y, variant, threads, vs_t, vs_o)
        assert vs_t.passed(), f"seed {seed} vs PyTorch: {vs_t}"
        assert vs_o.passed(), f"seed {seed} vs FP64 oracle: {vs_o}"


@torch.inference_mode()
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("hidden", (1, 31, 768, 4096))
def test_identity_affine(ext, variant, hidden):
    x = L.make_input(3, hidden, 7, "cuda")
    gamma, beta = L.make_params(hidden, 7, "cuda", affine="identity")
    y = run_custom(ext, x, gamma, beta, variant, 256)
    assert L.error_stats(y, ext.reference_cpu(x, gamma, beta, L.EPS)).passed()
    assert L.error_stats(y, torch_ln(x, gamma, beta)).passed()


@torch.inference_mode()
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("hidden", (1, 7, 33, 1024, 4097))
@pytest.mark.parametrize("dist", ("zeros", "const3", "const0.1"))
def test_constant_rows(ext, error_log, variant, hidden, dist):
    """A constant row has zero variance, so the output must equal beta.

    With the per-row shift K = x[0], every shifted value is exactly 0, so
    m = 0, var = 0 and y = 0 * rstd * gamma + beta == beta bit-for-bit.
    """
    x = L.make_input(4, hidden, 0, "cuda", dist)
    gamma, beta = L.make_params(hidden, 0, "cuda")
    y = run_custom(ext, x, gamma, beta, variant, 256)
    expected = beta.expand_as(y)
    st = L.error_stats(y, expected)
    log_case(error_log, ext, dist, x, gamma, beta, y, variant, 256, None, st)
    assert st.passed(), st
    assert torch.equal(y, expected)


def test_h1_is_beta(ext):
    """H = 1: every element equals its row mean, so y == beta."""
    for variant in VARIANTS:
        x = torch.randn(9, 1, device="cuda")
        gamma = torch.full((1,), 2.0, device="cuda")
        beta = torch.full((1,), -0.25, device="cuda")
        y = run_custom(ext, x, gamma, beta, variant, 128)
        assert torch.equal(y, torch.full_like(y, -0.25)), variant


# --------------------------------------------------------------------------
# Numerically difficult inputs: FP64 oracle only (PyTorch is logged).
# --------------------------------------------------------------------------
@torch.inference_mode()
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("hidden", (33, 768, 1024, 4096, 4097))
@pytest.mark.parametrize("dist", ("near_constant", "offset_1e3", "offset_10_small", "scale_1e4"))
def test_difficult_inputs(ext, error_log, variant, hidden, dist):
    x = L.make_input(8, hidden, 3, "cuda", dist)
    gamma, beta = L.make_params(hidden, 3, "cuda")
    y = run_custom(ext, x, gamma, beta, variant, 256)
    ref_o = ext.reference_cpu(x, gamma, beta, L.EPS)
    ref_t = torch_ln(x, gamma, beta)
    custom = L.error_stats(y, ref_o)
    framework = L.error_stats(ref_t, ref_o)
    log_case(error_log, ext, dist, x, gamma, beta, y, variant, 256, L.error_stats(y, ref_t),
             custom, framework)
    assert custom.nonfinite_count == 0
    assert custom.max_abs_error <= L.HARD_ABS_CAP, custom
    assert custom.passed(), (f"{custom} (PyTorch vs oracle on the same input: "
                             f"max_abs={framework.max_abs_error:.3e})")


# --------------------------------------------------------------------------
# Shapes, views, layouts and kernel-path selection.
# --------------------------------------------------------------------------
@torch.inference_mode()
@pytest.mark.parametrize("variant", VARIANTS)
def test_3d_input(ext, variant):
    x = torch.randn(2, 13, 768, device="cuda")
    gamma, beta = L.make_params(768, 1, "cuda")
    y = ext.layernorm(x, gamma, beta, L.EPS, variant, 256)
    torch.cuda.synchronize()
    assert y.shape == x.shape and y.dtype == x.dtype and y.device == x.device
    assert L.error_stats(y, torch_ln(x, gamma, beta)).passed()


@torch.inference_mode()
@pytest.mark.parametrize("variant", ("v1", "v2", "v3", "v4"))
@pytest.mark.parametrize("rows,hidden", ((4096, 1024), (2048, 1024), (1024, 4096), (512, 256)))
def test_many_rows(ext, variant, rows, hidden):
    x = L.make_input(rows, hidden, 11, "cuda")
    gamma, beta = L.make_params(hidden, 11, "cuda")
    y = run_custom(ext, x, gamma, beta, variant, 256)
    assert L.error_stats(y, torch_ln(x, gamma, beta)).passed()


def test_inputs_unchanged(ext):
    x = L.make_input(17, 769, 5, "cuda")
    gamma, beta = L.make_params(769, 5, "cuda")
    xs, gs, bs = x.clone(), gamma.clone(), beta.clone()
    for variant in VARIANTS:
        run_custom(ext, x, gamma, beta, variant, 256)
    assert torch.equal(x, xs) and torch.equal(gamma, gs) and torch.equal(beta, bs)


@torch.inference_mode()
def test_plan_selection(ext):
    def plan(rows, hidden, variant, threads, misalign=False):
        if misalign:
            base = torch.randn(rows * hidden + 1, device="cuda")
            x = base[1:].view(rows, hidden)  # contiguous but 4-byte offset
            assert x.is_contiguous() and x.data_ptr() % 16 != 0
        else:
            x = torch.randn(rows, hidden, device="cuda")
        g, b = L.make_params(hidden, 0, "cuda")
        out = torch.empty(rows, hidden, device="cuda")
        name = ext.plan_name(x, g, b, out, variant, threads)
        y = torch.empty_like(out)
        ext.layernorm_out(x, g, b, y, L.EPS, variant, threads)
        assert L.error_stats(y, torch_ln(x, g, b)).passed(), name
        return name

    assert plan(4, 1024, "v1", 256) == "v1:block_smem:t256"
    assert plan(4, 1024, "v2", 256) == "v2:block_warp:t256"
    assert plan(4, 1024, "v3", 256) == "v3:block_regs:vec4:items1:t256"
    assert plan(4, 4096, "v3", 256) == "v3:block_regs:vec4:items4:t256"
    assert plan(4, 4096, "v3", 256, misalign=True) == "v3:block_regs:scalar:items16:t256"
    assert plan(4, 769, "v3", 256) == "v3:block_regs:scalar:items4:t256"
    assert plan(4, 4097, "v3", 128) == "v3:block_warp:t128"       # register fallback
    assert plan(4, 1024, "v4", 256) == "v4:warp_per_row:vec4:items8:t256"
    assert plan(4, 768, "v4", 128) == "v4:warp_per_row:vec4:items8:t128"
    assert plan(4, 769, "v4", 256) == "v4:block_regs:scalar:items4:t256"   # too wide for a warp
    assert plan(4, 4096, "v4", 256) == "v4:block_regs:vec4:items4:t256"


# --------------------------------------------------------------------------
# Streams.
# --------------------------------------------------------------------------
def test_non_default_stream(ext):
    """The kernel must run on PyTorch's current stream.

    On side stream s: a long GPU sleep, then x is overwritten with new data,
    then the custom op. If the op were launched on another stream it would run
    concurrently with the sleep and read the old x.
    """
    rows, hidden = 64, 1024
    x = torch.zeros(rows, hidden, device="cuda")
    new_x = L.make_input(rows, hidden, 21, "cuda")
    gamma, beta = L.make_params(hidden, 21, "cuda")
    outs = {v: torch.empty_like(x) for v in VARIANTS}
    torch.cuda.synchronize()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        torch.cuda._sleep(200_000_000)  # on the order of 0.1 s of GPU clock cycles
        x.copy_(new_x)
        for variant in VARIANTS:
            ext.layernorm_out(x, gamma, beta, outs[variant], L.EPS, variant, 256)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    expected = torch_ln(new_x, gamma, beta)
    for variant, out in outs.items():
        assert L.error_stats(out, expected).passed(), variant


# --------------------------------------------------------------------------
# Error handling: invalid calls must raise with a descriptive message.
# --------------------------------------------------------------------------
def _ok(hidden=64, rows=4):
    x = torch.randn(rows, hidden, device="cuda")
    g, b = L.make_params(hidden, 0, "cuda")
    return x, g, b, torch.empty_like(x)


@pytest.mark.parametrize("mutate,match", [
    (lambda x, g, b, o: (x.double(), g, b, o), "x must be float32"),
    (lambda x, g, b, o: (x.half(), g, b, o), "x must be float32"),
    (lambda x, g, b, o: (x, g.double(), b, o), "gamma must be float32"),
    (lambda x, g, b, o: (x, g, b, o.double()), "out must be float32"),
    (lambda x, g, b, o: (x.cpu(), g, b, o), "x must be a CUDA tensor"),
    (lambda x, g, b, o: (x, g.cpu(), b, o), "gamma must be a CUDA tensor"),
    (lambda x, g, b, o: (x, g, b, o.cpu()), "out must be a CUDA tensor"),
    (lambda x, g, b, o: (torch.randn(64, 4, device="cuda").t(), g, b, o), "x must be contiguous"),
    (lambda x, g, b, o: (x, torch.randn(128, device="cuda")[::2], b, o), "gamma must be contiguous"),
    (lambda x, g, b, o: (x, g[:-1].contiguous(), b, o), "gamma must have shape"),
    (lambda x, g, b, o: (x, g, b[:-1].contiguous(), o), "beta must have shape"),
    (lambda x, g, b, o: (x, g.view(1, -1), b, o), "gamma must have shape"),
    (lambda x, g, b, o: (x, g, b, o[:-1].contiguous()), "out must have shape"),
    (lambda x, g, b, o: (x, g, b, x), "must not share memory"),
    (lambda x, g, b, o: (torch.empty(0, 64, device="cuda"), g, b, torch.empty(0, 64, device="cuda")),
     "at least one row"),
    (lambda x, g, b, o: (torch.empty(4, 0, device="cuda"), torch.empty(0, device="cuda"),
                         torch.empty(0, device="cuda"), torch.empty(4, 0, device="cuda")),
     "last dimension of x must be >= 1"),
])
def test_rejects_invalid_tensors(ext, mutate, match):
    args = mutate(*_ok())
    with pytest.raises(RuntimeError, match=match):
        ext.layernorm_out(*args, L.EPS, "v1", 256)


@pytest.mark.parametrize("eps,variant,threads,match", [
    (1e-5, "v9", 256, "unknown variant"),
    (1e-5, "V1", 256, "unknown variant"),
    (1e-5, "v1", 0, "power of two"),
    (1e-5, "v1", 96, "power of two"),
    (1e-5, "v2", 2048, "power of two"),
    (1e-5, "v1", 16, "power of two"),
    (-1e-5, "v1", 256, "eps must be finite"),
    (float("nan"), "v1", 256, "eps must be finite"),
    (float("inf"), "v1", 256, "eps must be finite"),
])
def test_rejects_invalid_parameters(ext, eps, variant, threads, match):
    x, g, b, o = _ok()
    with pytest.raises(RuntimeError, match=match):
        ext.layernorm_out(x, g, b, o, eps, variant, threads)


def test_functional_rejects_cpu_input(ext):
    x, g, b, _ = _ok()
    with pytest.raises(RuntimeError, match="x must be a CUDA tensor"):
        ext.layernorm(x.cpu(), g, b, L.EPS, "v1", 256)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two visible GPUs")
def test_rejects_mismatched_devices(ext):
    x, g, b, o = _ok()
    with pytest.raises(RuntimeError, match="same device"):
        ext.layernorm_out(x, g.to("cuda:1"), b, o, L.EPS, "v1", 256)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two visible GPUs")
def test_runs_on_input_device(ext):
    x, g, b, o = (t.to("cuda:1") for t in _ok())
    ext.layernorm_out(x, g, b, o, L.EPS, "v2", 256)
    torch.cuda.synchronize(1)
    assert L.error_stats(o, torch_ln(x, g, b)).passed()
