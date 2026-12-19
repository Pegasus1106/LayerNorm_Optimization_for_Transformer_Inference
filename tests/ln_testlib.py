"""Input generators, error metrics and tolerances shared by tests and benches."""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import torch

# Acceptance tolerances for ordinary FP32 inputs, applied as
#   |y - ref| <= ATOL + RTOL * |ref|   (same form as torch.testing / allclose).
# Justification: outputs of ordinary cases are O(1)-O(10) (unit-variance
# normalized values times gamma ~ 1 + 0.1 N(0,1), plus beta). FP32 unit
# roundoff is 2^-24 ~ 6e-8; a two-pass reduction over H <= 4097 values with
# per-thread serial sums of <= ~32 terms followed by a <= 10-level tree has a
# typical relative error of a few 1e-7 in mean/variance, and rsqrtf has <= 2 ulp
# error. Expected absolute output error is therefore ~1e-6, leaving a 10x
# margin under ATOL and an additional relative allowance for large outputs.
# These values were fixed before performance tuning and apply to every variant.
ATOL = 1e-5
RTOL = 1e-4
# Denominator floor for the informative relative-error column.
REL_FLOOR = 1e-3

# Numerically difficult inputs (large offset relative to spread, near-constant
# rows, large magnitudes). The kernels shift each row by its first element
# before accumulating (see csrc/layernorm.h), which removes the common offset.
# These inputs are therefore held to the SAME ATOL/RTOL contract, but only
# against the FP64 oracle: PyTorch's own FP32 result can legitimately differ
# from the oracle by more than ATOL here (scripts/fp32_emulation.py shows an
# unshifted FP32 two-pass reaching ~1e-4 on offset_10_small, H=769), so
# PyTorch is logged for comparison and not used as the reference.
# HARD_ABS_CAP is a loose sanity limit that applies even if the tight check is
# relaxed while investigating a failure.
HARD_ABS_CAP = 1e-3

EPS = 1e-5

TAIL_WIDTHS = (1, 7, 31, 33, 127, 255, 769, 1025, 4097)
REGULAR_WIDTHS = (32, 256, 768, 1024, 4096)


@dataclass
class ErrorStats:
    max_abs_error: float
    rms_error: float
    max_rel_error: float
    fail_count: int
    nonfinite_count: int
    numel: int

    def passed(self) -> bool:
        return self.fail_count == 0 and self.nonfinite_count == 0

    def as_dict(self) -> dict:
        d = asdict(self)
        d["passed"] = self.passed()
        return d


def error_stats(y: torch.Tensor, ref: torch.Tensor, atol: float = ATOL,
                rtol: float = RTOL) -> ErrorStats:
    """Compare y (any float dtype/device) with ref (converted to float64 CPU)."""
    yd = y.detach().double().cpu()
    rd = ref.detach().double().cpu()
    finite_ref = torch.isfinite(rd)
    nonfinite = int((~torch.isfinite(yd) & finite_ref).sum())
    diff = (yd - rd).abs()
    diff = torch.where(finite_ref & torch.isfinite(yd), diff, torch.zeros_like(diff))
    bound = atol + rtol * rd.abs()
    fail = int((diff > bound).sum())
    rel = diff / rd.abs().clamp_min(REL_FLOOR)
    n = diff.numel()
    return ErrorStats(
        max_abs_error=(float("inf") if nonfinite else float(diff.max())) if n else 0.0,
        rms_error=math.sqrt(float((diff * diff).mean())) if n else 0.0,
        max_rel_error=float(rel.max()) if n else 0.0,
        fail_count=fail,
        nonfinite_count=nonfinite,
        numel=n,
    )


def make_params(hidden: int, seed: int, device, affine: str = "random"):
    g = torch.Generator(device="cpu").manual_seed(10_000 + seed)
    if affine == "identity":
        gamma = torch.ones(hidden)
        beta = torch.zeros(hidden)
    else:
        gamma = 1.0 + 0.1 * torch.randn(hidden, generator=g)
        beta = 0.1 * torch.randn(hidden, generator=g)
    return gamma.to(device), beta.to(device)


def make_input(rows: int, hidden: int, seed: int, device, dist: str = "normal"):
    """Inputs are generated on the CPU in FP32 for device-independent reproducibility."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    shape = (rows, hidden)
    if dist == "normal":
        x = torch.randn(shape, generator=g)
    elif dist == "uniform":
        x = torch.rand(shape, generator=g) * 2.0 - 1.0
    elif dist == "zeros":
        x = torch.zeros(shape)
    elif dist == "const3":
        x = torch.full(shape, 3.0)
    elif dist == "const0.1":
        x = torch.full(shape, 0.1)
    elif dist == "near_constant":      # spread far below sqrt(eps)
        x = 0.5 + 1e-4 * torch.randn(shape, generator=g)
    elif dist == "offset_1e3":         # large offset, unit spread
        x = 1e3 + torch.randn(shape, generator=g)
    elif dist == "offset_10_small":    # moderate offset, small spread
        x = 10.0 + 1e-2 * torch.randn(shape, generator=g)
    elif dist == "scale_1e4":          # large magnitude, zero mean
        x = 1e4 * torch.randn(shape, generator=g)
    else:
        raise ValueError(f"unknown distribution {dist!r}")
    return x.to(torch.float32).to(device)
