// Host-side validation, configuration selection and launch dispatch.
// Kept outside every timed region: callers plan once, then launch.
#include <cmath>
#include <cstdint>
#include <limits>
#include <sstream>

#include "layernorm.h"

namespace ln {
namespace {

bool is_pow2(int v) { return v > 0 && (v & (v - 1)) == 0; }

bool aligned16(const void* p) { return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0; }

// Smallest supported power-of-two ITEMS covering `units` with `group` threads,
// or 0 if the row does not fit in registers.
int pick_items(int64_t units, int group, bool vec4) {
  const int max_items = vec4 ? kMaxItemsVec4 : kMaxItemsScalar;
  const int64_t needed = (units + group - 1) / group;
  for (int items = 1; items <= max_items; items <<= 1) {
    if (items >= needed) return items;
  }
  return 0;
}

Plan plan_block_regs_or_fallback(Variant v, const Args& a, int threads, bool vec4) {
  const int64_t units = vec4 ? a.hidden / 4 : a.hidden;
  const int items = pick_items(units, threads, vec4);
  if (items > 0) return Plan{v, Kernel::BlockRegs, threads, items, vec4};
  // Row too wide for the register fragment: use the V2 streaming kernel.
  return Plan{v, Kernel::BlockWarp, threads, 0, false};
}

const char* kernel_name(Kernel k) {
  switch (k) {
    case Kernel::ThreadPerRow: return "thread_per_row";
    case Kernel::BlockSmem: return "block_smem";
    case Kernel::BlockWarp: return "block_warp";
    case Kernel::BlockRegs: return "block_regs";
    case Kernel::WarpPerRow: return "warp_per_row";
  }
  return "unknown";
}

}  // namespace

const char* variant_name(Variant v) {
  switch (v) {
    case Variant::V0: return "v0";
    case Variant::V1: return "v1";
    case Variant::V2: return "v2";
    case Variant::V3: return "v3";
    case Variant::V4: return "v4";
  }
  return "unknown";
}

bool parse_variant(const std::string& s, Variant* out) {
  static const Variant all[] = {Variant::V0, Variant::V1, Variant::V2, Variant::V3, Variant::V4};
  for (Variant v : all) {
    if (s == variant_name(v)) {
      *out = v;
      return true;
    }
  }
  return false;
}

std::string validate(Variant v, int64_t rows, int64_t hidden, int threads, float eps) {
  std::ostringstream why;
  const int64_t kIntMax = std::numeric_limits<int32_t>::max();
  if (static_cast<int>(v) < 0 || static_cast<int>(v) > 4) {
    why << "unknown variant id " << static_cast<int>(v);
  } else if (rows < 1) {
    why << "rows must be >= 1 (got " << rows << ")";
  } else if (hidden < 1) {
    why << "hidden (last dimension) must be >= 1 (got " << hidden << ")";
  } else if (hidden > kIntMax) {
    why << "hidden must be <= " << kIntMax << " (got " << hidden << ")";
  } else if (rows > kIntMax) {
    // V1-V3 launch one block per row on grid.x (limit 2^31 - 1).
    why << "rows must be <= " << kIntMax << " (got " << rows << ")";
  } else if (rows > std::numeric_limits<int64_t>::max() / hidden) {
    why << "rows * hidden overflows int64";
  } else if (!is_pow2(threads) || threads < 32 || threads > 1024) {
    why << "threads per block must be a power of two in [32, 1024] (got " << threads << ")";
  } else if (!std::isfinite(eps) || eps < 0.0f) {
    why << "eps must be finite and >= 0 (got " << eps << ")";
  }
  return why.str();
}

bool vec4_compatible(const Args& a) {
  return (a.hidden % 4 == 0) && aligned16(a.x) && aligned16(a.y) && aligned16(a.gamma) &&
         aligned16(a.beta);
}

Plan make_plan(Variant v, const Args& a, int threads) {
  switch (v) {
    case Variant::V0: return Plan{v, Kernel::ThreadPerRow, threads, 0, false};
    case Variant::V1: return Plan{v, Kernel::BlockSmem, threads, 0, false};
    case Variant::V2: return Plan{v, Kernel::BlockWarp, threads, 0, false};
    case Variant::V3: return plan_block_regs_or_fallback(v, a, threads, vec4_compatible(a));
    case Variant::V4: {
      const bool vec4 = vec4_compatible(a);
      if (a.hidden <= kV4SmallHMax) {
        const int64_t units = vec4 ? a.hidden / 4 : a.hidden;
        const int items = pick_items(units, 32, vec4);
        if (items > 0) return Plan{v, Kernel::WarpPerRow, threads, items, vec4};
      }
      return plan_block_regs_or_fallback(v, a, threads, vec4);
    }
  }
  return Plan{v, Kernel::BlockSmem, threads, 0, false};
}

std::string plan_name(const Plan& p) {
  std::ostringstream s;
  s << variant_name(p.variant) << ':' << kernel_name(p.kernel);
  if (p.kernel == Kernel::BlockRegs || p.kernel == Kernel::WarpPerRow) {
    s << ':' << (p.vec4 ? "vec4" : "scalar") << ":items" << p.items;
  }
  s << ":t" << p.threads;
  return s.str();
}

cudaError_t launch(const Plan& p, const Args& a, cudaStream_t stream) {
  switch (p.kernel) {
    case Kernel::ThreadPerRow: return launch_v0(a, p.threads, stream);
    case Kernel::BlockSmem: return launch_v1(a, p.threads, stream);
    case Kernel::BlockWarp: return launch_v2(a, p.threads, stream);
    case Kernel::BlockRegs: return launch_v3(a, p.threads, p.items, p.vec4, stream);
    case Kernel::WarpPerRow: return launch_v4(a, p.threads, p.items, p.vec4, stream);
  }
  return cudaErrorInvalidValue;
}

cudaError_t forward(Variant v, const Args& a, int threads, cudaStream_t stream, std::string* why) {
  const std::string err = validate(v, a.rows, a.hidden, threads, a.eps);
  if (!err.empty()) {
    if (why) *why = err;
    return cudaErrorInvalidValue;
  }
  return launch(make_plan(v, a, threads), a, stream);
}

}  // namespace ln
