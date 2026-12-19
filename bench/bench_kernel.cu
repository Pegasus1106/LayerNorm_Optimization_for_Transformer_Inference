// Controlled custom-kernel timing harness (benchmark mode 1: "custom kernel").
//
// Preallocated device buffers, launches through ln::launch() with a plan made
// outside the timed region, CUDA-event timing on one stream, interleaved and
// shuffled variant order, every batch written as a raw CSV row.
//
//   build/bench_kernel --variants v1,v2,v3,v4 --rows 1,32,512,4096 \
//       --hidden 256,768,1024,4096 --threads 128,256,512 \
//       --cache-mode reuse --timing-mode launch --out results/raw/kernel.csv
//
//   build/bench_kernel --check-only --variants v0,v1,v2,v3,v4 --rows 17 --hidden 769
//       (correctness only, exact-size allocations; use under compute-sanitizer)
//
// Timing statistic: for each batch, elapsed(start_event, end_event) / calls.
// These are batch-average microseconds per call, not per-request latencies.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "layernorm.h"
#include "reference.h"

#define CUDA_CHECK(expr)                                                                  \
  do {                                                                                    \
    cudaError_t err_ = (expr);                                                            \
    if (err_ != cudaSuccess) {                                                            \
      std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", cudaGetErrorName(err_),        \
                   __FILE__, __LINE__, cudaGetErrorString(err_));                         \
      std::exit(2);                                                                       \
    }                                                                                     \
  } while (0)

namespace {

constexpr double kAtol = 1e-5;  // same contract as tests/ln_testlib.py
constexpr double kRtol = 1e-4;

struct Options {
  std::vector<std::string> variants{"v1", "v2", "v3", "v4"};
  std::vector<int64_t> rows{1, 32, 512, 4096};
  std::vector<int64_t> hidden{256, 768, 1024, 4096};
  std::vector<std::pair<int64_t, int64_t>> shapes;  // overrides rows x hidden when set
  std::vector<int> threads{128, 256, 512};
  int warmup = 100;
  double target_ms = 30.0;
  int batches = 15;
  std::string cache_mode = "reuse";     // reuse | rotate
  double rotate_factor = 4.0;           // rotate: working set >= factor * L2
  std::string timing_mode = "launch";   // launch | graph
  int graph_nodes = 1000;
  uint64_t seed = 1234;
  float eps = 1e-5f;
  std::string out;                      // CSV path ("" = stdout)
  std::string meta;                     // JSON metadata path
  bool check_only = false;
  bool misalign = false;
};

std::vector<std::string> split(const std::string& s, char sep) {
  std::vector<std::string> parts;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, sep)) {
    if (!item.empty()) parts.push_back(item);
  }
  return parts;
}

template <class T>
std::vector<T> parse_list(const std::string& s) {
  std::vector<T> v;
  for (const auto& p : split(s, ',')) v.push_back(static_cast<T>(std::stoll(p)));
  return v;
}

void usage() {
  std::puts(
      "bench_kernel options:\n"
      "  --variants v1,v2,...   --rows 1,32,...   --hidden 256,...   --threads 128,256,...\n"
      "  --shapes RxH,RxH,...   (overrides --rows/--hidden product)\n"
      "  --warmup N (100)  --target-ms MS (30)  --batches N (15)  --seed S (1234)  --eps E\n"
      "  --cache-mode reuse|rotate  --rotate-factor F (4)\n"
      "  --timing-mode launch|graph  --graph-nodes N (1000)\n"
      "  --out file.csv  --meta file.json  --check-only  --misalign");
}

Options parse_args(int argc, char** argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "missing value for %s\n", a.c_str());
        std::exit(1);
      }
      return argv[++i];
    };
    if (a == "--variants") o.variants = split(next(), ',');
    else if (a == "--rows") o.rows = parse_list<int64_t>(next());
    else if (a == "--hidden") o.hidden = parse_list<int64_t>(next());
    else if (a == "--threads") o.threads = parse_list<int>(next());
    else if (a == "--shapes") {
      for (const auto& p : split(next(), ',')) {
        const auto rh = split(p, 'x');
        if (rh.size() != 2) { std::fprintf(stderr, "bad shape %s\n", p.c_str()); std::exit(1); }
        o.shapes.emplace_back(std::stoll(rh[0]), std::stoll(rh[1]));
      }
    }
    else if (a == "--warmup") o.warmup = std::stoi(next());
    else if (a == "--target-ms") o.target_ms = std::stod(next());
    else if (a == "--batches") o.batches = std::stoi(next());
    else if (a == "--cache-mode") o.cache_mode = next();
    else if (a == "--rotate-factor") o.rotate_factor = std::stod(next());
    else if (a == "--timing-mode") o.timing_mode = next();
    else if (a == "--graph-nodes") o.graph_nodes = std::stoi(next());
    else if (a == "--seed") o.seed = std::stoull(next());
    else if (a == "--eps") o.eps = std::stof(next());
    else if (a == "--out") o.out = next();
    else if (a == "--meta") o.meta = next();
    else if (a == "--check-only") o.check_only = true;
    else if (a == "--misalign") o.misalign = true;
    else if (a == "--help" || a == "-h") { usage(); std::exit(0); }
    else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); usage(); std::exit(1); }
  }
  if (o.cache_mode != "reuse" && o.cache_mode != "rotate") {
    std::fprintf(stderr, "--cache-mode must be reuse or rotate\n");
    std::exit(1);
  }
  if (o.timing_mode != "launch" && o.timing_mode != "graph") {
    std::fprintf(stderr, "--timing-mode must be launch or graph\n");
    std::exit(1);
  }
  if (o.shapes.empty()) {
    for (int64_t r : o.rows)
      for (int64_t h : o.hidden) o.shapes.emplace_back(r, h);
  }
  return o;
}

std::string env_or(const char* name, const char* fallback) {
  const char* v = std::getenv(name);
  return (v && *v) ? std::string(v) : std::string(fallback);
}

std::string csv_escape(const std::string& s) {
  if (s.find_first_of(",\"\n") == std::string::npos) return s;
  std::string o = "\"";
  for (char c : s) o += (c == '"') ? std::string("\"\"") : std::string(1, c);
  return o + "\"";
}

struct Meta {
  std::string commit, job_id, gpu_config, cuda_version, driver_version;
  cudaDeviceProp prop;
};

Meta collect_meta() {
  Meta m;
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaGetDeviceProperties(&m.prop, dev));
  int rt = 0, drv = 0;
  CUDA_CHECK(cudaRuntimeGetVersion(&rt));
  CUDA_CHECK(cudaDriverGetVersion(&drv));
  m.commit = env_or("LN_COMMIT", "unknown");
  m.job_id = env_or("SLURM_JOB_ID", "none");
  std::ostringstream g;
  g << m.prop.name << "|cc" << m.prop.major << '.' << m.prop.minor << "|sm"
    << m.prop.multiProcessorCount << "|mem" << m.prop.totalGlobalMem;
  const std::string extra = env_or("LN_GPU_CONFIG", "");  // e.g. MIG profile from the job script
  if (!extra.empty()) g << '|' << extra;
  m.gpu_config = g.str();
  m.cuda_version = "runtime" + std::to_string(rt);
  m.driver_version = env_or("LN_DRIVER_VERSION", ("driver_cuda" + std::to_string(drv)).c_str());
  return m;
}

void write_meta_json(const std::string& path, const Meta& m, const Options& o) {
  if (path.empty()) return;
  std::ofstream f(path);
  const cudaDeviceProp& p = m.prop;
  f << "{\n"
    << "  \"commit\": \"" << m.commit << "\",\n"
    << "  \"job_id\": \"" << m.job_id << "\",\n"
    << "  \"device_name\": \"" << p.name << "\",\n"
    << "  \"compute_capability\": \"" << p.major << '.' << p.minor << "\",\n"
    << "  \"sm_count\": " << p.multiProcessorCount << ",\n"
    << "  \"total_global_mem_bytes\": " << p.totalGlobalMem << ",\n"
    << "  \"l2_cache_bytes\": " << p.l2CacheSize << ",\n"
    << "  \"persisting_l2_max_bytes\": " << p.persistingL2CacheMaxSize << ",\n"
    << "  \"shared_mem_per_block_optin\": " << p.sharedMemPerBlockOptin << ",\n"
    << "  \"regs_per_sm\": " << p.regsPerMultiprocessor << ",\n"
    << "  \"max_threads_per_sm\": " << p.maxThreadsPerMultiProcessor << ",\n"
    << "  \"cuda_version\": \"" << m.cuda_version << "\",\n"
    << "  \"driver_version\": \"" << m.driver_version << "\",\n"
    << "  \"gpu_config\": \"" << m.gpu_config << "\",\n"
    << "  \"warmup\": " << o.warmup << ",\n"
    << "  \"target_ms\": " << o.target_ms << ",\n"
    << "  \"batches\": " << o.batches << ",\n"
    << "  \"cache_mode\": \"" << o.cache_mode << "\",\n"
    << "  \"rotate_factor\": " << o.rotate_factor << ",\n"
    << "  \"timing_mode\": \"" << o.timing_mode << "\",\n"
    << "  \"graph_nodes\": " << o.graph_nodes << ",\n"
    << "  \"seed\": " << o.seed << ",\n"
    << "  \"build_flags\": \"" << env_or("LN_BUILD_FLAGS", "unknown") << "\"\n"
    << "}\n";
}

struct ErrorResult {
  double max_abs = 0.0, rms = 0.0;
  int64_t fails = 0;
  bool passed = false;
};

ErrorResult compare(const std::vector<float>& y, const std::vector<double>& ref) {
  ErrorResult e;
  double sq = 0.0;
  for (size_t i = 0; i < y.size(); ++i) {
    const double yi = static_cast<double>(y[i]);
    if (!std::isfinite(yi)) {
      ++e.fails;
      e.max_abs = INFINITY;
      continue;
    }
    const double d = std::fabs(yi - ref[i]);
    e.max_abs = std::max(e.max_abs, d);
    sq += d * d;
    if (d > kAtol + kRtol * std::fabs(ref[i])) ++e.fails;
  }
  e.rms = std::sqrt(sq / static_cast<double>(y.size()));
  e.passed = (e.fails == 0);
  return e;
}

// One (variant, threads) configuration for the current shape.
struct Config {
  ln::Variant variant;
  int threads;
  ln::Plan plan;
  std::string name;
  ErrorResult err;
  int64_t iterations = 0;    // calls per batch
  int64_t launch_counter = 0;
  cudaGraphExec_t graph = nullptr;
  int graph_reps = 0;
};

// Device storage for one shape. X/Y pools hold n_buffers slots of `stride`
// floats each; slot k starts at pool + k * stride.
struct Buffers {
  float* x_pool = nullptr;
  float* y_pool = nullptr;
  float* gamma = nullptr;
  float* beta = nullptr;
  int64_t stride = 0;
  int64_t n_buffers = 1;
  int64_t x_offset = 0;  // 1 when --misalign

  ln::Args args(int64_t slot, int64_t rows, int64_t hidden, float eps) const {
    return ln::Args{x_pool + x_offset + slot * stride, gamma, beta, y_pool + slot * stride, rows,
                    hidden, eps};
  }
};

void launch_or_die(const ln::Plan& p, const ln::Args& a, cudaStream_t s) {
  const cudaError_t err = ln::launch(p, a, s);
  if (err != cudaSuccess) {
    std::fprintf(stderr, "launch of %s failed: %s\n", ln::plan_name(p).c_str(),
                 cudaGetErrorString(err));
    std::exit(2);
  }
}

}  // namespace

int main(int argc, char** argv) {
  const Options opt = parse_args(argc, argv);
  const Meta meta = collect_meta();
  write_meta_json(opt.meta, meta, opt);

  std::ofstream file;
  std::ostream* out = &std::cout;
  if (!opt.out.empty()) {
    file.open(opt.out);
    if (!file) { std::fprintf(stderr, "cannot open %s\n", opt.out.c_str()); return 1; }
    out = &file;
  }
  *out << "commit,job_id,gpu_config,torch_version,cuda_version,driver_version,shape_R,shape_H,"
          "dtype,eps,variant,block_threads,kernel_config,timing_mode,cache_mode,n_buffers,"
          "working_set_bytes,seed,batch_id,round_position,iterations,total_ms,avg_us,"
          "max_abs_error,rms_error,fail_count,passed\n";

  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  cudaEvent_t ev_start, ev_end;
  CUDA_CHECK(cudaEventCreate(&ev_start));
  CUDA_CHECK(cudaEventCreate(&ev_end));
  std::mt19937_64 order_rng(opt.seed ^ 0x9e3779b97f4a7c15ull);
  int exit_code = 0;

  for (const auto& shape : opt.shapes) {
    const int64_t R = shape.first, H = shape.second;
    const int64_t n = R * H;

    // ---- inputs and FP64 oracle (host, untimed) ----
    std::mt19937_64 rng(opt.seed + static_cast<uint64_t>(R) * 1000003ull + static_cast<uint64_t>(H));
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> hx(n), hg(H), hb(H);
    for (auto& v : hx) v = normal(rng);
    for (auto& v : hg) v = 1.0f + 0.1f * normal(rng);
    for (auto& v : hb) v = 0.1f * normal(rng);
    std::vector<double> ref(n);
    if (ln_reference_f32in_f64out(hx.data(), hg.data(), hb.data(), ref.data(), R, H, opt.eps) != 0) {
      std::fprintf(stderr, "reference failed for %lldx%lld\n", (long long)R, (long long)H);
      return 2;
    }

    // ---- device buffers ----
    Buffers buf;
    buf.x_offset = opt.misalign ? 1 : 0;
    const int64_t bytes_per_slot = 8 * n;  // logical X read + Y write
    if (opt.cache_mode == "rotate" && !opt.check_only) {
      buf.stride = (n + 63) / 64 * 64;  // 256-byte slot alignment
      const double want = opt.rotate_factor * static_cast<double>(meta.prop.l2CacheSize);
      buf.n_buffers = std::max<int64_t>(2, static_cast<int64_t>(std::ceil(want / bytes_per_slot)));
      size_t free_b = 0, total_b = 0;
      CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
      const int64_t max_slots = static_cast<int64_t>(0.5 * free_b) / (8 * buf.stride);
      buf.n_buffers = std::min(buf.n_buffers, std::max<int64_t>(1, max_slots));
    } else {
      buf.stride = n;  // exact size: lets memcheck catch any out-of-bounds access
      buf.n_buffers = 1;
    }
    const size_t pool_floats = static_cast<size_t>(buf.n_buffers * buf.stride + buf.x_offset);
    CUDA_CHECK(cudaMalloc(&buf.x_pool, pool_floats * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&buf.y_pool, static_cast<size_t>(buf.n_buffers * buf.stride) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&buf.gamma, H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&buf.beta, H * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(buf.x_pool + buf.x_offset, hx.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    // Replicate slot 0 into the other slots by doubling device copies.
    for (int64_t have = 1; have < buf.n_buffers;) {
      const int64_t copy = std::min(have, buf.n_buffers - have);
      CUDA_CHECK(cudaMemcpy(buf.x_pool + buf.x_offset + have * buf.stride, buf.x_pool + buf.x_offset,
                            static_cast<size_t>((copy - 1) * buf.stride + n) * sizeof(float),
                            cudaMemcpyDeviceToDevice));
      have += copy;
    }
    CUDA_CHECK(cudaMemcpy(buf.gamma, hg.data(), H * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(buf.beta, hb.data(), H * sizeof(float), cudaMemcpyHostToDevice));
    const int64_t working_set = buf.n_buffers * bytes_per_slot + 8 * H;

    // ---- configurations: validate, plan, check correctness (untimed) ----
    std::vector<Config> configs;
    for (const auto& vname : opt.variants) {
      ln::Variant v;
      if (!ln::parse_variant(vname, &v)) {
        std::fprintf(stderr, "unknown variant %s\n", vname.c_str());
        return 1;
      }
      for (int t : opt.threads) {
        const std::string why = ln::validate(v, R, H, t, opt.eps);
        if (!why.empty()) {
          std::fprintf(stderr, "skip %s t%d %lldx%lld: %s\n", vname.c_str(), t, (long long)R,
                       (long long)H, why.c_str());
          continue;
        }
        Config c;
        c.variant = v;
        c.threads = t;
        const ln::Args a0 = buf.args(0, R, H, opt.eps);
        c.plan = ln::make_plan(v, a0, t);
        c.name = ln::plan_name(c.plan);
        // Fill Y with NaN bytes so any element the kernel fails to write is caught.
        CUDA_CHECK(cudaMemsetAsync(a0.y, 0xFF, n * sizeof(float), stream));
        launch_or_die(c.plan, a0, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<float> hy(n);
        CUDA_CHECK(cudaMemcpy(hy.data(), a0.y, n * sizeof(float), cudaMemcpyDeviceToHost));
        c.err = compare(hy, ref);
        std::fprintf(stderr, "%-6s %s R=%lld H=%lld max_abs=%.3e rms=%.3e fails=%lld\n",
                     c.err.passed ? "ok" : "FAIL", c.name.c_str(), (long long)R, (long long)H,
                     c.err.max_abs, c.err.rms, (long long)c.err.fails);
        if (!c.err.passed) exit_code = 3;
        configs.push_back(c);
      }
    }

    auto write_row = [&](const Config& c, int batch, int pos, int64_t iters, double total_ms) {
      std::ostringstream row;
      row.precision(9);
      row << csv_escape(meta.commit) << ',' << csv_escape(meta.job_id) << ','
          << csv_escape(meta.gpu_config) << ",n/a," << meta.cuda_version << ','
          << csv_escape(meta.driver_version) << ',' << R << ',' << H << ",float32," << opt.eps
          << ',' << ln::variant_name(c.variant) << ',' << c.threads << ',' << c.name << ','
          << (opt.check_only ? "check" : ("kernel_" + opt.timing_mode)) << ','
          << opt.cache_mode << ',' << buf.n_buffers << ',' << working_set << ',' << opt.seed
          << ',' << batch << ',' << pos << ',' << iters << ',';
      if (iters > 0) row << total_ms << ',' << (total_ms * 1000.0 / static_cast<double>(iters));
      else row << ',';
      row << ',' << c.err.max_abs << ',' << c.err.rms << ',' << c.err.fails << ','
          << (c.err.passed ? "true" : "false") << '\n';
      *out << row.str();
    };

    if (opt.check_only) {
      for (const auto& c : configs) write_row(c, -1, -1, 0, 0.0);
    } else {
      // Failed configurations never enter the performance results.
      std::vector<Config*> timed;
      for (auto& c : configs) {
        if (c.err.passed) timed.push_back(&c);
        else write_row(c, -1, -1, 0, 0.0);
      }
      auto run_calls = [&](Config& c, int64_t calls) {
        for (int64_t i = 0; i < calls; ++i) {
          const int64_t slot = (c.launch_counter++) % buf.n_buffers;
          launch_or_die(c.plan, buf.args(slot, R, H, opt.eps), stream);
        }
      };
      // Warmup and calibration (untimed for results).
      for (Config* c : timed) {
        run_calls(*c, opt.warmup);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const int64_t probe = 20;
        CUDA_CHECK(cudaEventRecord(ev_start, stream));
        run_calls(*c, probe);
        CUDA_CHECK(cudaEventRecord(ev_end, stream));
        CUDA_CHECK(cudaEventSynchronize(ev_end));
        float ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_end));
        const double per_call_ms = std::max(1e-6, static_cast<double>(ms) / probe);
        c->iterations = std::clamp<int64_t>(
            static_cast<int64_t>(std::ceil(opt.target_ms / per_call_ms)), 1, int64_t(1) << 22);
        if (opt.timing_mode == "graph") {
          const int64_t nodes = std::min<int64_t>(c->iterations, opt.graph_nodes);
          c->graph_reps = static_cast<int>((c->iterations + nodes - 1) / nodes);
          c->iterations = nodes * c->graph_reps;
          cudaGraph_t g;
          CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
          run_calls(*c, nodes);
          CUDA_CHECK(cudaStreamEndCapture(stream, &g));
          CUDA_CHECK(cudaGraphInstantiateWithFlags(&c->graph, g, 0));
          CUDA_CHECK(cudaGraphDestroy(g));
          CUDA_CHECK(cudaGraphLaunch(c->graph, stream));  // graph warmup
          CUDA_CHECK(cudaStreamSynchronize(stream));
        }
      }
      // Measured batches: shuffled order in every round, each batch saved.
      for (int b = 0; b < opt.batches; ++b) {
        std::vector<Config*> order = timed;
        std::shuffle(order.begin(), order.end(), order_rng);
        for (int pos = 0; pos < static_cast<int>(order.size()); ++pos) {
          Config& c = *order[pos];
          CUDA_CHECK(cudaEventRecord(ev_start, stream));
          if (opt.timing_mode == "graph") {
            for (int r = 0; r < c.graph_reps; ++r) CUDA_CHECK(cudaGraphLaunch(c.graph, stream));
          } else {
            run_calls(c, c.iterations);
          }
          CUDA_CHECK(cudaEventRecord(ev_end, stream));
          CUDA_CHECK(cudaEventSynchronize(ev_end));
          float ms = 0.f;
          CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_end));
          write_row(c, b, pos, c.iterations, ms);
        }
      }
      for (Config* c : timed) {
        if (c->graph) CUDA_CHECK(cudaGraphExecDestroy(c->graph));
      }
    }
    out->flush();
    CUDA_CHECK(cudaFree(buf.x_pool));
    CUDA_CHECK(cudaFree(buf.y_pool));
    CUDA_CHECK(cudaFree(buf.gamma));
    CUDA_CHECK(cudaFree(buf.beta));
  }

  CUDA_CHECK(cudaEventDestroy(ev_start));
  CUDA_CHECK(cudaEventDestroy(ev_end));
  CUDA_CHECK(cudaStreamDestroy(stream));
  return exit_code;
}
