"""Benchmark TinyTorch's C GEMM against NumPy (OpenBLAS / Accelerate) and plot GFLOPS.

    python examples/bench_gemm.py              # square sizes 64..2048
    python examples/bench_gemm.py --quick      # fewer sizes, for a smoke test

Each step on the ladder adds one idea, so the chart shows what each idea buys:
naive triple loop -> cache blocking + packing -> SIMD micro-kernel -> threads.
GFLOPS = 2*M*N*K / seconds (one multiply + one add per inner step), best of R runs.
Writes docs/results/gemm.json and docs/img/gemm_gflops.png.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from tinytorch import gemm

ROOT = Path(__file__).resolve().parents[1]


def best_time(fn, budget: float = 1.0, max_runs: int = 10) -> float:
    fn()  # warm-up: page faults, thread start, library load
    best, spent, runs = float("inf"), 0.0, 0
    while runs < max_runs and (runs < 2 or spent < budget):
        t = time.perf_counter()
        fn()
        dt = time.perf_counter() - t
        best, spent, runs = min(best, dt), spent + dt, runs + 1
    return best


def cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()
    sizes = [64, 256, 1024] if args.quick else [64, 128, 256, 384, 512, 768, 1024, 1536, 2048]
    t = args.threads
    rng = np.random.default_rng(0)

    variants = {
        "naive C (i-j-k loop)": lambda a, b: gemm.sgemm(a, b, "naive"),
        "blocked + packed (scalar)": lambda a, b: gemm.sgemm(a, b, "blocked"),
        "blocked + SIMD, 1 thread": lambda a, b: gemm.sgemm(a, b, "simd", threads=1),
        f"blocked + SIMD, {t} threads": lambda a, b: gemm.sgemm(a, b, "simd", threads=t),
        "NumPy (BLAS), 1 thread": None,
        f"NumPy (BLAS), {t} threads": None,
    }
    limits = {"naive C (i-j-k loop)": 1024, "blocked + packed (scalar)": 1536}
    results: dict[str, list[tuple[int, float]]] = {k: [] for k in variants}
    for n in sizes:
        a = rng.standard_normal((n, n)).astype(np.float32)
        b = rng.standard_normal((n, n)).astype(np.float32)
        flops = 2.0 * n**3
        for name, fn in variants.items():
            if n > limits.get(name, 1 << 30):
                continue
            if fn is None:  # NumPy, with its BLAS thread pool pinned
                nt = 1 if "1 thread" in name else t
                with threadpool_limits(limits=nt, user_api="blas"):
                    sec = best_time(lambda a=a, b=b: a @ b)
            else:
                sec = best_time(lambda fn=fn, a=a, b=b: fn(a, b))
            results[name].append((n, flops / sec / 1e9))
            print(f"n={n:5d}  {name:30s} {flops / sec / 1e9:8.1f} GFLOPS", flush=True)

    meta = {
        "cpu": cpu_name(),
        "threads": t,
        "numpy": np.__version__,
        "machine": platform.machine(),
    }
    out = ROOT / "docs" / "results" / "gemm.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"meta": meta, "gflops": results}, indent=2))
    plot(results, meta, ROOT / "docs" / "img" / "gemm_gflops.png")


def plot(results, meta, path: Path) -> None:
    import _style
    import matplotlib.pyplot as plt

    _style.apply()
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    styles = {"NumPy": "--"}
    for i, (name, pts) in enumerate(results.items()):
        if not pts:
            continue
        xs, ys = zip(*pts, strict=True)
        ls = styles["NumPy"] if name.startswith("NumPy") else "-"
        ax.plot(xs, ys, ls, marker="o", color=_style.COLORS[i], label=name)
    ax.set_xscale("log", base=2)
    ax.set_xticks([64, 128, 256, 512, 1024, 2048], ["64", "128", "256", "512", "1024", "2048"])
    ax.set_yscale("log")
    ax.set_xlabel("matrix size n  (n x n @ n x n, float32)")
    ax.set_ylabel("GFLOPS (log scale)")
    ax.set_title("TinyTorch C GEMM vs NumPy")
    ax.text(
        0.0,
        -0.22,
        f"{meta['cpu']}, {meta['threads']} threads",
        transform=ax.transAxes,
        color=_style.MUTED,
        fontsize=8,
    )
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=9)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    print("wrote", path)


if __name__ == "__main__":
    main()
