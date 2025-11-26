import argparse
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--M", type=int, default=1024, help="Rows of A and C")
    p.add_argument("--N", type=int, default=1024, help="Cols of B and C")
    p.add_argument("--K", type=int, default=1024, help="Cols of A / Rows of B")
    p.add_argument("--repeats", type=int, default=20, help="Number of timed iterations")
    p.add_argument("--warmup", type=int, default=5, help="Warmup iterations")
    p.add_argument(
        "--mode",
        type=str,
        default="linear",
        choices=["linear", "matmul"],
        help="Use nn.Linear or explicit matmul",
    )
    return p.parse_args()


def synchronize():
    # For CUDA: torch.cuda.synchronize()
    # For XPU: torch.xpu.synchronize()
    if hasattr(torch, "xpu"):
        torch.xpu.synchronize()


def main():
    args = parse_args()

    assert torch.xpu.is_available(), "XPU is not available"

    device = torch.device("xpu")
    torch.manual_seed(0)

    M, N, K = args.M, args.N, args.K

    # A: [M, K], B: [K, N]
    A = torch.randn(M, K, device=device, dtype=torch.float32)
    B = torch.randn(K, N, device=device, dtype=torch.float32)

    if args.mode == "linear":
        # nn.Linear assumes [*, in_features], so we use A as [M, K]
        linear = nn.Linear(K, N, bias=False, device=device, dtype=torch.float32)
        with torch.no_grad():
            linear.weight.copy_(B.t().contiguous())

        def run():
            return linear(A)

    else:
        # Explicit matmul: [M, K] @ [K, N] = [M, N]
        def run():
            return A @ B

    # Warmup
    for _ in range(args.warmup):
        out = run()
        synchronize()

    # Timed runs
    times = []
    for _ in range(args.repeats):
        t0 = time.perf_counter()
        out = run()
        synchronize()
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000.0)  # ms

    avg_ms = sum(times) / len(times)
    # GEMM FLOPs: 2 * M * N * K
    flops = 2.0 * M * N * K
    gflops = (flops / (avg_ms / 1e3)) / 1e9

    print(f"[onednn-xpu] mode={args.mode}")
    print(f"M={M} N={N} K={K}")
    print(f"avg_time={avg_ms:.4f} ms | GFLOPs={gflops:.2f}")


if __name__ == "__main__":
    main()
