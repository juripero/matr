"""ROCm benchmark for Example 2.1. Real GPU only. See README.md."""

import argparse
import csv
import json
import math
import os
import random
import statistics as stats
import sys
from pathlib import Path

import torch

from reference import pair_products
from verify import DTYPES, LIMITS, errors, gpu_info, reference64, verify


def sample(operations, warmup, rounds, inner, seed):
    """Resident inputs, current stream. Interleaved batches with GPU events."""
    rng = random.Random(seed)
    names = list(operations)
    for name in names:
        for i in range(warmup):
            operations[name](i)
    torch.cuda.synchronize()
    events = {name: [] for name in names}
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    end.record()
    end.synchronize()
    for j in range(rounds):
        rng.shuffle(names)
        for name in names:
            op = operations[name]
            start.record()
            for i in range(inner):
                op(j * inner + i)
            end.record()
            end.synchronize()
            elapsed = start.elapsed_time(end) * 1000 / inner
            if elapsed <= 0:
                raise RuntimeError("GPU event timer had insufficient resolution. Increase --inner.")
            events[name].append(elapsed)
    return events


def check_result(name, value, ref, dtype):
    rel, absmax = errors(value, ref)
    cols = [errors(value[:, i], ref[:, i])[0] for i in range(ref.shape[1])]
    worst = max(cols)
    if not (math.isfinite(rel) and rel <= LIMITS[dtype] and worst <= LIMITS[dtype] * 2):
        raise RuntimeError(
            f"{name} failed correctness: relative L2 {rel}, worst column {worst}, max absolute {absmax}"
        )
    return rel, worst, absmax


def measurements(n, w, dt, opt):
    from kernels import Plan

    torch.manual_seed(opt.seed)
    dtype = DTYPES[dt]
    # Same weights and four rotating input panels for every method at this shape.
    x = torch.randn((n, n), device="cuda", dtype=dtype)
    ys = [torch.randn((n, w), device="cuda", dtype=dtype) for _ in range(4)]
    out = torch.empty_like(ys[0])
    classic = n * n * w
    pairs = pair_products(n) * (w // 2)
    print(
        f"\nN={n}, W={w}, {dt} | logical products: {classic:,} direct, {pairs:,} paired", flush=True
    )
    ref = reference64(x, ys[0])
    for tile in opt.tiles:
        p = Plan(x, w, tile)
        p.prepare()
        ops = {
            "torch.mm": lambda i: torch.mm(x, ys[i % 4], out=out),
            "direct": lambda i, p=p: p.direct(ys[i % 4]),
            "paper_once": lambda i, p=p: p.paper(ys[i % 4]),
            "paper_cached": lambda i, p=p: p.paper(ys[i % 4], True),
            "prepare": lambda i, p=p: p.prepare(),
        }
        acc = {
            name: check_result(name, op(0), ref, dt)
            for name, op in ops.items()
            if name != "prepare"
        }
        t = sample(ops, opt.warmup, opt.rounds, opt.inner, opt.seed)
        med = {k: stats.median(v) for k, v in t.items()}
        diff = med["torch.mm"] - med["paper_cached"]
        crossing = math.floor(med["prepare"] / diff) + 1 if diff > 0 else None
        print(
            f"  T={tile} | scratch {p.workspace_bytes / 2**20:.1f} MiB | "
            f"prepare {med['prepare']:.2f} us | cached first win vs torch.mm = "
            f"{str(crossing) if crossing else 'no finite reuse'}"
        )
        for name in ["torch.mm", "direct", "paper_once", "paper_cached", "prepare"]:
            tm = med[name]
            speed = med["torch.mm"] / tm if name != "prepare" else None
            rel, worst, absmax = acc.get(name, (None, None, None))
            amort = tm + med["prepare"] / opt.reuse if name == "paper_cached" else tm
            q = stats.quantiles(t[name], n=4, method="inclusive")
            if speed is not None:
                extra = f"  amortized({opt.reuse})={amort:.2f} us" if name == "paper_cached" else ""
                print(
                    f"    {name:<13} {tm:9.2f} us   {speed:6.3f}x vs torch.mm   rel_L2={rel:.3g}{extra}",
                    flush=True,
                )
            yield {
                "n": n,
                "width": w,
                "dtype": dt,
                "tile": tile,
                "method": name,
                "median_us": tm,
                "q25_us": q[0],
                "q75_us": q[2],
                "speedup_over_torch": speed,
                "speedup_over_direct": med["direct"] / tm if speed else None,
                "amortized_speedup_over_torch": med["torch.mm"] / amort if speed else None,
                "useful_x_GBps": x.numel() * x.element_size() / (tm * 1e3) if speed else None,
                "relative_l2": rel,
                "max_column_relative_l2": worst,
                "max_abs": absmax,
                "logical_products": (pairs if name.startswith("paper") else classic)
                if speed
                else 0,
                "reuse": opt.reuse,
                "amortized_us": amort if speed else None,
                "cached_break_even_calls_vs_torch": crossing if name == "paper_cached" else None,
                "triton_plan_scratch_bytes": p.workspace_bytes if name != "torch.mm" else None,
                "samples_us": json.dumps(t[name]),
            }
        del ops, p


def parse():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--sizes", type=int, nargs="+", default=[1024, 4096, 8192])
    a.add_argument("--widths", type=int, nargs="+", default=[2, 4, 8])
    a.add_argument("--dtypes", nargs="+", choices=list(DTYPES), default=["bf16"])
    a.add_argument("--tiles", nargs="+", type=int, choices=(16, 32, 64), default=[32])
    a.add_argument("--gpu", type=int, default=0)
    a.add_argument("--warmup", type=int, default=10)
    a.add_argument("--rounds", type=int, default=15)
    a.add_argument("--inner", type=int, default=20)
    a.add_argument("--seed", type=int, default=73)
    a.add_argument("--reuse", type=int, default=100)
    a.add_argument("--csv", type=Path, default=Path("r9700.csv"))
    a.add_argument(
        "--skip-smoke", action="store_true", help="still check all timed shapes against FP64"
    )
    x = a.parse_args()
    if any(not 1 <= n <= 32768 for n in x.sizes):
        a.error("N must be 1..32768")
    if any(not 2 <= q <= 32 or q % 2 for q in x.widths):
        a.error("width must be even, between 2 and 32")
    if min(x.warmup, x.inner, x.reuse) < 1 or x.rounds < 3:
        a.error("positive warmup, inner, reuse and at least 3 rounds required")
    if os.environ.get("TRITON_INTERPRET") == "1":
        a.error("unset TRITON_INTERPRET for GPU timings")
    if x.csv.suffix.lower() != ".csv":
        a.error("choose a .csv path")
    return x


@torch.no_grad()
def main():
    opt = parse()
    info = gpu_info(opt.gpu)
    if not opt.skip_smoke:
        verify("cuda", opt.tiles, opt.dtypes)
    opt.csv.parent.mkdir(parents=True, exist_ok=True)
    meta = opt.csv.with_suffix(".json")
    meta.write_text(
        json.dumps(
            {"environment": info, "command": sys.argv, "options": vars(opt)}, default=str, indent=2
        )
    )
    with opt.csv.open("w", newline="") as f:
        writer = None
        for n in opt.sizes:
            for width in opt.widths:
                for dtype in opt.dtypes:
                    for row in measurements(n, width, dtype, opt):
                        if writer is None:
                            writer = csv.DictWriter(f, fieldnames=row.keys())
                            writer.writeheader()
                        writer.writerow(row)
                        f.flush()
    print(f"Wrote {opt.csv} and {meta}")


if __name__ == "__main__":
    main()
