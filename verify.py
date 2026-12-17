"""Compare the actual Triton kernels against independent reference products."""

import argparse
import os

import torch

from reference import exact_checks

DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
# Relative Frobenius norm gates for normal random inputs. Not universal guarantees.
LIMITS = {"fp32": 1.0e-4, "fp16": 2.0e-3, "bf16": 1.5e-2}


def errors(got, ref):
    residual = got.double() - ref
    return (float(residual.norm() / ref.norm().clamp_min(1e-30)), float(residual.abs().max()))


def reference64(x, y):
    # Cast the actual, already quantized inputs. Avoid a full FP64 copy of X.
    yy = y.double()
    return torch.cat([xx.double() @ yy for xx in x.split(512)])


def gpu_info(device=0):
    if not torch.cuda.is_available():
        raise RuntimeError(
            "No GPU visible to PyTorch. On Radeon install the matched ROCm PyTorch + Triton packages. See README.md."
        )
    torch.cuda.set_device(device)
    # The benchmark compares FP32 products without permitting NVIDIA TF32.
    if torch.version.hip is None:
        torch.backends.cuda.matmul.allow_tf32 = False
    import triton

    prop = torch.cuda.get_device_properties(device)
    info = {
        "torch": str(torch.__version__),
        "triton": str(triton.__version__),
        "hip": str(torch.version.hip),
        "cuda": str(torch.version.cuda),
        "device": device,
        "name": prop.name,
        "arch": getattr(prop, "gcnArchName", str((prop.major, prop.minor))),
        "memory_bytes": prop.total_memory,
    }
    print(info, flush=True)
    return info


@torch.no_grad()
def verify(device, tiles, dtypes, stress=False):
    from kernels import Plan

    torch.manual_seed(73)
    worst = {}
    count = 0
    for t in tiles:
        for n, w in ((1, 2), (t - 1, 4), (2 * t, 2), (4 * t + 3, 6), (6 * t, 8)):
            # Small integers and exact products. Check cached state across RHS changes.
            x = torch.randint(-3, 4, (n, n), device=device).float()
            plan = Plan(x, w, t)
            plan.prepare()
            for _ in range(2):
                y = torch.randint(-4, 5, (n, w), device=device).float()
                ref = reference64(x, y)
                for name, call in [
                    ("once", plan.paper),
                    ("cached", lambda b, plan=plan: plan.paper(b, True)),
                    ("direct", plan.direct),
                ]:
                    got = call(y)
                    if not torch.equal(got.double(), ref):
                        raise AssertionError((t, n, w, name, errors(got, ref)))
                    count += 1
        for dt in dtypes:
            for n, w in ((2 * t + 1, 2), (6 * t, 4)):
                x = torch.randn((n, n), device=device).to(DTYPES[dt])
                y = torch.randn((n, w), device=device).to(DTYPES[dt])
                ref = reference64(x, y)
                plan = Plan(x, w, t)
                plan.prepare()
                for name, call in [
                    ("once", plan.paper),
                    ("cached", lambda b, plan=plan: plan.paper(b, True)),
                    ("direct", plan.direct),
                ]:
                    rel, absolute = errors(call(y), ref)
                    worst[dt] = max(rel, worst.get(dt, 0.0))
                    if not rel <= LIMITS[dt]:
                        raise AssertionError((t, n, w, dt, name, rel, absolute))
                    count += 1
    print(
        "PASS",
        count,
        "kernel comparisons. Worst random relative L2 by input dtype",
        worst,
        flush=True,
    )
    if stress:
        # Cancellation test. The small column competes with a 10,000x larger RHS.
        n = 257
        x = torch.randn((n, n), device=device)
        y = torch.randn((n, 2), device=device)
        y[:, 1] *= 1e4
        p = Plan(x, 2, tiles[0])
        ref = reference64(x, y)
        for label, op in [("direct", p.direct), ("paper", p.paper)]:
            res = op(y)
            print(
                "Stress (diagnostic only)",
                label,
                "relative L2 per column",
                [errors(res[:, i], ref[:, i])[0] for i in range(2)],
            )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    a.add_argument("--gpu", type=int, default=0)
    a.add_argument("--tiles", nargs="+", type=int, choices=[16, 32, 64], default=[16, 32, 64])
    a.add_argument("--dtypes", nargs="+", choices=list(DTYPES), default=list(DTYPES))
    args = a.parse_args()
    if args.device == "cpu":
        os.environ["TRITON_INTERPRET"] = "1"
    elif os.getenv("TRITON_INTERPRET") == "1":
        a.error("Unset TRITON_INTERPRET for GPU tests")
    else:
        gpu_info(args.gpu)
    exact_checks()
    verify(args.device, args.tiles, args.dtypes, True)
