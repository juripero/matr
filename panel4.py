"""Small four-vector model of the recovery and layout mechanism of Appendix A.

This is a finite parameter choice of our own, not the asymptotic construction.
Works on PyTorch CPU or ROCm. For verification. Optional timing measures the entire eager computation.
"""

import argparse
import itertools
import statistics

import torch

# Four complementary pairs of affine hyperplanes in {0,1}^3. Each contains
# 4 digit positions. Distinct noncomplementary sets intersect in 2 positions.
C = [tuple(i for i in range(8) if (i & (1 + h // 2)).bit_count() % 2 == h % 2) for h in range(8)]
R = [tuple(i for i in range(8) if i not in c) for c in C]
assert len(set(C)) == 8 and all(len(c) == 4 for c in C)


def schedule():
    # Stored vertex h: use its own layout h for column 0. For column b+1
    # recover block h as the sum on edge (h,g) minus vertex g, g=h xor 2^b.
    # Entries are (layout, RHS column, sign in final recovery).
    for h in range(8):
        yield (h,), [(h, 0, 1)] + [(h ^ (1 << b), b + 1, -1) for b in range(3)]
    for h in range(8):
        for b in range(3):
            g = h ^ (1 << b)
            if h < g:
                yield (h, g), [(h, b + 1, 1), (g, b + 1, 1)]


def products(p):
    # Every directed (j,h) correction uses p^(8-|Cj minus Ch|) products.
    n = 0
    for _, uses in schedule():
        n += p**8
        for (j, _, _), (h, _, _) in itertools.permutations(uses, 2):
            n += p ** (8 - len(set(C[j]) - set(C[h])))
    return n


def strip(X, Y, p):
    # X is [s,8s], Y is [8s,4]. Split into eight adjacent square blocks.
    s = p**4
    blocks = []
    for h in range(8):
        axes = R[h] + C[h]
        a = X[:, h * s : (h + 1) * s].reshape([p] * 8)
        blocks.append(a.permute([axes.index(i) for i in range(8)]))
    out = X.new_zeros((s, 4))
    for ids, uses in schedule():
        a = blocks[ids[0]]
        if len(ids) == 2:
            a = a + blocks[ids[1]]
        vectors = {}
        total = None
        for h, col, _ in uses:
            v = Y[h * s : (h + 1) * s, col].reshape([p if d in C[h] else 1 for d in range(8)])
            vectors[h] = v
            total = v if total is None else total + v
        weighted = a * total
        for j, col, sign in uses:
            result = weighted.sum(C[j])
            for h, v in vectors.items():
                if h == j:
                    continue
                free = tuple(d for d in C[j] if d not in C[h])
                # Free digits are summed BEFORE multiplying by the other vector.
                cross = a.sum(free, keepdim=True) * v
                result = result - cross.sum(C[j])
            out[:, col].add_(result.reshape(s), alpha=sign)
    return out


def panel(X, Y, p):
    s = p**4
    if X.shape[0] % s or X.shape[1] != 8 * s or Y.shape != (8 * s, 4):
        raise ValueError("need X[m*s,8*s] and Y[8*s,4] where s=p**4")
    return torch.cat([strip(block, Y, p) for block in X.split(s, dim=0)])


@torch.no_grad()
def run(device, p, square, seed, timing=False):
    s = p**4
    m = 8 if square else 1
    torch.manual_seed(seed)
    for exact in (True, False):

        def generate(*size, exact=exact):
            if exact:
                return torch.randint(-3, 4, size, device=device).to(torch.float64)
            return torch.randn(size, device=device)

        X = generate(m * s, 8 * s)
        Y = generate(8 * s, 4)
        ref = X.double() @ Y.double()
        got = panel(X, Y, p).double()
        err = (got - ref).norm() / ref.norm().clamp_min(1e-30)
        print(
            f"{device} {m * s}x{8 * s} by {8 * s}x4  integer_input={exact}  relative_L2={err.item():.4g}"
        )
        if exact:
            assert torch.equal(got, ref)
        else:
            assert err.item() < 1e-4
    a, b = m * products(p), m * 32 * s * s
    print(
        f"Bilinear products including corrections: {a:,} vs {b:,} ({100 * (a / b - 1):+.2f}% vs direct)"
    )
    print("PASS. Eager proof-of-concept.")
    if timing:
        from benchmark import sample

        timing_ops = {"panel4": lambda _: panel(X, Y, p), "torch.mm": lambda _: torch.mm(X, Y)}
        times = sample(timing_ops, warmup=2, rounds=7, inner=1, seed=seed)
        fast, base = [statistics.median(times[k]) for k in timing_ops]
        print(
            f"FP32 eager, including allocations and launch gaps | panel4 {fast:.2f} us | "
            f"torch.mm {base:.2f} us | speedup {base / fast:.5f}x"
        )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    a.add_argument("--p", type=int, choices=[2, 3, 4, 5, 6, 7, 8], default=4)
    a.add_argument("--square", action="store_true", help="8 strips instead of 1")
    a.add_argument("--seed", type=int, default=32)
    a.add_argument("--gpu", type=int, default=0)
    a.add_argument("--time", action="store_true", help="also time eager FP32 on a GPU")
    args = a.parse_args()
    if args.time and args.device != "cuda":
        a.error("GPU timing requires --device cuda (including on ROCm)")
    if args.device == "cuda":
        if not torch.cuda.is_available():
            a.error("no PyTorch GPU. See README.md for ROCm setup")
        torch.cuda.set_device(args.gpu)
        if not torch.version.hip:
            torch.backends.cuda.matmul.allow_tf32 = False
        print(torch.cuda.get_device_name(args.gpu), torch.__version__, torch.version.hip)
    run(args.device, args.p, args.square, args.seed, args.time)
