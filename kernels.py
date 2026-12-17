"""Two-column contraction from Ex. 2.1, plus an ordinary two-RHS control.

Inputs X[N,N], Y[N,W] contiguous. W is even. Kernels handle odd N by
implicit zero padding. Workspaces are reused, so a Plan is single-stream.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _tiles(
    X,
    Y,
    Partial,
    Sums,
    N: tl.constexpr,
    W: tl.constexpr,
    T: tl.constexpr,
    PRODUCTS: tl.constexpr,
    STATS: tl.constexpr,
):
    # Each program owns one T x T tile in each of A and B^T.
    S: tl.constexpr = (N + 1) // 2
    K: tl.constexpr = (S + T - 1) // T
    bi, bj = tl.program_id(0), tl.program_id(1)
    pid = tl.program_id(2)
    h, col = pid % 2, (pid // 2) * 2
    i = bi * T + tl.arange(0, T)
    j = bj * T + tl.arange(0, T)
    ri, rj = h * S + i, h * S + j
    a = tl.load(
        X + ri[:, None] * N + j[None, :],
        (ri[:, None] < N) & (i[:, None] < S) & (j[None, :] < S),
        0.0,
    ).to(tl.float32)
    # Both global reads are row major. Transpose in registers / shared memory.
    bt = tl.trans(
        tl.load(
            X + rj[:, None] * N + S + i[None, :],
            (rj[:, None] < N) & (j[:, None] < S) & (S + i[None, :] < N),
            0.0,
        )
    ).to(tl.float32)
    stride: tl.constexpr = K * S
    row = bj * S + i
    column = bi * S + j
    if PRODUCTS:
        x = tl.load(Y + j * W + col, j < S, 0.0).to(tl.float32)
        y = tl.load(Y + j * W + col + 1, j < S, 0.0).to(tl.float32)
        u = tl.load(Y + (S + i) * W + col, S + i < N, 0.0).to(tl.float32)
        v = tl.load(Y + (S + i) * W + col + 1, S + i < N, 0.0).to(tl.float32)
        p = a * (x[None, :] + v[:, None])
        q = bt * (y[None, :] + u[:, None])
        r = (a + bt) * (y[None, :] + v[:, None])
        out = Partial + pid * 4 * stride
        tl.store(out + row, tl.sum(p, 1), i < S)
        tl.store(out + stride + column, tl.sum(q, 0), j < S)
        tl.store(out + 2 * stride + row, tl.sum(r - q, 1), i < S)
        tl.store(out + 3 * stride + column, tl.sum(r - p, 0), j < S)
    if STATS:
        # Only the first pair writes. The second kernel is the global barrier.
        if pid < 2:
            sums = Sums + h * 4 * stride
            tl.store(sums + row, tl.sum(a, 1), i < S)
            tl.store(sums + stride + row, tl.sum(bt, 1), i < S)
            tl.store(sums + 2 * stride + column, tl.sum(a, 0), j < S)
            tl.store(sums + 3 * stride + column, tl.sum(bt, 0), j < S)


@triton.jit
def _finish(
    P,
    Stats,
    Y,
    Out,
    N: tl.constexpr,
    W: tl.constexpr,
    T: tl.constexpr,
    R: tl.constexpr,
    CACHED: tl.constexpr,
):
    S: tl.constexpr = (N + 1) // 2
    K: tl.constexpr = (S + T - 1) // T
    D: tl.constexpr = K * S
    pid = tl.program_id(1)
    h, col = pid % 2, (pid // 2) * 2
    i = tl.program_id(0) * R + tl.arange(0, R)
    k = tl.arange(0, triton.next_power_of_2(K))
    idx = k[:, None] * S + i[None, :]
    mask = (i[None, :] < S) & (k[:, None] < K)
    pp = P + pid * 4 * D
    p = tl.sum(tl.load(pp + idx, mask, 0.0), 0)
    q = tl.sum(tl.load(pp + D + idx, mask, 0.0), 0)
    rq = tl.sum(tl.load(pp + 2 * D + idx, mask, 0.0), 0)
    rp = tl.sum(tl.load(pp + 3 * D + idx, mask, 0.0), 0)
    if CACHED:
        st = Stats + h * 4 * S
        ar = tl.load(st + i, i < S, 0.0)
        br = tl.load(st + S + i, i < S, 0.0)
        ac = tl.load(st + 2 * S + i, i < S, 0.0)
        bc = tl.load(st + 3 * S + i, i < S, 0.0)
    else:
        st = Stats + h * 4 * D
        ar = tl.sum(tl.load(st + idx, mask, 0.0), 0)
        br = tl.sum(tl.load(st + D + idx, mask, 0.0), 0)
        ac = tl.sum(tl.load(st + 2 * D + idx, mask, 0.0), 0)
        bc = tl.sum(tl.load(st + 3 * D + idx, mask, 0.0), 0)
    x = tl.load(Y + i * W + col, i < S, 0.0).to(tl.float32)
    y = tl.load(Y + i * W + col + 1, i < S, 0.0).to(tl.float32)
    u = tl.load(Y + (S + i) * W + col, S + i < N, 0.0).to(tl.float32)
    v = tl.load(Y + (S + i) * W + col + 1, S + i < N, 0.0).to(tl.float32)
    first = (p - v * ar) + (q - y * bc)
    second = ((rq - v * (ar + br)) + u * br) + ((rp - y * (ac + bc)) + x * ac)
    dst = Out + (h * S + i) * W + col
    valid = (i < S) & (h * S + i < N)
    tl.store(dst, first, valid)
    tl.store(dst + 1, second, valid)


@triton.jit
def _direct(X, Y, P, N: tl.constexpr, W: tl.constexpr, T: tl.constexpr):
    # Conventional control, same tile area, same input, FP32 products and sums.
    K: tl.constexpr = (N + 2 * T - 1) // (2 * T)
    i = tl.program_id(0) * T + tl.arange(0, T)
    j = tl.program_id(1) * (2 * T) + tl.arange(0, 2 * T)
    pair = tl.program_id(2)
    a = tl.load(X + i[:, None] * N + j[None, :], (i[:, None] < N) & (j[None, :] < N), 0.0).to(
        tl.float32
    )
    x = tl.load(Y + j * W + 2 * pair, j < N, 0.0).to(tl.float32)
    y = tl.load(Y + j * W + 2 * pair + 1, j < N, 0.0).to(tl.float32)
    z = P + (2 * pair * K + tl.program_id(1)) * N + i
    tl.store(z, tl.sum(a * x[None, :], 1), i < N)
    tl.store(z + K * N, tl.sum(a * y[None, :], 1), i < N)


@triton.jit
def _direct_finish(P, Out, N: tl.constexpr, W: tl.constexpr, T: tl.constexpr, R: tl.constexpr):
    K: tl.constexpr = (N + 2 * T - 1) // (2 * T)
    i = tl.program_id(0) * R + tl.arange(0, R)
    col = tl.program_id(1)
    k = tl.arange(0, triton.next_power_of_2(K))
    z = P + (col * K + k[:, None]) * N + i[None, :]
    v = tl.load(z, (k[:, None] < K) & (i[None, :] < N), 0.0)
    tl.store(Out + i * W + col, tl.sum(v, 0), i < N)


class Plan:
    """Inference only. The output is overwritten on each call. Clone to retain it."""

    def __init__(self, X, width=2, tile=32):
        if X.ndim != 2 or X.shape[0] != X.shape[1] or not X.is_contiguous():
            raise ValueError("X must be contiguous and square")
        if X.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError("expected fp16/bf16/fp32")
        if not (
            1 <= X.shape[0] <= 32768
            and 2 <= width <= 32
            and width % 2 == 0
            and tile in (16, 32, 64)
        ):
            raise ValueError("N=1..32768, even width=2..32, tile=16,32,64")
        n = X.shape[0]
        s = (n + 1) // 2
        k = triton.cdiv(s, tile)
        if 4 * k * s * width >= 2**31:
            raise ValueError("partial offsets exceed 32-bit range")
        self.x, self.n, self.w, self.t = X, n, width, tile
        self.grid = (k, k, width)
        self.dg = (triton.cdiv(n, tile), k, width // 2)
        self.r = min(32, max(4, 4096 // triton.next_power_of_2(k)))
        self.fg = (triton.cdiv(s, self.r), width)
        self.dfg = (triton.cdiv(n, self.r), width)
        args = {"dtype": torch.float32, "device": X.device}
        self.p = torch.empty((width, 4, k, s), **args)
        self.stats = torch.empty((2, 4, k, s), **args)
        self.cache = torch.empty((2, 4, s), **args)
        self.out = X.new_empty((n, width))
        self.ready = False
        self.warps = 2 if tile <= 32 else 4

    @property
    def workspace_bytes(self):
        return sum(a.numel() * a.element_size() for a in (self.p, self.stats, self.cache))

    def prepare(self):
        """Calculate X-dependent corrections once. Repeat after changing X."""
        _tiles[(self.grid[0], self.grid[1], 2)](
            self.x,
            self.out,
            self.p,
            self.stats,
            self.n,
            self.w,
            self.t,
            False,
            True,
            num_warps=self.warps,
        )
        torch.sum(self.stats, dim=2, out=self.cache)
        self.ready = True
        return self.cache

    def _check(self, y):
        if (
            y.shape != self.out.shape
            or y.dtype != self.x.dtype
            or y.device != self.x.device
            or not y.is_contiguous()
        ):
            raise ValueError("Y must be contiguous [N,width], same device and dtype as X")

    def paper(self, y, cached=False):
        self._check(y)
        if cached and not self.ready:
            raise RuntimeError("call prepare() before cached mode")
        _tiles[self.grid](
            self.x,
            y,
            self.p,
            self.stats,
            self.n,
            self.w,
            self.t,
            True,
            not cached,
            num_warps=self.warps,
            enable_fp_fusion=False,
        )
        _finish[self.fg](
            self.p,
            self.cache if cached else self.stats,
            y,
            self.out,
            self.n,
            self.w,
            self.t,
            self.r,
            cached,
            num_warps=2,
        )
        return self.out

    def direct(self, y):
        self._check(y)
        _direct[self.dg](self.x, y, self.p, self.n, self.w, self.t, num_warps=self.warps)
        _direct_finish[self.dfg](self.p, self.out, self.n, self.w, self.t, self.r, num_warps=2)
        return self.out
