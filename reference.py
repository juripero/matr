"""Readable PyTorch implementation of the circuit on p. 5, Example 2.1."""

import torch


def dual(M, a, b):
    """Compute M @ a and M.T @ b using one common matrix of products."""
    P = M * (a[None, :] + b[:, None])
    return P.sum(1) - M.sum(1) * b, P.sum(0) - M.sum(0) * a


def two_columns(X, Y):
    n = X.shape[0]
    if X.shape != (n, n) or Y.shape != (n, 2):
        raise ValueError("need [N,N] and [N,2]")
    if n % 2:
        X = torch.nn.functional.pad(X, (0, 1, 0, 1))
        Y = torch.nn.functional.pad(Y, (0, 0, 0, 1))
    s = X.shape[0] // 2
    (x, y), (u, v) = Y[:s].T, Y[s:].T
    blocks = []
    for H in X.split(s, dim=0):
        A, B = H.split(s, dim=1)
        ax, atv = dual(A, x, v)
        bty, bu = dual(B.T, y, u)
        fwd, rev = dual(A + B.T, y, v)
        blocks.append(torch.stack((ax + bu, (fwd - bty) + (rev - atv)), dim=1))
    return torch.cat(blocks, dim=0)[:n]


def pair_products(n):
    s = (n + 1) // 2
    return 6 * (s * s + 2 * s)


def exact_checks():
    # Exhaust all basis pairs. Bilinearity makes this a full test for each size.
    for n in (1, 2, 3, 4):
        for X in torch.eye(n * n, dtype=torch.int64).view(-1, n, n):
            for Y in torch.eye(n * 2, dtype=torch.int64).view(-1, n, 2):
                if not torch.equal(two_columns(X, Y), X @ Y):
                    raise AssertionError((n, X, Y))
    gen = torch.Generator().manual_seed(195)
    for n in (5, 7, 16, 31, 128, 257):
        X = torch.randint(-9, 10, (n, n), generator=gen)
        Y = torch.randint(-9, 10, (n, 2), generator=gen)
        assert torch.equal(two_columns(X, Y), X @ Y)
    print("PASS 200 exact integer basis pairs and 6 integer random cases")


if __name__ == "__main__":
    exact_checks()
