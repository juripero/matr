# Thin matrix multiplication on the AMD Radeon AI PRO R9700

**The two-column identity works.** It shares scalar multiplications between two output columns. The included CPU experiments confirm the algebra. The GPU speedup is still an open question. No GPU was available when these results were collected.

## Quick run on your R9700

Use a Linux environment with [AMD's matched ROCm PyTorch and Triton packages](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/native_linux/install-pytorch.html). In the extracted thin_r9700 folder run

```bash
python benchmark.py --sizes 4096 8192 --widths 2 --dtypes bf16 --tiles 32 --warmup 5 --rounds 7 --inner 10
```

This runs correctness checks, then times the GPU and writes r9700.csv and r9700.json in the current directory. Use a different --csv path to keep previous runs. ROCm uses PyTorch's cuda device name. The startup line should identify the R9700, gfx1201 and a HIP version. Use --gpu 1 for the second visible device.

Compare paper_once against torch.mm when weights change. For fixed weights compare paper_cached and review amortized_speedup_over_torch, which charges one preparation per 100 calls by default. Values above 1 mean faster. The direct Triton control uses the same pairwise approach to tiling with conventional arithmetic. GPU events cover warmed-up calls on resident inputs, including launch gaps, with four rotating right-hand sides. The benchmark reports medians, quartiles, full samples and errors against FP64. It excludes compilation, host transfers and initial allocation. It does not flush caches.

## What the paper does

[Przemysław Uznański, Thin Matrix Multiplication in O(N²) Time, 16 December 2026](https://github.com/izulin/thinmatmul/blob/e922bf6c181bb0025560e58036aafc817cf1a327/main.pdf), Example 2.1, page 5.

For a matrix M and vectors a and b, form P[i,j] = M[i,j] × (a[j] + b[i]). One set of products gives two matrix-vector results.

- Sum each row of P and subtract b[i] times the corresponding row sum of M to get Ma.
- Sum each column of P and subtract a[j] times the corresponding column sum of M to get Mᵀb.

For each block row [A B], split the input columns into [x; u] and [y; v]. Apply this trick to A with (x,v), Bᵀ with (y,u), and A+Bᵀ with (y,v). Combining the answers gives Ax+Bu and Ay+Bv. See reference.py for the direct translation.

For two columns and s = ceil(N/2), this costs 6(s² + 2s) logical products versus 2N². It trades multiplications for additions, transposes, reductions and intermediate storage. The same weight data must still be read. At N=8192 the BF16 weights alone occupy 128 MiB. For tile 32 the cached Triton path additionally writes and reads 16 MiB of partial sums per direction. Actual memory traffic depends on caching. A lower product count can still lead to a slower kernel.

The headline result is O(N²) field operations for N × N times N × N^β with fixed β below 1/2. The general proof uses extremely large blocks. These experiments check finite constructions only. In benchmark.py, widths 4 and up repeat the two-column method. The separate panel4.py is my small four-column adaptation of the layout and recovery ideas from Appendix A. It combines eight blocks and twelve pairwise sums, using a distinct layout for each block. Its eager implementation is intended to inspect the math.

## Other entry points

```bash
python reference.py
python verify.py --device cpu
python verify.py --device cuda
python panel4.py --device cuda --square --p 4 --time
```

The CPU reference and four-column experiment need only PyTorch. The kernel checks also use Triton. compile_check.py is optional and uses Triton 3.5.1 internal APIs. In kernels.py, a Plan reuses its output and scratch on one stream. Clone outputs you need to keep. Re-run prepare() after any weight change before using cached mode. Inputs must be contiguous, square X and matching Y with even width. This is an inference experiment without autograd.

See RESULTS.md and results/ for all existing measurements and counts.
