# StatRQA

Sampling-based recurrence quantification analysis with error control. Follow-up to
Froguel et al., *Efficient computation of recurrence quantification analysis via
microstates*, Appl. Math. Comput. 428 (2022) 127175.

The recurrence plot is never built. Random `q × q` blocks are read together with a
halo of `lmin - 1` cells, which makes the block counts exactly unbiased for the
full-plot counts. RR, DET, LAM, L and TT are then ratio estimators with standard
errors, and `rqa` samples until a requested tolerance is met.

```julia
using StatRQA
x = rand(1_000_000)

r = rqa(x, 0.1; tol = 0.005)          # DET and LAM to ±0.005 with 95% confidence
r.estimates.DET                        # value ± standard error
r.evals                                # distance evaluations used

s = sample_blocks(x, 0.1, 32, 10_000)  # fixed budget: 10 000 blocks of size 32
estimates(s)                           # RR, DET, LAM, L, TT

reference(x[1:20_000], 0.1)            # exact full-plot values, O(K^2)
```

## Non-local quantifiers

The line-length histogram is the second difference of window counts, which are
local. From windows of at most `n + 2` cells one gets an interval that provably
contains the line-length entropy:

```julia
W = sample_windows(x, 0.1, 24, 400_000; kmax = 14)          # unbiased window counts
jackknife(w -> entropy_bounds(w, 2, 12)[1], W)              # lower bound ± s.e.
jackknife(w -> entropy_bounds(w, 2, 12)[2], W)              # upper bound ± s.e.
jackknife(w -> -log(w[3] / w[2]), W)                        # sample entropy, m = 2

P = diagonal_histogram(x, 0.1)                              # exact histogram, O(K^2)
line_entropy(P), entropy_bounds(window_totals(P, 14), 2, 12)
```

## GPU

Load KernelAbstractions and a GPU package; the series decides where the work runs.
The kernel supports scalar series, `lmin = vmin = 2` and `q <= 30`. It was tested
on Metal only (which needs `Float32`); with CUDA.jl a `CuArray` should work the
same way but has not been run.

```julia
using StatRQA, KernelAbstractions, Metal
xd = MtlArray(Float32.(x))
estimates(sample_moments_gpu(xd, 0.1f0, 30, 1_000_000))
rqa(xd, 0.1f0; tol = 0.001, q = 30, sampler = sample_moments_gpu)
```

## Layout

| Path | Content |
|---|---|
| `src/` | the package: lazy recurrence plot, exact reference, block kernels, estimators, truncation law |
| `test/` | exactness tests: both theorems are checked as integer identities by exhaustive enumeration |
| `experiments/run.jl`, `experiments/locality.jl` | numerical experiments, one CSV per experiment in `results/` |
| `ext/` | GPU kernel (KernelAbstractions extension) |
| `bench/compare.jl` | accuracy and time against RecurrenceMicrostatesAnalysis.jl |
| `gpu/check.jl`, `gpu/bench.jl` | GPU kernel against the CPU kernel (exact equality), and the CPU/GPU benchmark |
| `paper/` | LaTeX draft (`main.tex`), figure script (`figures.py`) |

## Reproduce

```sh
julia -t auto --project=. -e 'using Pkg; Pkg.test()'
julia -t auto --project=experiments experiments/run.jl
julia -t auto --project=experiments experiments/locality.jl
julia -t auto --project=bench bench/compare.jl
julia -t auto --project=gpu gpu/check.jl && julia -t auto --project=gpu gpu/bench.jl
.venv/bin/python paper/figures.py
cd paper && tectonic main.tex
```

## Earlier CUDA prototype

`legacy-cuda/` holds the original 2022 CUDA implementation of the statistical RQA
(laminarity only, isolated blocks of size 200) with its report and timing data. It
is kept for reference; the kernel in `ext/` supersedes it.
