"""
    det_truncation_factor(q, lmin, L)

Truncation law for diagonal lines. Analysing isolated q-by-q blocks (no halo) and
taking the ratio of sums estimates `DET * det_truncation_factor(q, lmin, L)`, where
`L` is the mean length of the diagonal lines of length >= lmin in the full plot.
Exact on a plot with periodic indexing, up to O(q / K) otherwise. Needs q >= 2 lmin.
"""
det_truncation_factor(q, lmin, L) = 1 - lmin * (lmin - 1) * ((2q - 2lmin + 1) / L + 1) / q^2

"""
    lam_truncation_factor(q, vmin, TT)

Truncation law for vertical lines: the isolated-block ratio of sums estimates
`LAM * lam_truncation_factor(q, vmin, TT)`, with `TT` the trapping time (mean
length of the vertical lines of length >= vmin).
"""
lam_truncation_factor(q, vmin, TT) = 1 - vmin * (vmin - 1) / (q * TT)
