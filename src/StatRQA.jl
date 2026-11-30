"""
    StatRQA

Sampling-based recurrence quantification analysis with exact design-unbiasedness
and error control.

The recurrence plot is never stored. Quantifiers are ratios of counts of *local*
cell patterns (recurrent cell, cell on a diagonal line of length >= lmin, start of
such a line, ...). Random q-by-q blocks, each read together with a halo of
`lmin - 1` cells, give unbiased estimates of those counts, hence consistent ratio
estimators of the full-plot quantifiers with a computable standard error.
"""
module StatRQA

using LinearAlgebra, Random, Statistics

export RP, reference, RQACounts, sample_blocks, BlockSample, estimates, Estimate,
       mean_of_ratios, rqa, sample_moments, sample_moments_gpu, block_counts_gpu, Moments, det_truncation_factor, lam_truncation_factor,
       normal_quantile, diagonal_histogram, window_totals, line_entropy, entropy_bounds,
       sample_windows, jackknife

include("recurrence.jl")
include("reference.jl")
include("bitblocks.jl")
include("blocks.jl")
include("estimators.jl")
include("moments.jl")
include("windows.jl")
include("theory.jl")

# Implemented by the KernelAbstractions extension (load KernelAbstractions and a
# GPU package such as Metal or CUDA).
function sample_moments_gpu end
function block_counts_gpu end

end
