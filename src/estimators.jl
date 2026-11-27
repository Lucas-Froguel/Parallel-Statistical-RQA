"""
Point estimate with its estimated standard error.
"""
struct Estimate
    value::Float64
    se::Float64
end
Base.show(io::IO, e::Estimate) = print(io, round(e.value; sigdigits=6), " ± ", round(e.se; sigdigits=3))

"""
    normal_quantile(p)

Quantile of the standard normal distribution (Acklam's rational approximation,
relative error below 1.2e-9).
"""
function normal_quantile(p::Real)
    0 < p < 1 || throw(DomainError(p))
    a = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00)
    b = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00)
    pl = 0.02425
    if p < pl
        t = sqrt(-2log(p))
        return (((((c[1]t + c[2])t + c[3])t + c[4])t + c[5])t + c[6]) /
               ((((d[1]t + d[2])t + d[3])t + d[4])t + 1)
    elseif p <= 1 - pl
        t = p - 0.5; r = t^2
        return (((((a[1]r + a[2])r + a[3])r + a[4])r + a[5])r + a[6]) * t /
               (((((b[1]r + b[2])r + b[3])r + b[4])r + b[5])r + 1)
    else
        return -normal_quantile(1 - p)
    end
end

# Ratio of sums with the linearisation (delta-method) standard error.
function _ratio(num::AbstractVector{<:Real}, den::AbstractVector{<:Real})
    n = length(num)
    sd = sum(den)
    sd == 0 && return Estimate(NaN, Inf)
    r = sum(num) / sd
    n < 2 && return Estimate(r, Inf)
    ss = 0.0
    @inbounds for s in 1:n
        ss += (num[s] - r * den[s])^2
    end
    return Estimate(r, sqrt(n / (n - 1) * ss) / sd)
end

"""
    estimates(s::BlockSample) -> NamedTuple of Estimate

Ratio-of-sums estimators of `RR, DET, LAM, L, TT` with standard errors.
For a halo sample drawn with `extended = true` these are consistent for the
full-plot values whatever the block size.
"""
function estimates(s::BlockSample)
    C = s.C
    n = length(s)
    B = @view C[1, :]
    npos = s.extended ? (s.K + s.q - 1)^2 : (s.K - s.q + 1)^2
    scale = s.extended ? npos / (s.q^2 * s.K^2) : 1 / s.q^2
    rr = Estimate(mean(B) * scale, n > 1 ? std(B) / sqrt(n) * scale : Inf)
    return (RR = rr,
            DET = _ratio(@view(C[2, :]), B),
            LAM = _ratio(@view(C[4, :]), B),
            L = _ratio(@view(C[2, :]), @view(C[3, :])),
            TT = _ratio(@view(C[4, :]), @view(C[5, :])))
end

"""
    mean_of_ratios(s::BlockSample) -> (DET, LAM)

Average of the per-block quantifiers over blocks with at least one recurrent cell:
the estimator of the original statistical RQA.
"""
function mean_of_ratios(s::BlockSample)
    C = s.C
    keep = findall(>(0), @view C[1, :])
    isempty(keep) && return (DET = NaN, LAM = NaN)
    return (DET = mean(C[2, k] / C[1, k] for k in keep),
            LAM = mean(C[4, k] / C[1, k] for k in keep))
end

"""
    rqa(x, ε; tol=0.01, δ=0.05, relative=false, targets=(:DET, :LAM), q=32,
        n0=256, maxblocks=2^24, lmin=2, vmin=2, theiler=1, rng) -> NamedTuple

Estimate the quantifiers to a requested tolerance. Blocks are drawn in batches that
double the sample; sampling stops at the first look `k` at which every target has
half-width `z_k * se <= tol` (or `<= tol * |estimate|` when `relative`). The look
`k` uses level `δ / (k (k + 1) m)` for `m` targets, so that the error probability
summed over all looks and targets is at most `δ`.

Returns the estimates, the half-widths, the number of blocks and the number of
distance evaluations. Pass `sampler = sample_moments_gpu` with a device array `x`
to count on the GPU.
"""
function rqa(x, ε; tol::Real=0.01, δ::Real=0.05, relative::Bool=false,
             targets=(:DET, :LAM), q::Int=32, n0::Int=256, maxblocks::Int=2^24,
             lmin::Int=2, vmin::Int=2, theiler::Int=1,
             rng::AbstractRNG=Random.default_rng(), sampler=sample_moments)
    s = sampler(x, ε, q, n0; lmin, vmin, theiler, rng)
    m = length(targets)
    k = 1
    while true
        est = estimates(s)
        z = normal_quantile(1 - δ / (2 * k * (k + 1) * m))
        hw = map(t -> z * getfield(est, t).se, targets)
        ok = all(1:m) do t
            e = getfield(est, targets[t])
            isfinite(hw[t]) && hw[t] <= (relative ? tol * abs(e.value) : tol)
        end
        if ok || length(s) >= maxblocks
            return (estimates = est, halfwidth = NamedTuple{Tuple(targets)}(hw),
                    converged = ok, blocks = length(s), looks = k,
                    evals = length(s) * s.evals)
        end
        s = s + sampler(x, ε, q, min(length(s), maxblocks - length(s));
                        lmin, vmin, theiler, rng)
        k += 1
    end
end
