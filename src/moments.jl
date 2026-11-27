# Streaming version of the block sample: instead of the counts of every block, keep
# their first and second moments, which is all the ratio estimators need.

const _PAIRS = Tuple((a, b) for a in 1:5 for b in a:5)          # 15 pairs a <= b
@inline _pair(a::Int, b::Int) = a <= b ? (a - 1) * 5 - ((a - 1) * (a - 2)) ÷ 2 + (b - a + 1) :
                                         _pair(b, a)
@inline _tuple(c::RQACounts) = (c.B, c.AD, c.ND, c.AV, c.NV)
@inline _outer(t::NTuple{5,Int}) = ntuple(k -> t[_PAIRS[k][1]] * t[_PAIRS[k][2]], Val(15))

"""
Sufficient statistics of `n` sampled blocks: sums `s1[a]` and sums of products
`s2[pair(a, b)]` of the counts `(B, AD, ND, AV, NV)`.
"""
struct Moments
    n::Int
    s1::NTuple{5,Int}
    s2::NTuple{15,Int}
    q::Int
    K::Int
    extended::Bool
    evals::Int
end
Base.length(m::Moments) = m.n
Base.:+(a::Moments, b::Moments) =
    Moments(a.n + b.n, a.s1 .+ b.s1, a.s2 .+ b.s2, a.q, a.K, a.extended, a.evals)

function Moments(s::BlockSample)
    s1 = ntuple(_ -> 0, Val(5)); s2 = ntuple(_ -> 0, Val(15))
    for k in 1:length(s)
        t = ntuple(a -> s.C[a, k], Val(5))
        s1 = s1 .+ t; s2 = s2 .+ _outer(t)
    end
    return Moments(length(s), s1, s2, s.q, s.K, s.extended, s.evals)
end

function _chunk_moments(rp::RP, seed::UInt64, n::Int, q::Int, lmin::Int, vmin::Int, corners)
    rng = Xoshiro(seed)
    T = q + 2 * halo_width(lmin, vmin)
    s1 = ntuple(_ -> 0, Val(5)); s2 = ntuple(_ -> 0, Val(15))
    if T <= 64
        M = Vector{UInt64}(undef, T); D = similar(M); V = similar(M)
        for _ in 1:n
            t = _tuple(block_counts_bits!(M, D, V, rp, rand(rng, corners), rand(rng, corners), q, lmin, vmin, true))
            s1 = s1 .+ t; s2 = s2 .+ _outer(t)
        end
    else
        R = Matrix{Bool}(undef, T, T)
        for _ in 1:n
            t = _tuple(block_counts!(R, rp, rand(rng, corners), rand(rng, corners), q, lmin, vmin, true))
            s1 = s1 .+ t; s2 = s2 .+ _outer(t)
        end
    end
    return (s1, s2)
end

"""
    sample_moments(x, ε, q, n; lmin=2, vmin=2, theiler=1, rng) -> Moments

Draw `n` halo blocks (extended corners) and accumulate the moments of their counts.
Memory use is independent of `n`. The work is split into chunks of fixed size, each
with its own generator seeded from `rng`, so the result does not depend on the
number of threads.
"""
function sample_moments(x, ε, q::Int, n::Int; lmin::Int=2, vmin::Int=2, theiler::Int=1,
                        rng::AbstractRNG=Random.default_rng())
    rp = RP(x, ε; theiler)
    K = rp.K
    q <= K || throw(ArgumentError("block size q = $q exceeds series length $K"))
    corners = (2 - q):K
    T = q + 2 * halo_width(lmin, vmin)
    per = clamp(100_000 ÷ T^2, 8, 65_536)                    # blocks per chunk
    sizes = [min(per, n - k) for k in 0:per:(n - 1)]
    seeds = rand(rng, UInt64, length(sizes))
    parts = if length(sizes) == 1
        [_chunk_moments(rp, seeds[1], sizes[1], q, lmin, vmin, corners)]
    else
        fetch.([Threads.@spawn(_chunk_moments(rp, seeds[c], sizes[c], q, lmin, vmin, corners))
                for c in eachindex(sizes)])
    end
    s1 = reduce((a, b) -> a .+ b, first.(parts)); s2 = reduce((a, b) -> a .+ b, last.(parts))
    return Moments(n, s1, s2, q, K, true, T^2)
end

function _ratio(m::Moments, a::Int, b::Int)
    den = m.s1[b]
    den == 0 && return Estimate(NaN, Inf)
    r = m.s1[a] / den
    m.n < 2 && return Estimate(r, Inf)
    ss = m.s2[_pair(a, a)] - 2r * m.s2[_pair(a, b)] + r^2 * m.s2[_pair(b, b)]
    return Estimate(r, sqrt(m.n / (m.n - 1) * max(ss, 0.0)) / den)
end

function estimates(m::Moments)
    n = m.n
    scale = m.extended ? (m.K + m.q - 1)^2 / (m.q^2 * m.K^2) : 1 / m.q^2
    mb = m.s1[1] / n
    vb = n > 1 ? max(m.s2[1] / n - mb^2, 0.0) * n / (n - 1) : Inf
    return (RR = Estimate(mb * scale, sqrt(vb / n) * scale),
            DET = _ratio(m, 2, 1), LAM = _ratio(m, 4, 1),
            L = _ratio(m, 2, 3), TT = _ratio(m, 4, 5))
end
