@inline _dist(u::Real, v::Real) = abs(u - v)
@inline _dist(u::AbstractVector, v::AbstractVector) = norm(u - v)

"""
    RP(x, ε; theiler=1)

Lazy recurrence plot of the series `x` (a vector of reals or of points).
`rp(a, b)` is `true` when `1 <= a, b <= K`, `|a - b| >= theiler` and
`dist(x[a], x[b]) <= ε`. Cells outside the plot are non-recurrent, so lines end at
the border of the plot exactly as in the usual full-plot computation.
`theiler = 1` removes the main diagonal; `theiler = 0` keeps it.
"""
struct RP{X,T}
    x::X
    ε::T
    theiler::Int
    K::Int
end
RP(x, ε; theiler::Integer=1) = RP(x, ε, Int(theiler), length(x))

@inline function (rp::RP)(a::Int, b::Int)
    (1 <= a <= rp.K && 1 <= b <= rp.K) || return false
    abs(a - b) >= rp.theiler || return false
    return @inbounds _dist(rp.x[a], rp.x[b]) <= rp.ε
end

"""
Counts of local patterns. `B`: recurrent cells. `AD`: recurrent cells on diagonal
lines of length >= lmin. `ND`: number of such lines. `AV`, `NV`: same for vertical
lines of length >= vmin.
"""
struct RQACounts
    B::Int
    AD::Int
    ND::Int
    AV::Int
    NV::Int
end
Base.:+(p::RQACounts, r::RQACounts) =
    RQACounts(p.B + r.B, p.AD + r.AD, p.ND + r.ND, p.AV + r.AV, p.NV + r.NV)
Base.zero(::Type{RQACounts}) = RQACounts(0, 0, 0, 0, 0)

# Split 1:n into at most `parts` contiguous ranges.
function _chunks(n::Int, parts::Int)
    parts = clamp(parts, 1, max(n, 1))
    return [(1 + div((p - 1) * n, parts)):div(p * n, parts) for p in 1:parts]
end
