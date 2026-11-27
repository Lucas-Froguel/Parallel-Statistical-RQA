# Bit-parallel block kernel: one UInt64 per row of the tile, so it applies when the
# tile (block plus halo) is at most 64 cells wide. Bit v - 1 of row u is the cell
# (u, v) of the tile.

@inline _ones(n::Int) = n >= 64 ? typemax(UInt64) : (one(UInt64) << n) - one(UInt64)

# Recurrence bits of the cells (a, j0 + 1), ..., (a, j0 + T).
@inline function _rowmask(rp::RP, a::Int, j0::Int, T::Int)
    m = zero(UInt64)
    (1 <= a <= rp.K) || return m
    x = rp.x; ε = rp.ε
    @inbounds xa = x[a]
    @inbounds @simd for v in max(1, 1 - j0):min(T, rp.K - j0)
        m |= ifelse(_dist(xa, x[j0 + v]) <= ε, one(UInt64) << (v - 1), zero(UInt64))
    end
    w = rp.theiler
    if w > 0
        lo = max(a - w + 1 - j0, 1); hi = min(a + w - 1 - j0, T)
        lo <= hi && (m &= ~(_ones(hi - lo + 1) << (lo - 1)))
    end
    return m
end

"""
    block_counts_bits!(M, D, V, rp, i, j, q, lmin, vmin, halo) -> RQACounts

Same result as [`block_counts!`](@ref), computed with shifts and population counts.
Requires `q + 2 * halo_width(lmin, vmin) <= 64`. `M`, `D`, `V` are scratch vectors
of length at least `q + 2h`.
"""
function block_counts_bits!(M::Vector{UInt64}, D::Vector{UInt64}, V::Vector{UInt64},
                            rp::RP, i::Int, j::Int, q::Int, lmin::Int, vmin::Int, halo::Bool)
    h = halo_width(lmin, vmin)
    T = q + 2h
    lo = h + 1; hi = h + q
    inner = _ones(q) << h
    j0 = j - h - 1
    @inbounds for u in 1:T
        if halo
            M[u] = _rowmask(rp, i - h + u - 1, j0, T)
        else
            M[u] = lo <= u <= hi ? _rowmask(rp, i - h + u - 1, j0, T) & inner : zero(UInt64)
        end
    end
    # D[u], V[u]: cells that start a window of lmin (vmin) consecutive recurrent
    # cells along the diagonal (the vertical).
    @inbounds for u in 1:T
        d = M[u]; v = M[u]
        for s in 1:(lmin - 1)
            d &= u + s <= T ? M[u + s] >> s : zero(UInt64)
        end
        for s in 1:(vmin - 1)
            v &= u + s <= T ? M[u + s] : zero(UInt64)
        end
        D[u] = d; V[u] = v
    end
    B = 0; AD = 0; ND = 0; AV = 0; NV = 0
    @inbounds for u in lo:hi
        B += count_ones(M[u] & inner)
        ind = zero(UInt64); inv = zero(UInt64)
        for t in 0:(lmin - 1)
            u - t >= 1 && (ind |= D[u - t] << t)
        end
        for t in 0:(vmin - 1)
            u - t >= 1 && (inv |= V[u - t])
        end
        AD += count_ones(ind & inner)
        AV += count_ones(inv & inner)
        ND += count_ones(D[u] & ~(M[u - 1] << 1) & inner)
        NV += count_ones(V[u] & ~M[u - 1] & inner)
    end
    return RQACounts(B, AD, ND, AV, NV)
end
