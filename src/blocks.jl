halo_width(lmin::Int, vmin::Int) = max(lmin, vmin, 2) - 1

"""
    block_counts!(R, rp, i, j, q, lmin, vmin, halo) -> RQACounts

Pattern counts for the cells of the q-by-q block with top-left corner `(i, j)`.

With `halo = true` the block is read together with a frame of `h = max(lmin, vmin) - 1`
cells, so every cell of the block is classified exactly as in the full plot.
With `halo = false` cells outside the block are treated as non-recurrent, which is
the original statistical RQA (each block analysed as an isolated small plot).

`R` is a scratch matrix of size at least `(q + 2h, q + 2h)`.
"""
function block_counts!(R::Matrix{Bool}, rp, i::Int, j::Int, q::Int,
                       lmin::Int, vmin::Int, halo::Bool)
    h = halo_width(lmin, vmin)
    T = q + 2h
    lo = h + 1; hi = h + q                     # block cells inside the tile
    @inbounds for v in 1:T
        b = j - h + v - 1
        inb = lo <= v <= hi
        for u in 1:T
            R[u, v] = (halo || (inb && lo <= u <= hi)) && rp(i - h + u - 1, b)
        end
    end

    B = 0
    @inbounds for v in lo:hi, u in lo:hi
        B += R[u, v]
    end

    # Diagonal lines. Tile diagonal d holds the cells (u, u + d).
    AD = 0; ND = 0
    @inbounds for d in (1 - T):(T - 1)
        ilo = max(lo, lo - d); ihi = min(hi, hi - d)   # block cells on this diagonal
        ilo > ihi && continue
        u0 = max(1, 1 - d); u1 = min(T, T - d)
        rs = 0
        for u in u0:(u1 + 1)
            on = u <= u1 && R[u, u + d]
            if on
                rs == 0 && (rs = u)
            elseif rs != 0
                if u - rs >= lmin
                    AD += max(0, min(u - 1, ihi) - max(rs, ilo) + 1)
                    ND += ilo <= rs <= ihi
                end
                rs = 0
            end
        end
    end

    # Vertical lines: runs along the first index, for the columns of the block.
    AV = 0; NV = 0
    @inbounds for v in lo:hi
        rs = 0
        for u in 1:(T + 1)
            on = u <= T && R[u, v]
            if on
                rs == 0 && (rs = u)
            elseif rs != 0
                if u - rs >= vmin
                    AV += max(0, min(u - 1, hi) - max(rs, lo) + 1)
                    NV += lo <= rs <= hi
                end
                rs = 0
            end
        end
    end
    return RQACounts(B, AD, ND, AV, NV)
end

@inline function _store!(C::Matrix{Int}, s::Int, c::RQACounts)
    @inbounds begin
        C[1, s] = c.B; C[2, s] = c.AD; C[3, s] = c.ND; C[4, s] = c.AV; C[5, s] = c.NV
    end
end

"""
Counts of `n` sampled blocks. `C[:, s] = (B, AD, ND, AV, NV)` of block `s`.
`evals` is the number of distance evaluations per block.
"""
struct BlockSample
    C::Matrix{Int}
    q::Int
    K::Int
    extended::Bool
    halo::Bool
    evals::Int
end
Base.length(s::BlockSample) = size(s.C, 2)

"""
    sample_blocks(x, ε, q, n; lmin=2, vmin=2, theiler=1, halo=true,
                  extended=halo, rng=Random.default_rng()) -> BlockSample

Draw `n` blocks uniformly with replacement and count patterns in each.

`extended = true` draws the corner from `(2 - q):K` in both coordinates and clips
the block to the plot, so that every cell of the plot is covered by exactly `q^2`
of the `(K + q - 1)^2` positions. `extended = false` draws full blocks only, corner
in `1:(K - q + 1)`, as in the original method.
"""
function sample_blocks(x, ε, q::Int, n::Int; lmin::Int=2, vmin::Int=2, theiler::Int=1,
                       halo::Bool=true, extended::Bool=halo,
                       rng::AbstractRNG=Random.default_rng())
    rp = RP(x, ε; theiler)
    K = rp.K
    q <= K || throw(ArgumentError("block size q = $q exceeds series length $K"))
    corners = extended ? ((2 - q):K) : (1:(K - q + 1))
    is = rand(rng, corners, n); js = rand(rng, corners, n)
    C = Matrix{Int}(undef, 5, n)
    h = halo_width(lmin, vmin)
    T = q + 2h
    # Small jobs run on the calling task: spawning would cost more than the work.
    parts = n * T^2 < 200_000 ? 1 : Threads.nthreads()
    @sync for part in _chunks(n, parts)
        Threads.@spawn begin
            if T <= 64
                M = Vector{UInt64}(undef, T); D = similar(M); V = similar(M)
                for s in part
                    _store!(C, s, block_counts_bits!(M, D, V, rp, is[s], js[s], q, lmin, vmin, halo))
                end
            else
                R = Matrix{Bool}(undef, T, T)
                for s in part
                    _store!(C, s, block_counts!(R, rp, is[s], js[s], q, lmin, vmin, halo))
                end
            end
        end
    end
    return BlockSample(C, q, K, extended, halo, halo ? T^2 : q^2)
end

Base.vcat(a::BlockSample, b::BlockSample) =
    BlockSample(hcat(a.C, b.C), a.q, a.K, a.extended, a.halo, a.evals)
