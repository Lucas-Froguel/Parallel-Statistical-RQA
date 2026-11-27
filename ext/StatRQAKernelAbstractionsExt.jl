# GPU sampling through KernelAbstractions.jl. The kernel is backend-agnostic: the
# series decides where it runs (`MtlArray` -> Metal, `CuArray` -> CUDA, `Array` -> CPU).
#
# One GPU thread analyses one block. For lmin = vmin = 2 the classification of a row
# needs only the row above and the row below, so a thread keeps three row masks
# (UInt32, hence q + 2 <= 32) and no scratch memory.
module StatRQAKernelAbstractionsExt

using StatRQA, KernelAbstractions, Random
import StatRQA: sample_moments_gpu, Moments, _outer

const MAXQ = 30

# Recurrence bits of the cells (a, j0 + 1), ..., (a, j0 + T) of a scalar series.
@inline function rowmask(x, ε, K::Int32, w::Int32, a::Int32, j0::Int32, T::Int32)
    m = zero(UInt32)
    (a < Int32(1) || a > K) && return m
    @inbounds xa = x[a]
    v = Int32(1)
    while v <= T
        b = j0 + v
        if b >= Int32(1) && b <= K && abs(a - b) >= w
            @inbounds m |= ifelse(abs(xa - x[b]) <= ε, one(UInt32) << (v - Int32(1)), zero(UInt32))
        end
        v += Int32(1)
    end
    return m
end

@kernel function block_kernel!(C, @Const(x), @Const(corners), ε, K::Int32, q::Int32, w::Int32)
    s = @index(Global, Linear)
    @inbounds i = corners[1, s]
    @inbounds j = corners[2, s]
    T = q + Int32(2)
    j0 = j - Int32(2)
    inner = ((one(UInt32) << q) - one(UInt32)) << Int32(1)
    B = Int32(0); AD = Int32(0); ND = Int32(0); AV = Int32(0); NV = Int32(0)
    mp = rowmask(x, ε, K, w, i - Int32(1), j0, T)
    m = rowmask(x, ε, K, w, i, j0, T)
    k = Int32(0)
    while k < q
        mn = rowmask(x, ε, K, w, i + k + Int32(1), j0, T)
        B += count_ones(m & inner) % Int32
        AD += count_ones(m & ((mp << Int32(1)) | (mn >> Int32(1))) & inner) % Int32
        ND += count_ones(m & ~(mp << Int32(1)) & (mn >> Int32(1)) & inner) % Int32
        AV += count_ones(m & (mp | mn) & inner) % Int32
        NV += count_ones(m & ~mp & mn & inner) % Int32
        mp = m; m = mn
        k += Int32(1)
    end
    @inbounds begin
        C[1, s] = B; C[2, s] = AD; C[3, s] = ND; C[4, s] = AV; C[5, s] = NV
    end
end

"""
    block_counts_gpu(x, ε, q, corners; theiler=1) -> Matrix{Int32}

Counts `(B, AD, ND, AV, NV)` of the halo blocks with the given corners (a `2 × n`
integer matrix), computed on the device that holds `x`.
"""
function StatRQA.block_counts_gpu(x::AbstractVector{F}, ε::Real, q::Int, corners::AbstractMatrix{<:Integer};
                                  theiler::Int=1) where {F<:AbstractFloat}
    1 <= q <= MAXQ || throw(ArgumentError("the GPU kernel needs 1 <= q <= $MAXQ"))
    backend = get_backend(x)
    n = size(corners, 2)
    dc = KernelAbstractions.allocate(backend, Int32, 2, n)
    copyto!(dc, Int32.(corners))
    C = KernelAbstractions.allocate(backend, Int32, 5, n)
    block_kernel!(backend)(C, x, dc, F(ε), Int32(length(x)), Int32(q), Int32(theiler); ndrange=n)
    KernelAbstractions.synchronize(backend)
    return Array(C)
end

"""
    sample_moments_gpu(x, ε, q, n; theiler=1, rng, batch=2^22) -> Moments

GPU version of [`sample_moments`](@ref) for `lmin = vmin = 2` and `q <= 30`.
`x` is a vector of floats on the device (`Float32` on Metal). Corners are drawn on
the CPU from `rng`, so the result is reproducible and exactly unbiased; counting
runs on the device, one thread per block.
"""
function sample_moments_gpu(x::AbstractVector{F}, ε::Real, q::Int, n::Int; lmin::Int=2, vmin::Int=2,
                            theiler::Int=1, rng::AbstractRNG=Random.default_rng(),
                            batch::Int=2^22) where {F<:AbstractFloat}
    (lmin == 2 && vmin == 2) || throw(ArgumentError("the GPU kernel supports lmin = vmin = 2 only"))
    K = length(x)
    s1 = ntuple(_ -> 0, Val(5)); s2 = ntuple(_ -> 0, Val(15))
    done = 0
    while done < n
        nb = min(batch, n - done)
        corners = _corners(rng, Int32(2 - q):Int32(K), nb)
        C = StatRQA.block_counts_gpu(x, ε, q, corners; theiler)
        t1, t2 = _reduce(C)
        s1 = s1 .+ t1; s2 = s2 .+ t2
        done += nb
    end
    return Moments(n, s1, s2, q, K, true, (q + 2)^2)
end

# `2 × n` uniform corners, generated in parallel. Chunks have a fixed size and their
# own generator seeded from `rng`, so the result does not depend on the thread count.
function _corners(rng::AbstractRNG, range, n::Int)
    corners = Matrix{Int32}(undef, 2, n)
    per = 65_536
    starts = 1:per:n
    seeds = rand(rng, UInt64, length(starts))
    @sync for (c, lo) in enumerate(starts)
        Threads.@spawn begin
            local r = Xoshiro(seeds[c])
            rand!(r, view(corners, :, lo:min(lo + per - 1, n)), range)
        end
    end
    return corners
end

# First and second moments of the per-block counts, threaded on the CPU.
function _reduce(C::Matrix{Int32})
    n = size(C, 2)
    parts = StatRQA._chunks(n, n < 50_000 ? 1 : Threads.nthreads())
    tasks = map(parts) do part
        Threads.@spawn begin
            s1 = ntuple(_ -> 0, Val(5)); s2 = ntuple(_ -> 0, Val(15))
            @inbounds for s in part
                t = ntuple(a -> Int(C[a, s]), Val(5))
                s1 = s1 .+ t; s2 = s2 .+ _outer(t)
            end
            (s1, s2)
        end
    end
    r = fetch.(tasks)
    return reduce((a, b) -> a .+ b, first.(r)), reduce((a, b) -> a .+ b, last.(r))
end

end
