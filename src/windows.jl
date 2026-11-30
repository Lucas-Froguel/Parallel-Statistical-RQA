# Non-local diagonal quantifiers through window counts.
#
# W[k] is the number of windows of k consecutive recurrent cells along a diagonal.
# It is the total of a local statistic (a cell starts a k-window when it and the next
# k - 1 diagonal cells are recurrent), and the line-length histogram is its second
# difference: P(l) = W[l] - 2 W[l + 1] + W[l + 2].

"""
    diagonal_histogram(x, ε; theiler=1) -> Vector{Int}

Exact histogram of diagonal line lengths of the full plot: `P[l]` lines of length `l`.
O(K^2) time.
"""
function diagonal_histogram(x, ε; theiler::Int=1)
    K = length(x)
    nt = Threads.nthreads()
    ks = collect(max(theiler, 0):(K - 1))
    tasks = map(1:nt) do p
        Threads.@spawn begin
            local hist = zeros(Int, K)          # task-local: not shared between tasks
            for k in ks[p:nt:end]
                w = k == 0 ? 1 : 2
                run = 0
                @inbounds for a in 1:(K - k)
                    if _dist(x[a], x[a + k]) <= ε
                        run += 1
                    elseif run > 0
                        hist[run] += w; run = 0
                    end
                end
                run > 0 && (hist[run] += w)
            end
            hist
        end
    end
    total = reduce(+, fetch.(tasks))
    last = findlast(>(0), total)
    return total[1:(last === nothing ? 0 : last)]
end

"""
    window_totals(P, kmax) -> Vector{Int}

`W[k] = sum_{l >= k} (l - k + 1) P[l]` for `k = 1, ..., kmax`.
"""
function window_totals(P::AbstractVector{<:Integer}, kmax::Int)
    W = zeros(Int, kmax)
    nlines = 0; acc = 0                    # lines of length >= k, and their running sum
    for k in max(length(P), kmax):-1:1
        k <= length(P) && (nlines += P[k])
        acc += nlines
        k <= kmax && (W[k] = acc)
    end
    return W
end

"""
    line_entropy(P; lmin=2)

Shannon entropy (natural logarithm) of the lengths of the lines of length >= lmin.
"""
function line_entropy(P::AbstractVector{<:Integer}; lmin::Int=2)
    tot = sum(@view P[lmin:end]; init=0)
    tot == 0 && return 0.0
    return -sum(p / tot * log(p / tot) for p in @view(P[lmin:end]) if p > 0; init=0.0)
end

_hb(p) = (p <= 0 || p >= 1) ? 0.0 : -p * log(p) - (1 - p) * log(1 - p)
# largest entropy of a distribution on {1, 2, ...} with mean μ (attained by the geometric)
_gmax(μ) = μ <= 1 ? 0.0 : μ * log(μ) - (μ - 1) * log(μ - 1)

"""
    entropy_bounds(W, lmin, n) -> (lower, upper)

Bounds on the line-length entropy from the window totals `W[1:n+2]` only:
`lower <= ENTR <= upper`, for any plot. `upper` is the value obtained by completing
the histogram beyond length `n` with a geometric tail of the correct mean.
"""
function entropy_bounds(W::AbstractVector{<:Real}, lmin::Int, n::Int)
    length(W) >= n + 2 || throw(ArgumentError("need W[1:$(n + 2)]"))
    lines(l) = W[l] - W[l + 1]                 # lines of length >= l
    N0 = lines(lmin)
    N0 > 0 || return (0.0, 0.0)
    lower = 0.0
    for l in lmin:n
        Nl = lines(l)
        Nl > 0 || break
        lower += Nl / N0 * _hb(1 - lines(l + 1) / Nl)
    end
    Nt = lines(n + 1)
    gap = Nt > 0 ? Nt / N0 * _gmax(W[n + 1] / Nt) : 0.0
    return (lower, lower + gap)
end

"""
    block_windows!(cnt, M, rp, i, j, q, kmax)

Add to `cnt[k]` the number of cells of the block with corner `(i, j)` that start a
window of `k` diagonal recurrences, `k = 1, ..., kmax`. Reads a forward halo of
`kmax - 1` cells; needs `q + kmax - 1 <= 64`.
"""
function block_windows!(cnt::Vector{Int}, M::Vector{UInt64}, rp::RP, i::Int, j::Int, q::Int, kmax::Int)
    T = q + kmax - 1
    inner = _ones(q)
    @inbounds for u in 1:T
        M[u] = _rowmask(rp, i + u - 1, j - 1, T)
    end
    @inbounds for u in 1:q
        d = M[u]
        cnt[1] += count_ones(d & inner)
        for k in 2:kmax
            d &= M[u + k - 1] >> (k - 1)
            d == 0 && break
            cnt[k] += count_ones(d & inner)
        end
    end
    return cnt
end

"""
    sample_windows(x, ε, q, n; kmax, theiler=1, batches=32, rng) -> Matrix{Int}

Unbiased sampling of the window totals. Column `b` holds the sums of the per-block
counts of batch `b` (`n ÷ batches` blocks each, extended corners), so that
`sum(W; dims=2)` is proportional to the full-plot totals `W[1:kmax]` and the spread
between columns gives standard errors (see [`jackknife`](@ref)).
"""
function sample_windows(x, ε, q::Int, n::Int; kmax::Int, theiler::Int=1, batches::Int=32,
                        rng::AbstractRNG=Random.default_rng())
    rp = RP(x, ε; theiler)
    T = q + kmax - 1
    T <= 64 || throw(ArgumentError("need q + kmax - 1 <= 64"))
    per = max(n ÷ batches, 1)
    seeds = rand(rng, UInt64, batches)
    W = zeros(Int, kmax, batches)
    @sync for b in 1:batches
        Threads.@spawn begin
            r = Xoshiro(seeds[b])
            M = Vector{UInt64}(undef, T); cnt = zeros(Int, kmax)
            for _ in 1:per
                block_windows!(cnt, M, rp, rand(r, (2 - q):rp.K), rand(r, (2 - q):rp.K), q, kmax)
            end
            W[:, b] .= cnt
        end
    end
    return W
end

"""
    jackknife(f, W) -> Estimate

Value of `f` on the pooled batch sums `sum(W; dims=2)` with a delete-one-batch
jackknife standard error. `f` maps a vector of totals to a number.
"""
function jackknife(f, W::AbstractMatrix{<:Real})
    tot = vec(sum(W; dims=2))
    nb = size(W, 2)
    loo = [f(tot .- @view(W[:, b])) for b in 1:nb]
    m = sum(loo) / nb
    return Estimate(f(tot), sqrt((nb - 1) / nb * sum(abs2, loo .- m)))
end
