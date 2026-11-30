using StatRQA, Test, Random, Statistics
using StatRQA: block_counts!, block_counts_bits!, halo_width

# Brute-force counts on a dense Bool matrix; `wrap` makes the indexing periodic.
function brute(M::AbstractMatrix{Bool}, lmin, vmin; wrap=false)
    K = size(M, 1)
    at(a, b) = wrap ? M[mod1(a, K), mod1(b, K)] :
               (1 <= a <= K && 1 <= b <= K && M[a, b])
    function run(a, b, da, db)       # length of the line through (a, b), capped at K
        n = 1; s = 1
        while s < K && at(a + s * da, b + s * db); n += 1; s += 1; end
        s = 1
        while s < K && n < K && at(a - s * da, b - s * db); n += 1; s += 1; end
        return n
    end
    B = AD = ND = AV = NV = 0
    for a in 1:K, b in 1:K
        M[a, b] || continue
        B += 1
        if run(a, b, 1, 1) >= lmin
            AD += 1; ND += !at(a - 1, b - 1)
        end
        if run(a, b, 1, 0) >= vmin
            AV += 1; NV += !at(a - 1, b)
        end
    end
    return (B, AD, ND, AV, NV)
end
tup(c) = (c.B, c.AD, c.ND, c.AV, c.NV)

@testset "StatRQA" begin
    rng = MersenneTwister(7)

    @testset "reference equals brute force" begin
        for (K, ε, lmin, vmin, th) in ((150, 0.1, 2, 2, 1), (150, 0.2, 3, 2, 0),
                                       (97, 0.3, 4, 3, 5), (60, 0.5, 2, 4, 1))
            x = rand(rng, K)
            rp = RP(x, ε; theiler=th)
            M = [rp(a, b) for a in 1:K, b in 1:K]
            ref = reference(x, ε; lmin, vmin, theiler=th)
            @test tup(ref.counts) == brute(M, lmin, vmin)
        end
        # vector-valued points
        pts = [rand(rng, 3) for _ in 1:80]
        rp = RP(pts, 0.4)
        M = [rp(a, b) for a in 1:80, b in 1:80]
        @test tup(reference(pts, 0.4).counts) == brute(M, 2, 2)
    end

    @testset "halo blocks are exactly unbiased" begin
        # Summing the block counts over every extended position must give q^2 times
        # the full-plot counts, for any data: an identity between integers.
        for (K, q, ε, lmin, vmin, th) in ((40, 5, 0.2, 2, 2, 1), (37, 8, 0.3, 3, 2, 0),
                                          (30, 1, 0.3, 2, 2, 1), (33, 6, 0.4, 4, 3, 2),
                                          (25, 25, 0.3, 2, 3, 1))
            x = rand(rng, K)
            rp = RP(x, ε; theiler=th)
            T = q + 2 * halo_width(lmin, vmin)
            R = Matrix{Bool}(undef, T, T)
            tot = zeros(Int, 5)
            for i in (2 - q):K, j in (2 - q):K
                tot .+= tup(block_counts!(R, rp, i, j, q, lmin, vmin, true))
            end
            @test Tuple(tot) == q^2 .* tup(reference(x, ε; lmin, vmin, theiler=th).counts)
        end
    end

    @testset "truncation law is exact with periodic indexing" begin
        for (K, q, ε, lmin, vmin) in ((48, 8, 0.15, 2, 2), (45, 9, 0.25, 3, 3),
                                      (50, 12, 0.3, 4, 2), (41, 10, 0.2, 5, 4),
                                      (40, 3, 0.3, 3, 3), (44, 4, 0.35, 4, 2))
            x = rand(rng, K)
            M = [a != b && abs(x[a] - x[b]) <= ε for a in 1:K, b in 1:K]
            B, AD, ND, AV, NV = brute(M, lmin, vmin; wrap=true)
            torus = (a, b) -> M[mod1(a, K), mod1(b, K)]
            T = q + 2 * halo_width(lmin, vmin)
            R = Matrix{Bool}(undef, T, T)
            tot = zeros(Int, 5)
            for i in 1:K, j in 1:K
                tot .+= tup(block_counts!(R, torus, i, j, q, lmin, vmin, false))
            end
            @test tot[1] == q^2 * B
            @test tot[2] == q^2 * AD - lmin * (lmin - 1) * ((2q - 2lmin + 1) * ND + AD)
            @test tot[4] == q^2 * AV - vmin * (vmin - 1) * q * NV
            # the same statement in the form used in the paper
            @test tot[2] / tot[1] ≈ AD / B * det_truncation_factor(q, lmin, AD / ND)
            @test tot[4] / tot[1] ≈ AV / B * lam_truncation_factor(q, vmin, AV / NV)
        end
    end

    @testset "bit-parallel kernel equals the matrix kernel" begin
        for (K, q, ε, lmin, vmin, th) in ((200, 32, 0.2, 2, 2, 1), (150, 60, 0.3, 3, 2, 0),
                                          (90, 1, 0.3, 2, 2, 1), (120, 20, 0.4, 5, 4, 7),
                                          (64, 50, 0.5, 2, 6, 3))
            x = rand(rng, K)
            rp = RP(x, ε; theiler=th)
            T = q + 2 * halo_width(lmin, vmin)
            R = Matrix{Bool}(undef, T, T)
            M = Vector{UInt64}(undef, T); D = similar(M); V = similar(M)
            for halo in (true, false), _ in 1:300
                i, j = rand(rng, (2 - q):K, 2)
                @test block_counts_bits!(M, D, V, rp, i, j, q, lmin, vmin, halo) ==
                      block_counts!(R, rp, i, j, q, lmin, vmin, halo)
            end
        end
    end

    @testset "window counts and entropy bounds" begin
        using StatRQA: block_windows!
        for (K, ε, th, q, kmax) in ((120, 0.3, 1, 6, 5), (90, 0.5, 0, 9, 8), (70, 0.6, 2, 4, 12))
            x = rand(rng, K)
            rp = RP(x, ε; theiler=th)
            # brute-force window counts
            Wb = [count(all(rp(a + s, b + s) for s in 0:k-1) for a in 1:K, b in 1:K) for k in 1:kmax]
            P = diagonal_histogram(x, ε; theiler=th)
            @test window_totals(P, kmax) == Wb
            @test sum(l * P[l] for l in eachindex(P)) == reference(x, ε; theiler=th).counts.B
            # histogram as the second difference of the window totals
            W = window_totals(P, length(P) + 2)
            @test all(P[l] == W[l] - 2W[l + 1] + W[l + 2] for l in eachindex(P))
            # block sampling of the window totals is exactly unbiased
            M = Vector{UInt64}(undef, q + kmax - 1); cnt = zeros(Int, kmax)
            for i in (2 - q):K, j in (2 - q):K
                block_windows!(cnt, M, rp, i, j, q, kmax)
            end
            @test cnt == q^2 .* Wb
            # entropy sandwich, for every truncation depth
            H = line_entropy(P; lmin=2)
            for n in 2:length(P)
                lo, hi = entropy_bounds(W, 2, min(n, length(W) - 2))
                @test lo <= H + 1e-12 && H <= hi + 1e-12
            end
            lo, hi = entropy_bounds(W, 2, length(P))
            @test lo ≈ H && hi ≈ H
        end
        # collision probabilities of a Markov chain: c_k = u' Q^(k-1) 1 with Q = P .^ 2
        Pm = [0.5 0.3 0.2; 0.1 0.6 0.3; 0.4 0.1 0.5]
        π = (Pm' - [1 0 0; 0 1 0; 0 0 1]); π[end, :] .= 1; π = π \ [0, 0, 1]
        for k in 1:5
            direct = sum(Iterators.product(ntuple(_ -> 1:3, k)...)) do w
                (π[w[1]] * prod(Pm[w[t], w[t + 1]] for t in 1:k-1; init=1.0))^2
            end
            @test direct ≈ (π .^ 2)' * (Pm .^ 2)^(k - 1) * ones(3)
        end
    end

    @testset "estimators" begin
        x = rand(rng, 3000)
        ref = reference(x, 0.1)
        s = sample_blocks(x, 0.1, 16, 20_000; rng)
        e = estimates(s)
        for name in (:RR, :DET, :LAM, :L, :TT)
            est = getfield(e, name)
            @test abs(est.value - getfield(ref, name)) < 5 * est.se
        end
        em = estimates(Moments(s))
        for name in (:RR, :DET, :LAM, :L, :TT)
            @test getfield(em, name).value ≈ getfield(e, name).value
            @test getfield(em, name).se ≈ getfield(e, name).se rtol = 1e-8
        end
        m1 = sample_moments(x, 0.1, 16, 50_000; rng=MersenneTwister(3))
        m2 = sample_moments(x, 0.1, 16, 50_000; rng=MersenneTwister(3))
        @test m1.s1 == m2.s1 && m1.s2 == m2.s2          # reproducible
        for name in (:RR, :DET, :LAM, :L, :TT)
            est = getfield(estimates(m1), name)
            @test abs(est.value - getfield(ref, name)) < 5 * est.se
        end
        @test normal_quantile(0.975) ≈ 1.959963984540054 atol = 1e-8
        r = rqa(x, 0.1; tol=0.01, rng)
        @test r.converged
        @test abs(r.estimates.DET.value - ref.DET) < 0.01
        @test abs(r.estimates.LAM.value - ref.LAM) < 0.01
    end
end
