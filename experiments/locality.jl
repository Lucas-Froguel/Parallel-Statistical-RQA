# Experiments on non-local quantifiers: entropy convergence, entropy bounds, longest line.
#   julia -t auto --project=experiments experiments/locality.jl
using StatRQA, Random, Statistics, Printf, LinearAlgebra
include("systems.jl")
const OUT = joinpath(@__DIR__, "..", "results")

function markov_series(K; rng, P)
    cum = cumsum(P; dims=2)
    x = Vector{Float64}(undef, K); s = 1
    for t in 1:K
        s = searchsortedfirst(@view(cum[s, :]), rand(rng)); s = min(s, size(P, 1))
        x[t] = s
    end
    return x
end
const PM = [0.5 0.3 0.2; 0.1 0.6 0.3; 0.4 0.1 0.5]

# A. h_k = -ln(W[k+1] / W[k])
open(joinpath(OUT, "entropy_convergence.csv"), "w") do io
    println(io, "system,eps,k,h")
    for (name, gen) in pairs(SYSTEMS), ε in (0.1, 0.02)
        W = window_totals(diagonal_histogram(gen(20_000; rng=Xoshiro(1)), ε), 13)
        for k in 1:12
            W[k + 1] > 50 && @printf(io, "%s,%g,%d,%.5f\n", name, ε, k, -log(W[k + 1] / W[k]))
        end
    end
    # finite-state Markov chain: exact rate from the Perron root of Q = P .^ 2
    x = markov_series(200_000; rng=Xoshiro(1), P=PM)
    W = window_totals(diagonal_histogram(x, 0.5), 13)
    Q = PM .^ 2
    π = (PM' - I); π[end, :] .= 1; π = π \ [0, 0, 1]
    c(k) = (π .^ 2)' * Q^(k - 1) * ones(3)
    λ = sort(abs.(eigvals(Q)); rev=true)
    println("Markov chain: Renyi-2 rate -ln λ1 = ", round(-log(λ[1]), digits=5), ", convergence ratio λ2/λ1 = ", round(λ[2] / λ[1], digits=4))
    for k in 1:10
        @printf(io, "markov,0.5,%d,%.5f\n", k, -log(W[k + 1] / W[k]))
        @printf("  k=%2d  h_k measured %.5f  exact %.5f  |exact - limit| %.2e\n", k, -log(W[k + 1] / W[k]), -log(c(k + 1) / c(k)), abs(-log(c(k + 1) / c(k)) + log(λ[1])))
    end
end

# B. Bounds on the line-length entropy from windows of at most n + 2 cells
open(joinpath(OUT, "entropy_bounds.csv"), "w") do io
    println(io, "system,n,exact,lower,upper,lower_s,lower_se,upper_s,upper_se,evals")
    for (name, gen) in pairs(SYSTEMS)
        x = gen(20_000; rng=Xoshiro(1)); ε = 0.1
        P = diagonal_histogram(x, ε)
        W = window_totals(P, length(P) + 2)
        H = line_entropy(P)
        @printf("%s: ENTR = %.5f, longest line %d\n", name, H, length(P))
        for n in 2:min(60, length(P))
            lo, hi = entropy_bounds(W, 2, n)
            ls = us = Estimate(NaN, NaN); evals = 0
            if n in (6, 12, 24, 36)                      # the same bounds from sampled blocks
                q = 24; nblocks = 400_000
                S = sample_windows(x, ε, q, nblocks; kmax=n + 2, rng=Xoshiro(n))
                ls = jackknife(w -> entropy_bounds(w, 2, n)[1], S)
                us = jackknife(w -> entropy_bounds(w, 2, n)[2], S)
                evals = nblocks * (q + n + 1)^2
                @printf("  n=%2d exact bounds [%.5f, %.5f]  sampled [%.5f ± %.5f, %.5f ± %.5f]  evals/K^2 = %.2f\n",
                        n, lo, hi, ls.value, ls.se, us.value, us.se, evals / length(x)^2)
            end
            @printf(io, "%s,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%d\n", name, n, H, lo, hi, ls.value, ls.se, us.value, us.se, evals)
        end
    end
end

# C. Longest line from short windows (geometric completion, heuristic)
open(joinpath(OUT, "longest_line.csv"), "w") do io
    println(io, "system,K,n,actual,predicted")
    for (name, gen) in pairs(SYSTEMS), K in (5_000, 20_000, 80_000)
        P = diagonal_histogram(gen(K; rng=Xoshiro(1)), 0.1)
        W = window_totals(P, 40)
        for n in (4, 8, 16)
            lines = W[n + 1] - W[n + 2]; γ = (W[n + 2] - W[n + 3]) / lines
            pred = n + 1 + log(lines / (2 * log(2))) / (-log(γ))
            @printf(io, "%s,%d,%d,%d,%.1f\n", name, K, n, length(P), pred)
            @printf("%-9s K=%6d n=%2d  longest line %4d  predicted %.1f\n", name, K, n, length(P), pred)
        end
    end
end
