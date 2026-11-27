# Accuracy and time against RecurrenceMicrostatesAnalysis.jl (RMA.jl) on the CPU.
#   julia -t 16 --project=bench bench/compare.jl     (writes results/compare_rma_t16.csv)
# Both packages estimate the full-plot DET and LAM (lmin = 2, main diagonal kept).
# For each budget we report the wall time of one call and the RMSE over repetitions
# against the exact full-plot value.
using StatRQA, RecurrenceMicrostatesAnalysis, RecurrenceAnalysis, Random, Statistics, Printf
include(joinpath(@__DIR__, "..", "experiments", "systems.jl"))

const OUT = joinpath(@__DIR__, "..", "results")
const ε = 0.1

rma_det(x, n) = complexity(RecurrenceDeterminism(ε; sampling=SRandom(n)), x)
rma_lam(x, n) = complexity(RecurrenceLaminarity(ε; sampling=SRandom(n)), x)
ours(x, q, n; rng) = estimates(sample_moments(x, ε, q, n; theiler=0, rng))

function timed(f; reps)
    f()                                             # compile
    vals = Vector{Any}(undef, reps); best = Inf
    for r in 1:reps
        t = @elapsed vals[r] = f()
        best = min(best, t)
    end
    return vals, best
end

# Our exact reference against RecurrenceAnalysis.jl (its default: main diagonal excluded).
function check_reference()
    x = logistic(4000; rng=Xoshiro(1))
    R = RecurrenceMatrix(x, ε)
    ref = reference(x, ε; theiler=1)
    @printf("reference check, K = 4000: DET %.12f vs RecurrenceAnalysis %.12f | LAM %.12f vs %.12f | L %.10f vs %.10f | TT %.10f vs %.10f\n",
            ref.DET, determinism(R), ref.LAM, laminarity(R), ref.L, dl_average(R), ref.TT, trappingtime(R))
end

function main()
    check_reference()
    rows = []
    for (name, gen) in pairs(SYSTEMS), K in (10_000, 100_000)
        x = gen(K; rng=Xoshiro(1))
        ref = reference(x, ε; theiler=0)
        rmse(v, r) = sqrt(mean(abs2, v .- r))
        for n in (10^3, 10^4, 10^5, 10^6, 10^7, 10^8)
            reps = n >= 10^8 ? 30 : n >= 10^6 ? 60 : 200
            d, td = timed(() -> rma_det(x, n); reps)
            l, tl = timed(() -> rma_lam(x, n); reps)
            push!(rows, (name, K, "RMA.jl", 1, n, 3n, td, rmse(d, ref.DET), tl, rmse(l, ref.LAM)))
        end
        for q in (1, 8, 32), evals in (10^4, 10^5, 10^6, 10^7, 10^8, 10^9)
            (q == 1 && evals == 10^9) && continue
            n = max(evals ÷ (q + 2)^2, 2)
            reps = evals >= 10^9 ? 30 : evals >= 10^7 ? 60 : 200
            rng = Xoshiro(n)
            e, t = timed(() -> ours(x, q, n; rng); reps)
            push!(rows, (name, K, "StatRQA", q, n, n * (q + 2)^2, t, rmse([v.DET.value for v in e], ref.DET),
                         t, rmse([v.LAM.value for v in e], ref.LAM)))
        end
        println(name, " K=", K, " done"); flush(stdout)
    end
    open(joinpath(OUT, "compare_rma_t$(Threads.nthreads()).csv"), "w") do io
        println(io, "system,K,method,q,n,evals,time_DET,rmse_DET,time_LAM,rmse_LAM")
        for r in rows
            println(io, join((v isa AbstractFloat ? @sprintf("%.6g", v) : string(v) for v in r), ","))
        end
    end
end

main()
