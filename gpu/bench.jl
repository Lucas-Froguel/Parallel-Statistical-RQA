# CPU and GPU (Metal), this package against RecurrenceMicrostatesAnalysis.jl (RMA.jl).
#   julia -t 16 --project=gpu gpu/bench.jl
# All methods see the same Float32 series and estimate the full-plot DET and LAM
# (lmin = 2, main diagonal kept). Time is the best wall time of one call; the error
# is the RMSE over repetitions against the exact full-plot value.
using StatRQA, RecurrenceMicrostatesAnalysis, KernelAbstractions, Metal, StaticArrays, Random, Statistics, Printf
include(joinpath(@__DIR__, "..", "experiments", "systems.jl"))

const OUT = joinpath(@__DIR__, "..", "results")
const ε = 0.1f0
const Q = 30

function timed(f; reps)
    f()
    vals = Vector{Any}(undef, reps); best = Inf
    for r in 1:reps
        t = @elapsed vals[r] = f()
        best = min(best, t)
    end
    return vals, best
end
rmse(v, r) = sqrt(mean(abs2, v .- r))

function main()
    rows = []
    for (name, gen) in pairs(SYSTEMS)
        K = 100_000
        x = Float32.(gen(K; rng=Xoshiro(1)))
        xd = MtlArray(x)
        xs = StateSpaceSet(x) |> MtlVector
        ref = reference(x, ε; theiler=0)
        for n in (10^4, 10^5, 10^6, 10^7, 10^8)
            reps = n >= 10^8 ? 10 : n >= 10^7 ? 20 : 60
            for (label, metric, data) in (("RMA.jl CPU", nothing, x), ("RMA.jl GPU", GPUEuclidean(), xs))
                mk(T) = metric === nothing ? T(ε; sampling=SRandom(n)) : T(ε; metric, sampling=SRandom(n))
                d, td = timed(() -> complexity(mk(RecurrenceDeterminism), data); reps)
                l, tl = timed(() -> complexity(mk(RecurrenceLaminarity), data); reps)
                push!(rows, (name, K, label, n, 3n, td, rmse(d, ref.DET), tl, rmse(l, ref.LAM)))
            end
        end
        for evals in (10^6, 10^7, 10^8, 10^9, 10^10)
            n = evals ÷ (Q + 2)^2
            reps = evals >= 10^10 ? 10 : evals >= 10^9 ? 20 : 60
            rng = Xoshiro(evals)
            for (label, f) in (("StatRQA CPU", () -> estimates(sample_moments(x, ε, Q, n; theiler=0, rng))),
                               ("StatRQA GPU", () -> estimates(sample_moments_gpu(xd, ε, Q, n; theiler=0, rng))))
                e, t = timed(f; reps)
                push!(rows, (name, K, label, n, n * (Q + 2)^2, t, rmse([v.DET.value for v in e], ref.DET),
                             t, rmse([v.LAM.value for v in e], ref.LAM)))
            end
        end
        println(name, " done"); flush(stdout)
    end
    open(joinpath(OUT, "compare_gpu.csv"), "w") do io
        println(io, "system,K,method,n,evals,time_DET,rmse_DET,time_LAM,rmse_LAM")
        for r in rows
            println(io, join((v isa AbstractFloat ? @sprintf("%.6g", v) : string(v) for v in r), ","))
        end
    end
end

main()
