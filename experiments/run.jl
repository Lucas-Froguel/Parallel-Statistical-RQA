# Numerical experiments. Usage:
#   julia -t auto --project=experiments experiments/run.jl [bias n K coverage tolerance cost efficiency colored]
# Each experiment writes one CSV file to results/.
using StatRQA, Random, Statistics, Printf
include("systems.jl")

const OUT = joinpath(@__DIR__, "..", "results")
mkpath(OUT)

function write_csv(name, header, rows)
    path = joinpath(OUT, name)
    open(path, "w") do io
        println(io, join(header, ","))
        for r in rows
            println(io, join((x isa AbstractFloat ? @sprintf("%.8g", x) : string(x) for x in r), ","))
        end
    end
    println("wrote ", path, " (", length(rows), " rows)")
end

rmse(v, ref) = sqrt(mean(abs2, v .- ref))

# Original statistical RQA: isolated full blocks, average of the per-block quantifiers.
original_sample(x, ε, q, n; rng) = sample_blocks(x, ε, q, n; halo=false, extended=false, rng)

# One row per (system, ε, q): errors of the original estimator, of the isolated-block
# ratio of sums, the truncation law, and the halo estimator.
function exp_bias(; K=10_000, reps=200, epsilons=(0.1, 0.3),
                  qs=[2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 100, 150, 200, 300, 400, 600, 800, 1200, 1600])
    rows = []
    for (name, gen) in pairs(SYSTEMS), ε in epsilons
        x = gen(K; rng=Xoshiro(1))
        ref = reference(x, ε)
        for q in qs
            n = K ÷ q
            rng = Xoshiro(100 + q)
            so = [original_sample(x, ε, q, n; rng) for _ in 1:reps]
            sh = [sample_blocks(x, ε, q, n; rng) for _ in 1:reps]
            mo = mean_of_ratios.(so)
            eh = estimates.(sh)
            pooled_o = estimates(reduce(vcat, so))
            pooled_h = estimates(reduce(vcat, sh))
            push!(rows, (name, ε, q, n, ref.DET, ref.LAM, ref.L, ref.TT,
                rmse(getfield.(mo, :DET), ref.DET) / ref.DET,
                mean(getfield.(mo, :DET)) - ref.DET,
                pooled_o.DET.value - ref.DET, pooled_o.DET.se,
                ref.DET * (det_truncation_factor(q, 2, ref.L) - 1),
                rmse([e.DET.value for e in eh], ref.DET) / ref.DET,
                pooled_h.DET.value - ref.DET, pooled_h.DET.se,
                rmse(getfield.(mo, :LAM), ref.LAM) / ref.LAM,
                mean(getfield.(mo, :LAM)) - ref.LAM,
                pooled_o.LAM.value - ref.LAM, pooled_o.LAM.se,
                ref.LAM * (lam_truncation_factor(q, 2, ref.TT) - 1),
                rmse([e.LAM.value for e in eh], ref.LAM) / ref.LAM,
                pooled_h.LAM.value - ref.LAM, pooled_h.LAM.se))
        end
        println("bias: ", name, " ε=", ε, " done")
    end
    write_csv("bias_vs_q.csv",
        ["system", "eps", "q", "n", "DET", "LAM", "L", "TT",
         "E_orig_DET", "bias_orig_DET", "bias_ros_DET", "se_ros_DET", "pred_DET",
         "E_halo_DET", "bias_halo_DET", "se_halo_DET",
         "E_orig_LAM", "bias_orig_LAM", "bias_ros_LAM", "se_ros_LAM", "pred_LAM",
         "E_halo_LAM", "bias_halo_LAM", "se_halo_LAM"], rows)
end

# Relative RMSE against the number of blocks at fixed q.
function exp_n(; K=10_000, q=100, ε=0.1, reps=100,
               ns=unique(round.(Int, 10 .^ (0.5:0.25:4.5))))
    rows = []
    for (name, gen) in pairs(SYSTEMS)
        x = gen(K; rng=Xoshiro(1))
        ref = reference(x, ε)
        for n in ns
            rng = Xoshiro(n)
            mo = [mean_of_ratios(original_sample(x, ε, q, n; rng)) for _ in 1:reps]
            eh = [estimates(sample_blocks(x, ε, q, n; rng)) for _ in 1:reps]
            push!(rows, (name, q, n,
                rmse(getfield.(mo, :DET), ref.DET) / ref.DET,
                rmse([e.DET.value for e in eh], ref.DET) / ref.DET,
                mean(e.DET.se for e in eh) / ref.DET,
                abs(det_truncation_factor(q, 2, ref.L) - 1),
                rmse(getfield.(mo, :LAM), ref.LAM) / ref.LAM,
                rmse([e.LAM.value for e in eh], ref.LAM) / ref.LAM,
                mean(e.LAM.se for e in eh) / ref.LAM,
                abs(lam_truncation_factor(q, 2, ref.TT) - 1)))
        end
        println("n: ", name, " done")
    end
    write_csv("error_vs_n.csv",
        ["system", "q", "n", "E_orig_DET", "E_halo_DET", "se_halo_DET", "floor_DET",
         "E_orig_LAM", "E_halo_LAM", "se_halo_LAM", "floor_LAM"], rows)
end

# Relative RMSE against the series length with the fast sampling rule n = K / q.
function exp_K(; q=100, ε=0.1, reps=100, Ks=[1000, 2000, 5000, 10_000, 20_000, 50_000, 100_000])
    rows = []
    for (name, gen) in pairs(SYSTEMS), K in Ks
        x = gen(K; rng=Xoshiro(1))
        ref = reference(x, ε)
        n = K ÷ q
        rng = Xoshiro(K)
        mo = [mean_of_ratios(original_sample(x, ε, q, n; rng)) for _ in 1:reps]
        eh = [estimates(sample_blocks(x, ε, q, n; rng)) for _ in 1:reps]
        push!(rows, (name, q, K, n,
            rmse(getfield.(mo, :DET), ref.DET) / ref.DET,
            rmse([e.DET.value for e in eh], ref.DET) / ref.DET,
            abs(det_truncation_factor(q, 2, ref.L) - 1),
            rmse(getfield.(mo, :LAM), ref.LAM) / ref.LAM,
            rmse([e.LAM.value for e in eh], ref.LAM) / ref.LAM,
            abs(lam_truncation_factor(q, 2, ref.TT) - 1)))
        println("K: ", name, " K=", K, " done")
    end
    write_csv("error_vs_K.csv",
        ["system", "q", "K", "n", "E_orig_DET", "E_halo_DET", "floor_DET",
         "E_orig_LAM", "E_halo_LAM", "floor_LAM"], rows)
end

# Coverage of the nominal 95% confidence intervals.
function exp_coverage(; K=10_000, ε=0.1, reps=1000, qs=(1, 8, 32, 128), ns=(100, 1000, 10_000))
    z = normal_quantile(0.975)
    names = (:RR, :DET, :LAM, :L, :TT)
    rows = []
    for (name, gen) in pairs(SYSTEMS)
        x = gen(K; rng=Xoshiro(1))
        ref = reference(x, ε)
        for q in qs, n in ns
            rng = Xoshiro(q * n)
            hits = zeros(Int, length(names)); valid = zeros(Int, length(names))
            for _ in 1:reps
                e = estimates(sample_blocks(x, ε, q, n; rng))
                for (k, nm) in enumerate(names)
                    est = getfield(e, nm)
                    isfinite(est.value) && isfinite(est.se) || continue
                    valid[k] += 1
                    hits[k] += abs(est.value - getfield(ref, nm)) <= z * est.se
                end
            end
            push!(rows, (name, q, n, (hits ./ max.(valid, 1))..., minimum(valid) / reps))
        end
        println("coverage: ", name, " done")
    end
    write_csv("coverage.csv", ["system", "q", "n", "cov_RR", "cov_DET", "cov_LAM", "cov_L", "cov_TT", "valid"], rows)
end

# Requested tolerance against achieved error for the adaptive estimator.
function exp_tolerance(; ε=0.1, q=32, reps=200, Ks=(10_000, 100_000), tols=(0.03, 0.01, 0.003, 0.001))
    rows = []
    for (name, gen) in pairs(SYSTEMS), K in Ks
        x = gen(K; rng=Xoshiro(1))
        ref = reference(x, ε)
        for tol in tols
            rng = Xoshiro(K)
            res = [rqa(x, ε; tol, q, rng) for _ in 1:reps]
            ed = [abs(r.estimates.DET.value - ref.DET) for r in res]
            el = [abs(r.estimates.LAM.value - ref.LAM) for r in res]
            push!(rows, (name, K, tol, mean(ed .> tol), mean(el .> tol), maximum(ed), maximum(el),
                         sqrt(mean(abs2, ed)), sqrt(mean(abs2, el)),
                         mean(r.blocks for r in res), mean(r.evals for r in res), mean(r.evals for r in res) / K^2))
        end
        println("tolerance: ", name, " K=", K, " done")
    end
    write_csv("tolerance.csv",
        ["system", "K", "tol", "viol_DET", "viol_LAM", "maxerr_DET", "maxerr_LAM",
         "rmse_DET", "rmse_LAM", "blocks", "evals", "evals_over_K2"], rows)
end

# Cost of a fixed tolerance against the series length (no reference needed).
function exp_cost(; ε=0.1, q=32, tol=0.01, reps=5, Ks=(10^4, 10^5, 10^6, 10^7, 10^8))
    rows = []
    for name in (:noise, :logistic), K in Ks
        x = SYSTEMS[name](K; rng=Xoshiro(1))
        rng = Xoshiro(K)
        rqa(x, ε; tol, q, rng)                       # warm-up
        t = @elapsed res = [rqa(x, ε; tol, q, rng) for _ in 1:reps]
        push!(rows, (name, K, tol, mean(r.blocks for r in res), mean(r.evals for r in res), t / reps,
                     mean(r.estimates.DET.value for r in res), mean(r.estimates.LAM.value for r in res)))
        println("cost: ", name, " K=", K, " done")
    end
    write_csv("cost_vs_K.csv", ["system", "K", "tol", "blocks", "evals", "seconds", "DET", "LAM"], rows)
end

# Distance evaluations and time needed for a standard error of 0.01, against q.
function exp_efficiency(; K=100_000, ε=0.1, budget=2_000_000_000, target=0.01,
                        qs=(1, 2, 4, 8, 16, 32, 64, 128, 256, 512))
    rows = []
    systems = (pairs(SYSTEMS)..., :pink => (K; rng) -> colored_noise(K; rng, β=1.0))
    for (name, gen) in systems
        x = gen(K; rng=Xoshiro(1))
        for q in qs
            n = clamp(budget ÷ (q + 2)^2, 2000, 4_000_000)
            sample_blocks(x, ε, q, 16; rng=Xoshiro(q))
            t = @elapsed s = sample_blocks(x, ε, q, n; rng=Xoshiro(q))
            e = estimates(s)
            # blocks needed so that se = target, from se^2 proportional to 1 / n
            nd = n * (e.DET.se / target)^2; nl = n * (e.LAM.se / target)^2
            push!(rows, (name, q, n, s.evals, nd * s.evals, nl * s.evals, nd * t / n, nl * t / n, t / (n * s.evals)))
        end
        println("efficiency: ", name, " done")
    end
    write_csv("efficiency_vs_q.csv",
        ["system", "q", "n", "evals_per_block", "evals_DET", "evals_LAM", "seconds_DET", "seconds_LAM", "seconds_per_eval"], rows)
end

# Long-memory series: coloured noise with spectrum 1 / f^β.
function exp_colored(; K=5000, ε=0.1, nseries=10, reps=20, qs=(100, 200, 400), betas=0:0.25:2)
    rows = []
    for β in betas, q in qs
        n = K ÷ q
        eo = Float64[]; eh = Float64[]; lo = Float64[]; lh = Float64[]
        for sidx in 1:nseries
            x = colored_noise(K; rng=Xoshiro(sidx), β)
            ref = reference(x, ε)
            rng = Xoshiro(1000 * sidx + q)
            for _ in 1:reps
                mo = mean_of_ratios(original_sample(x, ε, q, n; rng))
                e = estimates(sample_blocks(x, ε, q, n; rng))
                push!(eo, (mo.DET - ref.DET) / ref.DET); push!(eh, (e.DET.value - ref.DET) / ref.DET)
                push!(lo, (mo.LAM - ref.LAM) / ref.LAM); push!(lh, (e.LAM.value - ref.LAM) / ref.LAM)
            end
        end
        r(v) = sqrt(mean(abs2, v))
        push!(rows, (β, q, n, r(eo), mean(eo), r(eh), mean(eh), r(lo), mean(lo), r(lh), mean(lh)))
    end
    write_csv("colored_noise.csv",
        ["beta", "q", "n", "E_orig_DET", "relbias_orig_DET", "E_halo_DET", "relbias_halo_DET",
         "E_orig_LAM", "relbias_orig_LAM", "E_halo_LAM", "relbias_halo_LAM"], rows)
end

const EXPERIMENTS = Dict("bias" => exp_bias, "n" => exp_n, "K" => exp_K, "coverage" => exp_coverage,
                         "tolerance" => exp_tolerance, "cost" => exp_cost,
                         "efficiency" => exp_efficiency, "colored" => exp_colored)

for name in (isempty(ARGS) ? ["bias", "n", "K", "coverage", "tolerance", "cost", "efficiency", "colored"] : ARGS)
    t = @elapsed EXPERIMENTS[name]()
    @printf("%s finished in %.1f s\n", name, t)
end
