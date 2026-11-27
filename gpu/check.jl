# Correctness of the GPU kernel: its block counts must equal those of the CPU kernel
# exactly, on the same Float32 data and the same corners.
#   julia -t 16 --project=gpu gpu/check.jl
using StatRQA, KernelAbstractions, Metal, Random, Test
using StatRQA: block_counts_bits!, halo_width
include(joinpath(@__DIR__, "..", "experiments", "systems.jl"))

function cpu_counts(x, ε, q, corners; theiler=1)
    rp = RP(x, ε; theiler)
    T = q + 2
    M = Vector{UInt64}(undef, T); D = similar(M); V = similar(M)
    C = Matrix{Int32}(undef, 5, size(corners, 2))
    for s in axes(corners, 2)
        c = block_counts_bits!(M, D, V, rp, Int(corners[1, s]), Int(corners[2, s]), q, 2, 2, true)
        C[:, s] .= (c.B, c.AD, c.ND, c.AV, c.NV)
    end
    return C
end

@testset "GPU kernel equals CPU kernel" begin
    rng = Xoshiro(11)
    for (name, gen) in pairs(SYSTEMS), (K, q, th) in ((500, 30, 1), (5000, 16, 0), (200, 1, 3), (20_000, 8, 1))
        x = Float32.(gen(K; rng)); ε = 0.1f0
        corners = rand(rng, Int32(2 - q):Int32(K), 2, 20_000)
        ref = cpu_counts(x, ε, q, corners; theiler=th)
        @test block_counts_gpu(x, ε, q, corners; theiler=th) == ref              # KernelAbstractions CPU backend
        @test block_counts_gpu(MtlArray(x), ε, q, corners; theiler=th) == ref    # Metal
    end
end

x = Float32.(logistic(1_000_000; rng=Xoshiro(1)))
xd = MtlArray(x)
ref = estimates(sample_moments(x, 0.1f0, 30, 2_000_000; rng=Xoshiro(2)))
gpu = estimates(sample_moments_gpu(xd, 0.1f0, 30, 2_000_000; rng=Xoshiro(3)))
println("CPU  ", ref.DET, "   ", ref.LAM)
println("GPU  ", gpu.DET, "   ", gpu.LAM)
r = rqa(xd, 0.1f0; tol=0.002, q=30, sampler=sample_moments_gpu, rng=Xoshiro(4))
println("rqa on GPU: ", r.estimates.DET, "  ", r.estimates.LAM, "  blocks=", r.blocks, " converged=", r.converged)
