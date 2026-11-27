# Test systems. Every series is rescaled to [0, 1] so that thresholds are comparable.
using Random, FFTW

rescale(x) = (x .- minimum(x)) ./ (maximum(x) - minimum(x))

white_noise(K; rng) = rand(rng, K)

function logistic(K; rng, r=4.0, transient=1000)
    x = Vector{Float64}(undef, K)
    u = 0.1 + 0.8 * rand(rng)
    for _ in 1:transient; u = r * u * (1 - u); end
    for t in 1:K
        u = r * u * (1 - u); x[t] = u
    end
    return x
end

# x-coordinate of the Lorenz system (σ = 10, ρ = 28, β = 8/3), RK4 with step `dt`,
# one sample every `stride` steps.
function lorenz_x(K; rng, dt=0.01, stride=5, transient=5000)
    f(u) = (10 * (u[2] - u[1]), u[1] * (28 - u[3]) - u[2], u[1] * u[2] - 8 / 3 * u[3])
    ax(u, k, c) = (u[1] + c * k[1], u[2] + c * k[2], u[3] + c * k[3])
    function step(u)
        k1 = f(u); k2 = f(ax(u, k1, dt / 2)); k3 = f(ax(u, k2, dt / 2)); k4 = f(ax(u, k3, dt))
        return (u[1] + dt / 6 * (k1[1] + 2k2[1] + 2k3[1] + k4[1]),
                u[2] + dt / 6 * (k1[2] + 2k2[2] + 2k3[2] + k4[2]),
                u[3] + dt / 6 * (k1[3] + 2k2[3] + 2k3[3] + k4[3]))
    end
    u = (1.0 + rand(rng), 1.0 + rand(rng), 20.0 + rand(rng))
    for _ in 1:transient; u = step(u); end
    x = Vector{Float64}(undef, K)
    for t in 1:K
        for _ in 1:stride; u = step(u); end
        x[t] = u[1]
    end
    return rescale(x)
end

# Gaussian noise with power spectrum 1 / f^β (Timmer & König 1995).
function colored_noise(K; rng, β=1.0)
    nf = K ÷ 2
    spec = zeros(ComplexF64, nf + 1)
    for k in 1:nf
        spec[k + 1] = (randn(rng) + im * randn(rng)) / (k^(β / 2))
    end
    iseven(K) && (spec[end] = real(spec[end]))
    return rescale(irfft(spec, K))
end

const SYSTEMS = (noise = white_noise, logistic = logistic, lorenz = lorenz_x)
