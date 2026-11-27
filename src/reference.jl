"""
    reference(x, ε; lmin=2, vmin=2, theiler=1) -> NamedTuple

Exact full-plot quantifiers (the "traditional" values), computed in O(K^2) time and
O(1) memory per thread by scanning diagonals and columns of the lazy plot.
Returns `RR, DET, LAM, L, TT` and the raw `counts`.
"""
function reference(x, ε; lmin::Int=2, vmin::Int=2, theiler::Int=1)
    rp = RP(x, ε; theiler)
    K = rp.K
    nt = Threads.nthreads()

    # Diagonals b - a = k >= 0. By symmetry k > 0 counts twice.
    ks = collect(max(theiler, 0):(K - 1))
    # Interleave offsets so that every task gets long and short diagonals.
    dparts = [ks[p:nt:end] for p in 1:nt]
    dtasks = map(dparts) do part
        Threads.@spawn begin
            B = 0; AD = 0; ND = 0
            for k in part
                w = k == 0 ? 1 : 2
                run = 0
                @inbounds for a in 1:(K - k)
                    if _dist(x[a], x[a + k]) <= ε
                        run += 1
                    elseif run > 0
                        B += w * run
                        if run >= lmin
                            AD += w * run; ND += w
                        end
                        run = 0
                    end
                end
                if run > 0
                    B += w * run
                    if run >= lmin
                        AD += w * run; ND += w
                    end
                end
            end
            (B, AD, ND)
        end
    end

    vtasks = map(_chunks(K, nt)) do cols
        Threads.@spawn begin
            AV = 0; NV = 0
            for b in cols
                run = 0
                for a in 1:K
                    if rp(a, b)
                        run += 1
                    elseif run > 0
                        if run >= vmin
                            AV += run; NV += 1
                        end
                        run = 0
                    end
                end
                if run >= vmin
                    AV += run; NV += 1
                end
            end
            (AV, NV)
        end
    end

    d = fetch.(dtasks); v = fetch.(vtasks)
    c = RQACounts(sum(first, d), sum(t -> t[2], d), sum(t -> t[3], d),
                  sum(first, v), sum(last, v))
    return (RR = c.B / K^2, DET = c.AD / c.B, LAM = c.AV / c.B,
            L = c.AD / c.ND, TT = c.AV / c.NV, counts = c)
end
