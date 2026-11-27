"""Time each method needs to reach a target RMSE, from results/compare_rma_t<threads>.csv.

Usage: .venv/bin/python bench/summary.py 16 1
Times are interpolated log-log between the measured budgets; "-" means the target
lies outside the measured range.
"""
import csv, math, pathlib, sys
from collections import defaultdict

RES = pathlib.Path(__file__).resolve().parent.parent / "results"
TARGETS = (3e-3, 1e-3, 3e-4, 1e-4)


def time_at(curve, target):
    c = sorted(curve, reverse=True)
    for (e1, t1), (e2, t2) in zip(c, c[1:]):
        if e1 >= target >= e2 and e1 > e2:
            w = (math.log(e1) - math.log(target)) / (math.log(e1) - math.log(e2))
            return math.exp(math.log(t1) + w * (math.log(t2) - math.log(t1)))
    return float("nan")


def summarise(threads):
    rows = list(csv.DictReader(open(RES / f"compare_rma_t{threads}.csv")))
    out = []
    for quant in ("DET", "LAM"):
        for system in ("noise", "logistic", "lorenz"):
            for K in ("10000", "100000"):
                curves = defaultdict(list)
                for r in rows:
                    if r["system"] == system and r["K"] == K:
                        curves[(r["method"], r["q"])].append((float(r[f"rmse_{quant}"]), float(r[f"time_{quant}"])))
                for target in TARGETS:
                    rma = time_at(curves[("RMA.jl", "1")], target)
                    ours = {k[1]: time_at(c, target) for k, c in curves.items() if k[0] == "StatRQA"}
                    ours = {q: t for q, t in ours.items() if not math.isnan(t)}
                    q, t = min(ours.items(), key=lambda kv: kv[1]) if ours else ("-", float("nan"))
                    out.append((quant, system, K, target, rma, t, q, ours.get("32", float("nan"))))
    return out


if __name__ == "__main__":
    for threads in sys.argv[1:] or ["16"]:
        print(f"\n== {threads} thread(s): milliseconds to reach the target RMSE ==")
        print(f"{'':4s}{'system':9s}{'K':>7s}{'target':>8s}{'RMA.jl':>10s}{'StatRQA':>10s}{'(q)':>5s}{'ratio':>7s}{'q=32':>10s}{'ratio':>7s}")
        for quant, system, K, target, rma, t, q, t32 in summarise(threads):
            f = lambda v: f"{v * 1e3:10.3f}" if not math.isnan(v) else f"{'-':>10s}"
            r = lambda a, b: f"{a / b:7.1f}" if not (math.isnan(a) or math.isnan(b)) else f"{'-':>7s}"
            print(f"{quant:4s}{system:9s}{K:>7s}{target:8.0e}{f(rma)}{f(t)}{q:>5s}{r(rma, t)}{f(t32)}{r(rma, t32)}")
