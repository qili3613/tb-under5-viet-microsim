import numpy as np
import model as m
import common as c


def rank(a):
    return np.argsort(np.argsort(a, axis=0), axis=0).astype(float)


def outcomes(d):
    R = [x["r"]["clin_1"] for x in d]
    return {"extra, household": [r["1"]["extra"] for r in R],
            "extra, sentinel": [r["2"]["extra"] for r in R],
            "extra, rounds": [r["3"]["extra"] for r in R],
            "extra, private": [r["4"]["extra"] for r in R],
            "per 1,000 screened, household": [r["1"]["yield_per_1000"] for r in R],
            "per 1,000 screened, sentinel": [r["2"]["yield_per_1000"] for r in R],
            "efficiency difference, sentinel minus household": [r["2"]["yield_per_1000"] - r["1"]["yield_per_1000"] for r in R],
            "deaths averted, household with preventive treatment": [r["1"]["averted_tpt"] for r in R],
            "deaths averted, sentinel": [r["2"]["averted"] for r in R]}


if __name__ == "__main__":
    d = c.load("draws.json")
    P = [x["p"] for x in d]
    X = np.array([[p[k] for k in m.PRCC_INPUTS] for p in P])
    outs = outcomes(d)
    rng = np.random.default_rng([m.SEED, 77])
    B = int(c.os.environ.get("NBOOT", "1000"))
    idx = [rng.integers(0, len(P), len(P)) for _ in range(B)]
    tab, L1, L2, L3 = {}, ["outcome | input | PRCC | decile means monotone (sign changes in 9 steps)"], [], []
    L3.append("outcome | input | PRCC | 95% bootstrap interval (" + str(B) + " resamples of the draws)")
    nonmono, bad, n = [], [], 0
    for name, y in outs.items():
        y = np.array(y, float)
        pc = m.prcc(X, y)
        tab[name] = dict(zip(m.PRCC_INPUTS, pc))
        boot = np.array([m.prcc(X[b], y[b]) for b in idx])
        lo, hi = np.nanpercentile(boot, 2.5, axis=0), np.nanpercentile(boot, 97.5, axis=0)
        tab[name + " (2.5%)"] = dict(zip(m.PRCC_INPUTS, lo))
        tab[name + " (97.5%)"] = dict(zip(m.PRCC_INPUTS, hi))
        for j in np.argsort(-np.abs(pc)):
            if abs(pc[j]) >= 0.1:
                L3.append(f"{name} | {m.PRCC_INPUTS[j]} | {pc[j]:+.2f} | {lo[j]:+.2f} to {hi[j]:+.2f}")
        ok = np.isfinite(y)
        Xo, yo = X[ok], y[ok]
        Rk, ry = rank(Xo), rank(yo)
        for j in np.argsort(-np.abs(pc)):
            v = pc[j]
            if abs(v) < 0.2:
                continue
            x = X[:, j]
            q = np.quantile(x[ok], np.linspace(0, 1, 11))
            b = np.clip(np.searchsorted(q, x[ok], side="right") - 1, 0, 9)
            mm = [np.mean(y[ok][b == k]) for k in range(10)]
            ch = int(np.sum(np.sign(np.diff(mm)) != np.sign(v)))
            L1.append(f"{name} | {m.PRCC_INPUTS[j]} | {v:+.2f} | {ch}")
            if ch > 2:
                nonmono.append((name, m.PRCC_INPUTS[j], round(v, 2), ch))
            n += 1
            others = np.column_stack([np.ones(len(ry)), np.delete(Rk, j, axis=1)])
            ex = Rk[:, j] - others @ np.linalg.lstsq(others, Rk[:, j], rcond=None)[0]
            ey = ry - others @ np.linalg.lstsq(others, ry, rcond=None)[0]
            q = np.quantile(ex, np.linspace(0, 1, 11))
            b = np.clip(np.searchsorted(q, ex, side="right") - 1, 0, 9)
            mm = [ey[b == k].mean() for k in range(10)]
            ch2 = int(np.sum(np.sign(np.diff(mm)) != np.sign(v)))
            L2.append(f"{name} | {m.PRCC_INPUTS[j]} | {v:+.2f} | {ch2}")
            if ch2 > 2:
                bad.append((name, m.PRCC_INPUTS[j], round(v, 2), ch2))
    L1.append("inputs with |PRCC|>=0.2 whose raw decile means changed direction more than twice: " + str(nonmono))
    L2.append(f"{n} input-outcome pairs checked on partial residuals; pairs with more than 2 direction changes: {bad}")
    c.write("\n".join(L1 + ["", "Partial residual check"] + L2), "prcc_monotonicity.txt")
    c.write("\n".join(L3), "prcc_intervals.txt")
    c.save(tab, "prcc_full_clin1.json")
    print("prcc done")
