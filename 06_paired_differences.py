import numpy as np
import common as c

rng = np.random.default_rng(1)


def s(a):
    a = np.array(a, float)
    a = a[np.isfinite(a)]
    return f"{np.median(a):.3g} ({np.percentile(a, 2.5):.3g} to {np.percentile(a, 97.5):.3g}) mean {a.mean():.3g}"


def mcse_med(a, B=500):
    a = np.array(a, float)
    a = a[np.isfinite(a)]
    bs = [np.median(rng.choice(a, len(a))) for _ in range(B)]
    lo = [np.percentile(rng.choice(a, len(a)), 2.5) for _ in range(B)]
    hi = [np.percentile(rng.choice(a, len(a)), 97.5) for _ in range(B)]
    return np.std(bs), np.std(lo), np.std(hi)


if __name__ == "__main__":
    d = c.load("draws.json")
    out = []
    thr = {"extra": 1, "averted": 0.5, "averted_tpt": 0.5, "yield_per_1000": 1, "fp_per_extra": 5}
    for pth, r in [("clin", 1), ("clin", 2), ("clin", 4)]:
        R = [x["r"][f"{pth}_{r}"] for x in d]
        out.append(f"=== {pth} rounds {r}")
        for k in ["extra", "averted", "averted_tpt", "yield_per_1000", "fp_per_extra"]:
            for a, b in [("1", "2"), ("3", "1"), ("3", "2"), ("4", "1")]:
                if k in ("yield_per_1000", "fp_per_extra") and "4" in (a, b):
                    continue
                if k in ("yield_per_1000", "fp_per_extra") and r > 1 and "3" not in (a, b):
                    continue
                dif = [x[a][k] - x[b][k] for x in R]
                dd = np.array(dif, float)
                dd = dd[np.isfinite(dd)]
                t = thr[k]
                out.append(f"  {k} {a}-{b}: {s(dif)}; P>0 {np.mean(dd > 0):.3f}; P>{t} {np.mean(dd > t):.3f}; P<-{t} {np.mean(dd < -t):.3f}")
        for a in ["1", "2", "3", "4"]:
            for k in ["extra", "averted"]:
                v = [x[a][k] for x in R]
                m1, m2, m3 = mcse_med(v)
                out.append(f"  MCSE {a} {k}: median {np.median(v):.3g} mcse {m1:.3f}; 2.5pct mcse {m2:.3f}; 97.5pct mcse {m3:.3f}; mean mcse {np.std(v) / np.sqrt(len(v)):.3f}")
    P = [x["p"] for x in d]
    out.append("unique fraction screened at 4 rounds (1-(1-c)^4): " + s([1 - (1 - p["c_chw"]) ** 4 for p in P]))
    out.append("rounds coverage c_chw: " + s([p["c_chw"] for p in P]))
    c.write("\n".join(out), "paired_differences.txt")
    print("paired done")
