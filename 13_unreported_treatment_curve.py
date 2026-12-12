import numpy as np
import common as c

OUTS = [("A", "most extra diagnosed", ["1", "2", "3", "4"], "extra", True),
        ("G", "most deaths averted, case finding", ["1", "2", "3", "4"], "averted", True),
        ("H", "most deaths averted, with preventive treatment", ["1", "2", "3", "4"], "averted_tpt", True),
        ("B", "most extra diagnosed per 1,000 screened", ["1", "2", "3"], "yield_per_1000", True)]


def best(D, pth, arms, key, hi):
    b = []
    for d in D:
        v = {a: d["r"][pth][a][key] for a in arms}
        v = {a: (x if np.isfinite(x) else (-np.inf if hi else np.inf)) for a, x in v.items()}
        b.append(max(v, key=v.get) if hi else min(v, key=v.get))
    return np.array(b)


if __name__ == "__main__":
    D = c.load("alt_base.json")
    f = np.array([d["p"]["f_unrep"] for d in D])
    res = {"n_draws": len(D), "f_quantiles": [float(x) for x in np.percentile(f, [0, 25, 50, 75, 100])], "paths": {}}
    lines = []
    for pth in ("clin_1", "clin_2", "clin_4"):
        P = {}
        for code, lab, arms, key, hi in OUTS:
            b = best(D, pth, arms, key, hi)
            bands = []
            for lo in np.arange(0, 0.5, 0.1):
                msk = (f >= lo) & (f < lo + 0.1 + (1e-9 if lo >= 0.4 else 0))
                bands.append({"band": [round(lo, 2), round(lo + 0.1, 2)], "n": int(msk.sum()),
                              **{a: round(float(np.mean(b[msk] == a)), 3) for a in arms}})
            grid = np.round(np.arange(0.05, 0.451, 0.01), 3)
            curve, ns = {a: [] for a in arms}, []
            for g in grid:
                msk = np.abs(f - g) <= 0.05
                ns.append(int(msk.sum()))
                for a in arms:
                    curve[a].append(round(float(np.mean(b[msk] == a)), 3))
            P[code] = {"label": lab, "bands": bands, "grid": grid.tolist(), "curve": curve, "n_window": ns}
            lines.append(f"{pth} {code} {lab}")
            for bd in bands:
                lines.append("   " + f"{bd['band'][0]:.1f}-{bd['band'][1]:.1f} n={bd['n']}: " + ", ".join(f"{a} {bd[a]:.2f}" for a in arms))
        res["paths"][pth] = P
    c.save(res, "unreported_treatment_curve.json")
    c.write("\n".join(lines), "unreported_treatment_curve.txt")
    print("curve done")
