import sys
import numpy as np
import common as c
import importlib

costs = importlib.import_module("11_costs")


def beta_from_ci(mu, lo, hi):
    sd = (hi - lo) / 3.92
    k = mu * (1 - mu) / sd ** 2 - 1
    return mu * k, (1 - mu) * k


def q(x):
    return [float(np.median(x)), float(np.quantile(x, .025)), float(np.quantile(x, .975))]


def harms(D, stem):
    n = len(D)
    U = costs.unit_draws(n)
    rng = np.random.default_rng([20261213, 8])
    a, b = beta_from_ci(0.26, 0.18, 0.34)
    r_ae = rng.beta(a, b, n)
    r_chg = rng.beta(60, 5021 - 60, n)
    r_jd = rng.beta(75, 8984 - 75, n)
    months = rng.uniform(4, 6, n)
    out = {"rates": {"any_ae": [a, b], "change": [60, 4961], "jaundice": [75, 8909], "months": [4, 6]}, "results": {}}
    for key in costs.KEYS:
        R = {}
        for arm in ["1", "2", "3", "5"]:
            fp = np.array([e["r"][key][arm]["fp"] for e in D])
            ex = np.array([e["r"][key][arm]["extra"] for e in D])
            ae, chg, jd = fp * r_ae, fp * r_chg, fp * r_jd
            cost_fp = fp * U["tx"]
            R[arm] = dict(fp=q(fp), child_months=q(fp * months), any_ae=q(ae), change=q(chg), jaundice=q(jd),
                          cost_fp=q(cost_fp), ae_per_extra=float(ae.mean() / ex.mean()),
                          jaundice_per_extra=float(jd.mean() / ex.mean()),
                          cost_fp_per_extra=float(cost_fp.mean() / ex.mean()))
        out["results"][key] = R
    c.save(out, stem + ".json", indent=1)
    f = lambda x: f"{x[0]:,.2f} ({x[1]:,.2f} to {x[2]:,.2f})"
    L = []
    for key, R in out["results"].items():
        L.append(key)
        for arm, x in R.items():
            L.append(f"  arm {arm}: fp {f(x['fp'])}; child-months {f(x['child_months'])}; any AE {f(x['any_ae'])}; change {f(x['change'])}; "
                     f"jaundice {f(x['jaundice'])}; cost_fp {f(x['cost_fp'])}; AE/extra {x['ae_per_extra']:.2f}; "
                     f"jaundice/extra {x['jaundice_per_extra']:.3f}; cost_fp/extra {x['cost_fp_per_extra']:,.0f}")
    c.write("\n".join(L), stem + ".txt")


if __name__ == "__main__":
    for name in sys.argv[1:] or ["base", "spec54", "spec97"]:
        harms(c.load(f"alt_{name}.json"), f"fp_harms_{name}")
        print("harms", name, "done", flush=True)
