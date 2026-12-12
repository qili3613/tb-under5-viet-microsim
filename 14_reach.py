import numpy as np
import common as c


def q(v):
    v = np.asarray(v, float)
    return [float(x) for x in np.nanpercentile(v, [50, 2.5, 97.5])] + [float(np.nanmean(v))]


if __name__ == "__main__":
    d = c.load("alt_base.json")
    cases = np.array([x["p"]["cases100k"] for x in d])
    out = {"columns": ["median", "2.5%", "97.5%", "mean"], "cases100k": q(cases),
           "baseline_deaths100k": q(cases * np.array([x["r"]["clin_1"]["0"]["deaths"] for x in d])),
           "hh_share_pct": q(100 * np.array([x["p"]["hh_share_implied"] for x in d])), "rows": []}
    for pw in ["clin_1", "clin_2", "clin_4", "alg_1", "alg_2", "alg_4"]:
        for a in ["1", "2", "3", "5"]:
            R = [x["r"][pw][a] for x in d]
            sc = np.array([r["screened"] for r in R], float)
            ff = np.array([r["found_first"] for r in R])
            ex = np.array([r["extra"] for r in R])
            tx = np.array([r["tx_per_100_screened"] for r in R]) * sc / 100
            out["rows"].append({"pw": pw, "arm": a, "ff_pct": q(100 * ff / cases), "extra_pct": q(100 * ex / cases),
                                "nns_ff": q(sc / ff), "tx_pct_u5": q(tx / 1000)})
    c.save(out, "reach.json", indent=1)
    print("reach done")
