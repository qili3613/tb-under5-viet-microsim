import numpy as np
import model as m
import common as c

CAL = ["inc014", "share04_inc", "share04_notif", "f_unrep", "rho_priv", "p_private", "care_delay_median",
       "p_adm_sev", "p_adm_non", "p_soc", "s_sev"]


def rejected_sets(P, fix=None):
    rej = []
    for i, p in enumerate(P):
        rng = np.random.default_rng([m.SEED, i, 0])
        for _ in range(int(p["rejected"])):
            rej.append(m.draw_params(rng, fix))
    return rej


def ks(a, b):
    x = np.sort(np.concatenate([a, b]))
    fa = np.searchsorted(np.sort(a), x, side="right") / len(a)
    fb = np.searchsorted(np.sort(b), x, side="right") / len(b)
    return np.max(abs(fa - fb))


def sp(a, b):
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return np.corrcoef(ra, rb)[0, 1]


def qq(v):
    v = np.asarray(v, float)
    return f"{np.median(v):.4g} ({np.percentile(v, 2.5):.4g} to {np.percentile(v, 97.5):.4g})"


def report(label, P, fix, keys_cmp):
    rej = rejected_sets(P, fix)
    allp = P + rej
    out = [f"=== {label}", f"accepted {len(P)}, rejected input sets {len(rej)}, draws redrawn {sum(p['rejected'] > 0 for p in P)}, "
           f"attempted {len(allp)}, share of attempted input sets rejected {100 * len(rej) / len(allp):.1f}%"]
    out.append("input | all drawn (before calibration) median (2.5 to 97.5) | accepted (after calibration) | KS distance | shift of median as fraction of IQR")
    rows = []
    for k in keys_cmp:
        a = np.array([p[k] for p in P], float)
        al = np.array([p[k] for p in allp], float)
        iqr = np.percentile(al, 75) - np.percentile(al, 25) or 1
        rows.append((ks(a, al), k, qq(al), qq(a), (np.median(a) - np.median(al)) / iqr))
    for d, k, qa, qc, sh in sorted(rows, reverse=True):
        out.append(f"{k} | {qa} | {qc} | {d:.3f} | {sh:+.3f}")
    names = [k for k in CAL if len(set(np.round([p[k] for p in P], 12))) > 1]
    pairs = []
    for i1, a in enumerate(names):
        for b in names[i1 + 1:]:
            pairs.append((abs(sp([p[a] for p in P], [p[b] for p in P])), a, b, sp([p[a] for p in P], [p[b] for p in P])))
    pairs.sort(reverse=True)
    out.append("largest Spearman correlations among calibration-related inputs in accepted draws (all are independent before calibration): "
               + "; ".join(f"{a} vs {b} {v:+.2f}" for _, a, b, v in pairs[:6]))
    lam = np.log([p["lam"] for p in P])
    fun = np.array([p["f_unrep"] for p in P])
    rpub = np.array([p["r_pub"] for p in P])
    rho = np.array([p["rho_priv"] for p in P])
    dx = np.array([p["dx_target"] for p in P])
    if len(set(fun)) > 1:
        out.append(f"Spearman: f_unrep vs public notification prob {sp(fun, rpub):+.2f}; f_unrep vs log daily rate {sp(fun, lam):+.2f}; "
                   f"rho_priv vs public notification {sp(rho, rpub):+.2f}; dx target vs log rate {sp(dx, lam):+.2f}")
    else:
        out.append(f"Spearman: rho_priv vs public notification {sp(rho, rpub):+.2f}; dx target vs log rate {sp(dx, lam):+.2f}")
    return out


if __name__ == "__main__":
    keys = m.NAMES + ["cdr_target", "dx_target", "incidence"]
    base = [x["p"] for x in c.load("draws.json")]
    out = report("base case", base, None, keys)
    f0 = [x["p"] for x in c.load("alt_funrep0.json")]
    out += report("unreported treatment share fixed at 0", f0, {"f_unrep": 0.0}, [k for k in keys if k != "f_unrep"])
    c.write("\n".join(out), "calibration.txt")
    print("calibration done")
