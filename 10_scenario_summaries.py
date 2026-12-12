import os
import numpy as np
import model as m
import common as c

NAMES = {"1": "household", "2": "sentinel", "3": "rounds", "4": "private", "5": "combination"}
COMPONENTS = ["stool_only", "second_only", "both_required", "hh_index_mix", "hh_low_reach", "hh_prev_1.2", "age_strata"]
ALTERNATIVES = ["base", "hh_prev_1.2", "hh_index_mix", "spec97", "spec54", "funrep0", "funrep25", "funrep50",
                "keep_all", "lag14", "cfr_slope", "sev_cfr_hi", "tpt_harm", "rural075"]


def med(v):
    v = np.array(v, float)
    v = v[np.isfinite(v)]
    return float(np.median(v)) if len(v) else float("nan")


def components(out):
    def report(name, D, paths=("clin_1", "clin_4", "alg_1")):
        out.append(f"=== {name}")
        for pk in paths:
            R = [x["r"][pk] for x in D]
            ranks = {k: m.rank_probs(R, arms, key, hi) for k, lab, arms, key, hi in m.RANKS if k in "ABEGH"}
            out.append(f" {pk}: " + " | ".join(
                f"{a}: extra {c.ui([r[a]['extra'] for r in R])} yield {c.ui([r[a]['yield_per_1000'] for r in R])} fpx {c.ui([r[a]['fp_per_extra'] for r in R])} "
                f"tested/x {c.ui([r[a]['tested_per_extra'] for r in R])} av {c.ui([r[a]['averted'] for r in R])} avtpt {c.ui([r[a]['averted_tpt'] for r in R])} "
                f"tx100 {c.ui([r[a]['tx_per_100_screened'] for r in R])}" for a in ("1", "2", "3")))
            out.append("    ranks " + str({k: {a: round(100 * v, 1) for a, v in vv.items()} for k, vv in ranks.items()}))
    report("base", c.load("draws.json"))
    for s in COMPONENTS:
        D = c.load(f"components_{s}.json")
        report(s, D)
        if s.startswith("hh"):
            out.append("   contact prevalence used " + c.ui([x["p"]["prev_contacts"] for x in D]) + " implied hh share " + c.ui([x["p"]["hh_share_implied"] for x in D]))
    S = c.load("components_stoch.json")
    nd = len(S) // 5
    out.append(f"=== stochastic vs parameter uncertainty ({nd} draws x 5 child replicates)")
    for pk in ("clin_1", "clin_4"):
        for a in ("1", "2", "3", "4"):
            for k in ("extra", "averted"):
                v = np.array([x["r"][pk][a][k] for x in S]).reshape(nd, 5)
                within, total = v.var(axis=1, ddof=1).mean(), v.var(ddof=1)
                out.append(f"  {pk} arm {a} {k}: within-draw (stochastic) share of total variance {100 * within / total:.1f}%  (stochastic SD {np.sqrt(within):.3g}, total SD {np.sqrt(total):.3g})")


def alternatives(out):
    J = {}
    for name in ALTERNATIVES:
        D = c.load(f"alt_{name}.json")
        P = [d["p"] for d in D]
        out.append(f"##### {name}  redrawn draws: {sum(p['rejected'] > 0 for p in P)} (total redraws {sum(p['rejected'] for p in P):.0f})")
        for key in ("clin_1", "clin_4"):
            R = [d["r"][key] for d in D]
            base_deaths = [r["0"]["deaths"] * p["cases100k"] for r, p in zip(R, P)]
            out.append(f"== {key}: cases/100k {c.ui_mean([p['cases100k'] for p in P])}; baseline diagnosed {c.ui_mean([r['0']['det'] for r in R])}; baseline deaths/100k {c.ui_mean(base_deaths)} (means)")
            for a in ["1", "2", "3", "4", "5"]:
                g = lambda k: [r[a][k] for r in R]
                out.append(f"  {a} {NAMES[a]}: extra {c.ui_mean(g('extra'))}; averted {c.ui_mean(g('averted'))}; averted+TPT {c.ui_mean(g('averted_tpt'))}; "
                           f"screened {c.ui_mean(g('screened'), '{:.4g}')}; tested/extra(median) {np.nanmedian(g('tested_per_extra')):.4g}; FP/extra(median) {np.nanmedian(g('fp_per_extra')):.3g}; "
                           f"tx/100 scr {c.ui_mean(g('tx_per_100_screened'))}; found_first {c.ui_mean(g('found_first'))}; first_alive_late {c.ui_mean(g('found_first_alive_late'))}")
            for code, lab, arms, k, hi in m.RANKS:
                if code in "ABEGH":
                    out.append(f"  rank {code} {lab}: {m.rank_probs(R, arms, k, hi)}")
        R = [d["r"]["clin_1"] for d in D]
        R4 = [d["r"]["clin_4"] for d in D]
        o = {"redrawn": int(sum(p["rejected"] > 0 for p in P)), "redraws": int(sum(p["rejected"] for p in P))}
        for a in ["1", "2", "3", "4"]:
            for k in ["extra", "averted", "averted_tpt", "fp_per_extra", "tx_per_100_screened", "tested_per_extra"]:
                o[f"{a}_{k}"] = med([r[a][k] for r in R])
        o["4r_3_extra"] = med([r["3"]["extra"] for r in R4])
        o["4r_3_averted"] = med([r["3"]["averted"] for r in R4])
        o["base_deaths"] = med([r["0"]["deaths"] * p["cases100k"] for r, p in zip(R, P)])
        for code, lab, arms, k, hi in m.RANKS:
            if code in "ABEGH":
                o["rank" + code] = m.rank_probs(R, arms, k, hi)
                o["rank4" + code] = m.rank_probs(R4, arms, k, hi)
        if "tpt_harm_share" in P[0]:
            o["tpt_harm_share"] = float(np.mean([p["tpt_harm_share"] for p in P]))
        J[name] = o
    c.save(J, "alternatives_medians_ranks.json", indent=1)


def household_cap(out):
    d = c.load("draws.json")
    share = np.array([x["p"]["hh_share_implied"] for x in d])
    for cap in [None, 0.30]:
        keep = [x for x, s in zip(d, share) if cap is None or s <= cap]
        out.append(f"=== household share cap {cap}: {len(keep)} draws, contact share median {np.median([x['p']['hh_share_implied'] for x in keep]) * 100:.1f}%")
        for pr in ["clin_1", "clin_2", "clin_4", "alg_1"]:
            rs = [x["r"][pr] for x in keep]
            parts = []
            for code, lab, arms, key, hi in m.RANKS:
                p = m.rank_probs(rs, arms, key, hi)
                top = max(p, key=p.get)
                parts.append(f"{code}:{top}({p[top]:.2f})")
            out.append(pr + " " + " ".join(parts))


if __name__ == "__main__":
    a, b, h = [], [], []
    components(a)
    alternatives(b)
    household_cap(h)
    c.write("\n".join(a), "component_scenarios.txt")
    c.write("\n\n".join(b), "alternative_analyses.txt")
    c.write("\n".join(h), "household_cap.txt")
    print("summaries done")
