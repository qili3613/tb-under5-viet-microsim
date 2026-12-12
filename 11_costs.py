import sys
import numpy as np
import common as c

UNIT = {
    "ultra": (29.0 + 1.67 * 1.1777, 0.20, "Xpert Ultra test, Vietnam 2023 (Bull WHO 2026) + stool collection (Mafirakureva 2022, 2019 USD)"),
    "cxr": (2.60, 0.20, "Chest X-ray, Vietnam 2023 (Bull WHO 2026)"),
    "clin": (43.35 * 1.1777, 0.40, "TB assessment at health centre, Indonesia 2019 (Mafirakureva 2022)"),
    "hh": (22.73 * 1.1116, 0.40, "Symptom screen per child contact, home visit, Uganda 2021 (Mafirakureva 2023)"),
    "sent": (3053 * 1.2245 / 1760 / 6, 0.40, "10 nurse minutes, Vietnam nurse salary 2017 (Lung 2019), derived"),
    "round": ((3.70 + 5.56 + 0.28 + 0.09 + 0.13 + 0.06) * 1.1116, 0.40, "Staff and overheads per person screened door to door, Uganda 2021 (Baik 2023)"),
    "tx": (161.03 * 1.1777, 0.40, "TB treatment at health centre, Indonesia 2019 (Mafirakureva 2022)"),
    "tpt": (82.30 * 1.1116, 0.40, "Preventive treatment per child contact, Uganda 2021 (Mafirakureva 2023)"),
}
KEYS = ["clin_1", "clin_2", "clin_4", "alg_1", "alg_2", "alg_4"]
ARMS = ["1", "2", "3", "5", "3m", "3h"]


def gamma(rng, mean, rsd, n):
    k = 1 / rsd ** 2
    return rng.gamma(k, mean / k, n)


def unit_draws(n, scale=None):
    rng = np.random.default_rng([20261213, 99])
    U = {k: gamma(rng, mu, s, n) for k, (mu, s, _) in UNIT.items()}
    if scale:
        U[scale[0]] = U[scale[0]] * scale[1]
    return U


def rows_for(D, U, key, arm):
    pth = key.split("_")[0]
    rows = []
    for i, e in enumerate(D):
        p, r = e["p"], e["r"][key]
        diag = U["ultra"][i] + U["clin"][i] + (U["cxr"][i] if pth == "alg" else 0.0)
        scr_h, t_h = r["1"]["screened"], r["1"]["tested"]
        tpt_n = scr_h * (1 - p["prev_contacts"]) * p["spec_sym_hh"] * p["p_tpt"]
        c_h_scr, c_h_dx, c_h_tpt = scr_h * U["hh"][i], t_h * diag, tpt_n * U["tpt"][i]
        scr_s, t_s, pv = r["2"]["screened"], r["2"]["tested"], p["prev_adm_out"]
        presump = pv * p["p_presump_tb"] + (1 - pv) * p["p_presump_non"]
        c_s_scr = scr_s * U["sent"][i]
        c_s_dx = t_s * (U["ultra"][i] + presump * (U["clin"][i] + (U["cxr"][i] if pth == "alg" else 0.0)))
        scr_c, t_c = r["3"]["screened"], r["3"]["tested"]
        c_c_scr, c_c_dx = scr_c * U["round"][i], t_c * diag
        a = r[arm]
        if arm == "1":
            scr_cost, dx_cost, tpt_cost = c_h_scr, c_h_dx, c_h_tpt
        elif arm == "2":
            scr_cost, dx_cost, tpt_cost = c_s_scr, c_s_dx, 0.0
        elif arm == "3":
            scr_cost, dx_cost, tpt_cost = c_c_scr, c_c_dx, 0.0
        elif arm == "5":
            scr_cost, dx_cost, tpt_cost = c_h_scr + c_s_scr + c_c_scr, c_h_dx + c_s_dx + c_c_dx, c_h_tpt
        else:
            scr_cost, dx_cost, tpt_cost = a["screened"] * U["round"][i], a["tested"] * diag, 0.0
        tx_cost = (a["extra"] + a["fp"]) * U["tx"][i]
        tot = scr_cost + dx_cost + tx_cost + tpt_cost
        av_t = a["averted_tpt"] if arm in ("1", "5") else a["averted"]
        rows.append((tot, scr_cost, dx_cost, tx_cost, tpt_cost, a["screened"], a["extra"], a["averted"], av_t))
    return np.array(rows)


def q(x):
    x = x[np.isfinite(x)]
    return [float(np.median(x)), float(np.quantile(x, .025)), float(np.quantile(x, .975))]


def ratio(num, den):
    ok = den > 0
    return dict(median_ui=q(num[ok] / den[ok]), share_pos=float(ok.mean()),
                ratio_of_means=float(num.mean() / den.mean()) if den.mean() > 0 else float("nan"))


def cost_table(D, U):
    out = {}
    for key in KEYS:
        R, ARR = {}, {}
        for arm in ARMS:
            A = rows_for(D, U, key, arm)
            ARR[arm] = A
            tot, scr, ext, av, avt = A[:, 0], A[:, 5], A[:, 6], A[:, 7], A[:, 8]
            R[arm] = dict(
                cost_100k=q(tot),
                share=dict(screen=float(A[:, 1].sum() / tot.sum()), test=float(A[:, 2].sum() / tot.sum()),
                           treat=float(A[:, 3].sum() / tot.sum()), tpt=float(A[:, 4].sum() / tot.sum())),
                per_1000_screened=q(1000 * tot / scr),
                per_extra=ratio(tot, ext),
                per_extra_excl_tpt=ratio(tot - A[:, 4], ext) if arm in ("1", "5") else None,
                per_death=ratio(tot, av),
                per_death_tpt=ratio(tot, avt) if arm in ("1", "5") else None)
        h, se = ARR["1"], ARR["2"]
        R["paired"] = dict(p_hh_cheaper_per_extra=float((h[:, 0] / h[:, 6] < se[:, 0] / se[:, 6]).mean()),
                           p_hh_cheaper_per_death_case_finding=float((h[:, 0] / h[:, 7] < se[:, 0] / se[:, 7]).mean()),
                           p_hh_with_tpt_cheaper_per_death=float((h[:, 0] / h[:, 8] < se[:, 0] / se[:, 7]).mean()))
        out[key] = R
    return out


def write_table(res, stem):
    out = {"unit_costs": {k: {"mean": round(mu, 2), "rel_sd": s, "source": src} for k, (mu, s, src) in UNIT.items()}, "results": res}
    c.save(out, stem + ".json", indent=1)
    L = [f"{k}: ${v['mean']:.2f} (SD {int(v['rel_sd'] * 100)}%) {v['source']}" for k, v in out["unit_costs"].items()]
    f = lambda x: f"{x[0]:,.0f} ({x[1]:,.0f} to {x[2]:,.0f})"
    for key, R in res.items():
        L.append(f"\n{key}")
        L.append("  paired household vs sentinel: " + ", ".join(f"{k2} {v2:.3f}" for k2, v2 in R["paired"].items()))
        for arm, x in R.items():
            if arm == "paired":
                continue
            s = (f"  arm {arm}: cost/100k {f(x['cost_100k'])}; per 1000 screened {f(x['per_1000_screened'])}; "
                 f"per extra {f(x['per_extra']['median_ui'])} [pos {x['per_extra']['share_pos']:.2f}, RoM {x['per_extra']['ratio_of_means']:,.0f}]; "
                 f"per death {f(x['per_death']['median_ui'])} [pos {x['per_death']['share_pos']:.2f}, RoM {x['per_death']['ratio_of_means']:,.0f}]")
            if x["per_extra_excl_tpt"]:
                s += f"; per extra excluding preventive treatment {f(x['per_extra_excl_tpt']['median_ui'])} [RoM {x['per_extra_excl_tpt']['ratio_of_means']:,.0f}]"
            if x["per_death_tpt"]:
                s += f"; per death incl TPT {f(x['per_death_tpt']['median_ui'])} [pos {x['per_death_tpt']['share_pos']:.2f}, RoM {x['per_death_tpt']['ratio_of_means']:,.0f}]"
            s += "; shares " + ", ".join(f"{k2} {v2:.2f}" for k2, v2 in x["share"].items())
            L.append(s)
    c.write("\n".join(L), stem + ".txt")


def one_way(D):
    L = ["One-way unit cost analysis, clinical pathway, 1 round a year: median cost per extra child (2023 US dollars) with one unit cost at half and at 1.5 times its drawn value",
         "unit cost | household low | household high | sentinel low | sentinel high | rounds low | rounds high"]
    J = {}
    base = cost_table(D, unit_draws(len(D)))["clin_1"]
    L.append("base | " + " | ".join(f"{base[a]['per_extra']['median_ui'][0]:,.0f}" for a in ("1", "1", "2", "2", "3", "3")))
    for k in UNIT:
        lo = cost_table(D, unit_draws(len(D), (k, 0.5)))["clin_1"]
        hi = cost_table(D, unit_draws(len(D), (k, 1.5)))["clin_1"]
        J[k] = {a: [lo[a]["per_extra"]["median_ui"][0], hi[a]["per_extra"]["median_ui"][0]] for a in ("1", "2", "3")}
        L.append(f"{k} | " + " | ".join(f"{J[k][a][j]:,.0f}" for a in ("1", "2", "3") for j in (0, 1)))
    c.save(J, "costs_one_way.json", indent=1)
    c.write("\n".join(L), "costs_one_way.txt")


if __name__ == "__main__":
    runs = sys.argv[1:] or ["base", "hh_prev_1.2", "spec97", "spec54", "rural075"]
    for name in runs:
        D = c.load("draws.json") if name == "base" else c.load(f"alt_{name}.json")
        write_table(cost_table(D, unit_draws(len(D))), f"costs_{name}")
        if name == "base":
            one_way(D)
        print("costs", name, "done", flush=True)
