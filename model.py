import sys, os, json, math
import numpy as np

H = 365
POP04 = 6.75e6
SCALE = 10.0
U5 = 10000
SEED = 20261213

ARMS = {"0": "Passive (baseline)", "1": "Household contacts", "2": "Sentinel screening",
        "3": "Health worker rounds", "4": "Private engagement",
        "5": "Combination: contacts + sentinel + rounds",
        "3m": "Rounds at the sentinel screening volume", "3h": "Rounds at the household screening volume"}
Q_HR_COMM = 0.40
PATHS = ("clin", "alg")

SPEC = {
    "inc014": ("t", 3300, 7700, 12000),
    "share04_inc": ("u", 0.40, 0.55),
    "share04_notif": ("u", 0.22, 0.32),
    "f_unrep": ("u", 0.0, 0.5),
    "s_sev": ("u", 0.03, 0.10),
    "cfr_untx": ("b", 0.436, 0.035),
    "cfr_sev": ("u", 0.80, 1.00),
    "cfr_tx_non": ("u", 0.005, 0.03),
    "cfr_tx_sev": ("u", 0.14, 0.26),
    "care_delay_median": ("u", 7, 30),
    "p_private": ("u", 0.40, 0.60),
    "p_adm_sev": ("u", 0.60, 0.90),
    "p_adm_non": ("u", 0.10, 0.30),
    "p_soc": ("u", 0.20, 0.50),
    "adm_rate": ("u", 0.005, 0.025),
    "k_u5_contacts": ("t", 0.20, 0.27, 0.40),
    "c_hci": ("u", 0.30, 0.80),
    "prev_contacts": ("u", 0.026, 0.068),
    "sens_sym_hh": ("u", 0.64, 0.89),
    "spec_sym_hh": ("u", 0.40, 0.84),
    "p_ref_hh": ("u", 0.60, 0.90),
    "p_inf_hh": ("u", 0.244, 0.692),
    "prog2y": ("b", 0.19, 0.074),
    "tpt_eff": ("b", 0.91, 0.025),
    "p_tpt": ("u", 0.40, 0.80),
    "sens_stool": ("b", 0.314, 0.084),
    "spec_stool": ("b", 0.990, 0.0056),
    "sens_clin": ("u", 0.50, 0.80),
    "spec_clin": ("u", 0.80, 0.93),
    "sens_tda": ("b", 0.843, 0.040),
    "spec_tda": ("b", 0.500, 0.026),
    "q_hr_sent": ("u", 0.60, 0.83),
    "spec_tda_low": ("b", 0.366, 0.020),
    "f_tpt_y1": ("u", 0.50, 0.80),
    "p_presump_tb": ("u", 0.70, 0.95),
    "p_presump_non": ("u", 0.20, 0.50),
    "p_wu_sent": ("u", 0.75, 0.90),
    "sens_sym": ("u", 0.64, 0.76),
    "spec_sym": ("u", 0.37, 0.77),
    "c_chw": ("u", 0.50, 0.90),
    "p_ref": ("u", 0.40, 0.80),
    "ppm_mult": ("u", 1.3, 2.5),
    "ppm_report": ("u", 0.3, 0.7),
    "rho_priv": ("u", 0.2, 0.6),
    "p_notif_active": ("u", 0.70, 1.00),
    "rho_dep": ("u", 0.0, 0.6),
    "f_fp_priv": ("u", 0.20, 0.50),
}
NAMES = list(SPEC)
CORR = [("sens_stool", "spec_stool", -0.3), ("sens_tda", "spec_tda", -0.5),
        ("sens_sym", "spec_sym", -0.5), ("sens_sym_hh", "spec_sym_hh", -0.5),
        ("c_chw", "p_ref", 0.5)]

_BETA_Q = {}
def _beta_sorted(m, sd):
    key = (m, sd)
    if key not in _BETA_Q:
        k = m * (1 - m) / sd ** 2 - 1
        r = np.random.default_rng(1)
        _BETA_Q[key] = np.sort(r.beta(m * k, (1 - m) * k, 400000))
    return _BETA_Q[key]

PERT = False
_PERT_Q = None
def _pert_sorted():
    global _PERT_Q
    if _PERT_Q is None:
        _PERT_Q = np.sort(np.random.default_rng(2).beta(3.0, 3.0, 400000))
    return _PERT_Q

def quantile(spec, u):
    kind = spec[0]
    if kind == "u":
        if PERT:
            s = _pert_sorted()
            u = float(s[min(int(u * len(s)), len(s) - 1)])
        return spec[1] + u * (spec[2] - spec[1])
    if kind == "t":
        a, c, b = spec[1:]
        f = (c - a) / (b - a)
        return a + math.sqrt(u * (b - a) * (c - a)) if u < f else b - math.sqrt((1 - u) * (b - a) * (b - c))
    s = _beta_sorted(spec[1], spec[2])
    return float(s[min(int(u * len(s)), len(s) - 1)])

_L = None
def _chol():
    global _L
    if _L is None:
        R = np.eye(len(NAMES))
        for a, b, r in CORR:
            i, j = NAMES.index(a), NAMES.index(b)
            R[i, j] = R[j, i] = r
        _L = np.linalg.cholesky(R)
    return _L

def draw_params(rng, fix=None):
    z = _chol() @ rng.standard_normal(len(NAMES))
    u = [0.5 * (1 + math.erf(v / math.sqrt(2))) for v in z]
    p = {k: quantile(SPEC[k], ui) for k, ui in zip(NAMES, u)}
    fix = fix or {}
    for k, v in fix.items():
        if k in p:
            p[k] = v
    if "cfr_tx_sev_range" in fix:
        lo_, hi_ = fix["cfr_tx_sev_range"]
        p["cfr_tx_sev"] = lo_ + (p["cfr_tx_sev"] - 0.14) / 0.12 * (hi_ - lo_)
    p["tx_lag_max"] = float(fix.get("tx_lag_max", 0.0))
    p["cfr_slope"] = bool(fix.get("cfr_slope", False))
    p["tpt_harm"] = float(fix.get("tpt_harm", 0.0))
    p["late_deaths"] = bool(fix.get("late_deaths", False))
    p["wu_mode"] = fix.get("wu_mode", "either")
    p["age_strata"] = bool(fix.get("age_strata", False))
    p["child_rep"] = int(fix.get("child_rep", 0))
    rm = float(fix.get("rural_mult", 1.0))
    inc04 = p["inc014"] * p["share04_inc"] * fix.get("incidence_mult", 1.0) * rm
    p["inc04"] = inc04
    p["incidence"] = inc04 / POP04 * 1e5
    p["cdr_raw"] = 1168 * rm * p["share04_notif"] / inc04
    p["cdr_target"] = min(0.6, p["cdr_raw"])
    p["dx_target"] = min(0.85, p["cdr_target"] + p["f_unrep"] * (1 - p["cdr_target"]))
    p["cfr_non"] = max(0.02, (p["cfr_untx"] - p["s_sev"] * p["cfr_sev"]) / (1 - p["s_sev"]))
    p["notif_all"] = 104412 / 101.3e6 * rm
    p["share_u5_pop"] = 6.75e6 / 102.2e6
    return p

def gen_children(rng, p, n):
    c = {}
    if p.get("age_strata"):
        u2 = rng.random(n) < Q_HR_COMM
        m_sev = np.where(u2, 1.75, (1 - Q_HR_COMM * 1.75) / (1 - Q_HR_COMM))
        m_cfr = np.where(u2, 1.25, (1 - Q_HR_COMM * 1.25) / (1 - Q_HR_COMM))
    else:
        u2 = np.zeros(n, bool); m_sev = 1.0; m_cfr = 1.0
    c["u2"] = u2
    sev = rng.random(n) < p["s_sev"] * m_sev
    c["sev"] = sev
    c["seek"] = rng.lognormal(np.log(p["care_delay_median"]), 0.6, n) * np.where(sev, 0.5, 1.0)
    c["private"] = rng.random(n) < p["p_private"]
    c["e_passive"] = rng.exponential(1.0, n)
    c["u_report"] = rng.random(n)
    c["u_active"] = rng.random(n)
    dies = rng.random(n) < np.where(sev, p["cfr_sev"], np.minimum(1.0, p["cfr_non"] * m_cfr))
    if p.get("late_deaths"):
        t_non = rng.uniform(30, 365, n)
    else:
        t_non = np.interp(rng.random(n), [0, 0.45, 0.70, 1.0], [30, 90, 180, 365])
    c["death_day"] = np.where(dies, np.where(sev, rng.uniform(14, 120, n), t_non), np.inf)
    c["tx_death"] = rng.random(n) < np.where(sev, p["cfr_tx_sev"], p["cfr_tx_non"])
    adm = rng.random(n) < np.where(sev, p["p_adm_sev"], p["p_adm_non"])
    c["adm"] = adm
    c["adm_day"] = np.where(adm, c["seek"] + np.where(sev, rng.uniform(0, 14, n), rng.uniform(7, 60, n)), np.inf)
    soc = adm & (rng.random(n) < p["p_soc"])
    c["d_soc"] = np.where(soc, c["adm_day"] + rng.uniform(3, 21, n), np.inf)
    z = rng.standard_normal(n)
    c["z_load"] = z
    c["stool_pos"] = _phi(z) < p["sens_stool"]
    c["u_clin"] = _dep_u(rng, z, p["rho_dep"])
    c["u_tda"] = _dep_u(rng, z, p["rho_dep"])
    c["presump"] = rng.random(n) < p["p_presump_tb"]
    c["u_wu_sent"] = rng.random(n)
    c["u_hh"] = rng.random(n)
    c["visit_day"] = rng.uniform(0, 90, n) + rng.uniform(7, 30, n)
    c["hh_sym"] = rng.random(n) < p["sens_sym_hh"]
    c["hh_ref"] = rng.random(n) < p["p_ref_hh"]
    k = 1.5
    c["cov_i"] = rng.beta(p["c_chw"] * k, (1 - p["c_chw"]) * k, n)
    c["ref_i"] = rng.beta(p["p_ref"] * k, (1 - p["p_ref"]) * k, n)
    return c

def add_v7(c, p, seed, i, rej):
    r7 = np.random.default_rng([seed, i, 70, rej])
    n = len(c["seek"])
    c["lag"] = r7.uniform(0, p["tx_lag_max"], n) if p["tx_lag_max"] > 0 else np.zeros(n)
    c["u_txd"] = r7.random(n)
    c["u_tpt"] = r7.random(n)

def tx_death_v7(c, p, d):
    if not p["cfr_slope"]:
        return c["tx_death"]
    mult = 0.5 + 1.5 * np.clip(np.nan_to_num(d, nan=H, posinf=H), 0, H) / H
    base = np.where(c["sev"], p["cfr_tx_sev"], p["cfr_tx_non"])
    return c["u_txd"] < np.minimum(1.0, base * mult)

def _phi(x):
    return 0.5 * (1 + _erf(x / np.sqrt(2)))

def _erf(x):
    sgn = np.sign(x); x = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * x)
    y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * np.exp(-x * x)
    return sgn * y

def _dep_u(rng, z, rho):
    return _phi(rho * z + np.sqrt(1 - rho ** 2) * rng.standard_normal(len(z)))

def workup_pos(c, p, path, extra_u=None, sentinel=False):
    if path == "clin":
        second = (extra_u if extra_u is not None else c["u_clin"]) < p["sens_clin"]
    else:
        second = (extra_u if extra_u is not None else c["u_tda"]) < p["sens_tda"]
    if sentinel:
        second = second & c["presump"]
    mode = p.get("wu_mode", "either")
    if mode == "stool":
        return c["stool_pos"].copy()
    if mode == "second":
        return second
    if mode == "both":
        return c["stool_pos"] & second
    return c["stool_pos"] | second

def spec_workup(p, path, sentinel=False):
    q = p["q_hr_sent"] if sentinel else Q_HR_COMM
    s2 = p["spec_clin"] if path == "clin" else (q * p["spec_tda"] + (1 - q) * p["spec_tda_low"])
    mode = p.get("wu_mode", "either")
    fp2 = (p["p_presump_non"] if sentinel else 1.0) * (1 - s2)
    if mode == "stool":
        return p["spec_stool"]
    if mode == "second":
        return 1 - fp2
    if mode == "both":
        return 1 - (1 - p["spec_stool"]) * fp2
    return p["spec_stool"] * (1 - fp2)

def passive_day(c, lam, mult_private=1.0):
    rate = np.where(c["private"], lam * mult_private, lam)
    return np.minimum(c["seek"] + c["e_passive"] / rate, c["d_soc"])

def found(c, d):
    return (d <= H) & (d < c["death_day"])

def calibrate(c, target):
    lo, hi = 1e-7, 2.0
    if found(c, passive_day(c, lo)).mean() >= target:
        return lo
    for _ in range(60):
        mid = math.sqrt(lo * hi)
        if found(c, passive_day(c, mid)).mean() < target:
            lo = mid
        else:
            hi = mid
    return mid

def chw_days(rng, c, p, path, rounds, coverage, correlated=False, n=None):
    n = len(c["seek"])
    gap = H / rounds
    phase = rng.uniform(0, gap, n)
    d = np.full(n, np.inf)
    for k in range(rounds):
        t = phase + gap * k
        if correlated:
            cov = rng.random(n) < c["cov_i"] * (coverage / p["c_chw"])
            ref = rng.random(n) < c["ref_i"]
        else:
            cov = rng.random(n) < coverage
            ref = rng.random(n) < p["p_ref"]
        sym = rng.random(n) < p["sens_sym"]
        wu = workup_pos(c, p, path, extra_u=_dep_u(rng, c["z_load"], p["rho_dep"]))
        hit = cov & sym & ref & wu & (t < c["death_day"])
        d = np.where(hit & np.isinf(d), t + rng.uniform(7, 30, n), d)
    return d

def outcome(c, p, d, d_pass, r_priv, r_pub):
    det = found(c, d)
    passive = det & (d == d_pass)
    r = np.where(c["private"], r_priv, r_pub)
    r = np.where(d_pass == c["d_soc"], r_pub, r)
    notif = np.where(passive, c["u_report"] < r, det & (c["u_active"] < p["p_notif_active"]))
    treated = det & (d + c["lag"] < c["death_day"])
    died = np.where(treated, tx_death_v7(c, p, d), c["death_day"] <= H)
    days = np.where(det, d, np.nan)
    return det, notif, died, days

def run_draw(i, n=20000, rounds_list=(1, 2, 4), fix=None, seed=SEED, correlated=False):
    fix = fix or {}
    rng_p = np.random.default_rng([seed, i, 0])
    rejected = 0
    while True:
        p = draw_params(rng_p, fix)
        c = gen_children(np.random.default_rng([seed, i, 1, rejected] + ([p["child_rep"]] if p["child_rep"] else [])), p, n)
        lam = calibrate(c, p["dx_target"])
        d0 = passive_day(c, lam)
        det0 = found(c, d0)
        soc0 = det0 & (d0 == c["d_soc"])
        pub = (det0 & (~c["private"] | soc0)).mean()
        priv = (det0 & c["private"] & ~soc0).mean()
        r_pub = p["cdr_target"] / (pub + p["rho_priv"] * priv)
        if r_pub <= 1.0 or fix.get("keep_all"):
            break
        rejected += 1
    r_pub = min(r_pub, 1.0)
    r_priv = r_pub * p["rho_priv"]
    add_v7(c, p, seed, i, rejected)
    p.update(r_pub=r_pub, r_priv=r_priv, rejected=rejected, lam=lam,
             dx_achieved=float(det0.mean()), soc_share=float(soc0.mean() / max(det0.mean(), 1e-9)))
    cases = p["incidence"] / 1e5 * U5
    p["cases100k"] = cases * SCALE
    dd = c["death_day"][np.isfinite(c["death_day"])]
    p["death90"] = float((dd <= 90).mean()) if len(dd) else float("nan")
    p["death180"] = float((dd <= 180).mean()) if len(dd) else float("nan")

    index_cases = p["notif_all"] * U5 / p["share_u5_pop"]
    scr_hci = index_cases * p["k_u5_contacts"] * p["c_hci"]
    if "hh_bac_share" in fix:
        p["prev_contacts"] = fix["hh_bac_share"] * p["prev_contacts"] + (1 - fix["hh_bac_share"]) * fix["prev_nonbac"]
    tb_hci = scr_hci * p["prev_contacts"]
    undx = ((d0 > c["visit_day"]) & (c["death_day"] > c["visit_day"])).mean()
    q_hh = min(1.0, tb_hci / (cases * max(undx, 1e-9)))
    p["hh_share_implied"] = tb_hci / cases
    p["hh_capped"] = tb_hci / (cases * max(undx, 1e-9)) > 1
    hh_flag = c["u_hh"] < q_hh
    non_hci = scr_hci - tb_hci
    tpt_prevented = non_hci * (p["spec_sym_hh"]) * p["p_tpt"] * p["p_inf_hh"] * p["prog2y"] * p["tpt_eff"]
    cfr_avg = (1 - det0.mean()) * p["cfr_untx"] + det0.mean() * (p["s_sev"] * p["cfr_tx_sev"] + (1 - p["s_sev"]) * p["cfr_tx_non"])
    p["tpt_prevented100k"] = tpt_prevented * SCALE
    p["tpt_deaths_averted100k"] = tpt_prevented * cfr_avg * SCALE
    p["tpt_deaths_y1_100k"] = tpt_prevented * p["f_tpt_y1"] * cfr_avg * SCALE

    scr_s = U5 * p["adm_rate"]
    adm_tb = cases * c["adm"].mean()
    q_sub = fix.get("q_sub", 1.0)
    sent_mask = c["adm"] & (rng_p.random(n) < q_sub) if q_sub < 1 else c["adm"]
    if fix.get("prev_adm"):
        adm_tb_s = cases * sent_mask.mean()
        scr_s = adm_tb_s / fix["prev_adm"]
    else:
        adm_tb_s = cases * sent_mask.mean()
    non_s = max(scr_s - adm_tb_s, 0.0)
    p["prev_adm_out"] = adm_tb_s / scr_s
    scr_c = {r: U5 * p["c_chw"] * r for r in rounds_list}
    d4 = passive_day(c, lam, p["ppm_mult"])
    r_ppm = r_priv + (1 - r_priv) * p["ppm_report"]

    res = {}
    for path in PATHS:
        sw_s = spec_workup(p, path, sentinel=True)
        sw = spec_workup(p, path)
        wu_s = workup_pos(c, p, path, sentinel=True) & (c["u_wu_sent"] < p["p_wu_sent"])
        d_sent = np.where(sent_mask & wu_s & (c["adm_day"] < c["death_day"]), c["adm_day"] + 1, np.inf)
        wu_h = workup_pos(c, p, path)
        alive_undx = (c["death_day"] > c["visit_day"])
        d_hci = np.where(hh_flag & alive_undx & c["hh_sym"] & c["hh_ref"] & wu_h, c["visit_day"] + 7, np.inf)
        if p["tpt_harm"] > 0:
            harm = hh_flag & alive_undx & ~c["hh_sym"] & (c["u_tpt"] < p["p_tpt"]) & (d0 > c["visit_day"])
            d0h = np.where(harm & (d0 < c["visit_day"] + p["tpt_harm"]), c["visit_day"] + p["tpt_harm"], d0)
            p["tpt_harm_share"] = float(harm.mean())
        else:
            d0h = d0
        fp_hci = non_hci * (1 - p["spec_sym_hh"]) * p["p_ref_hh"] * (1 - sw)
        fp_s = non_s * p["p_wu_sent"] * (1 - sw_s)
        fp_scr_c = (1 - p["spec_sym"]) * p["p_ref"] * (1 - sw)
        prev_g = cases / U5
        t_hci = scr_hci * p["p_ref_hh"] * (p["prev_contacts"] * p["sens_sym_hh"] + (1 - p["prev_contacts"]) * (1 - p["spec_sym_hh"]))
        t_s = scr_s * p["p_wu_sent"]
        t_c1 = p["p_ref"] * (prev_g * p["sens_sym"] + (1 - prev_g) * (1 - p["spec_sym"]))
        cov_m, cov_h = min(1.0, scr_s / U5), min(1.0, scr_hci / U5)
        rng_m = np.random.default_rng([seed, i, 7, 0 if path == "clin" else 1] + ([p["child_rep"]] if p["child_rep"] else []))
        d_m = chw_days(rng_m, c, p, path, 1, cov_m, correlated)
        d_h = chw_days(rng_m, c, p, path, 1, cov_h, correlated)
        for rounds in rounds_list:
            rng_c = np.random.default_rng([seed, i, 3, rounds, 0 if path == "clin" else 1] + ([p["child_rep"]] if p["child_rep"] else []))
            d_c = chw_days(rng_c, c, p, path, rounds, p["c_chw"], correlated)
            arms = {"0": (d0, d0, r_priv, 0.0, 0.0),
                    "1": (np.minimum(d0h, d_hci), d0h, r_priv, scr_hci, fp_hci),
                    "2": (np.minimum(d0, d_sent), d0, r_priv, scr_s, fp_s),
                    "3": (np.minimum(d0, d_c), d0, r_priv, scr_c[rounds], scr_c[rounds] * fp_scr_c),
                    "4": (d4, d4, r_ppm, np.nan, np.nan),
                    "5": (np.minimum.reduce([d0h, d_hci, d_sent, d_c]), d0h, r_priv,
                          scr_hci + scr_s + scr_c[rounds], fp_hci + fp_s + scr_c[rounds] * fp_scr_c),
                    "3m": (np.minimum(d0, d_m), d0, r_priv, scr_s, scr_s * fp_scr_c),
                    "3h": (np.minimum(d0, d_h), d0, r_priv, scr_hci, scr_hci * fp_scr_c)}
            tested = {"0": 0.0, "1": t_hci, "2": t_s, "3": scr_c[rounds] * t_c1, "4": np.nan,
                      "5": t_hci + t_s + scr_c[rounds] * t_c1, "3m": scr_s * t_c1, "3h": scr_hci * t_c1}
            b_det, b_not, b_died, _ = outcome(c, p, d0, d0, r_priv, r_pub)
            out = {}
            for a, (d, dp, rp, scr, fp) in arms.items():
                det, notif, died, days = outcome(c, p, d, dp, rp, r_pub)
                extra = (det.mean() - b_det.mean()) * cases * SCALE
                scr100, fp100 = scr * SCALE, fp * SCALE
                if a == "4":
                    xn = (notif.mean() - b_not.mean()) * cases * SCALE
                    fp100 = max(xn, 0.0) * p["f_fp_priv"] / (1 - p["f_fp_priv"])
                tpt_y1 = p["tpt_deaths_y1_100k"] if a in ("1", "5") else 0.0
                av = float((b_died.mean() - died.mean()) * cases * SCALE)
                av_sev = float(((b_died & c["sev"]).mean() - (died & c["sev"]).mean()) * cases * SCALE)
                t100 = tested[a] * SCALE
                out[a] = dict(
                    averted_tpt=av + tpt_y1, averted_non=av - av_sev,
                    found_first=float((det & (d < dp)).mean() * cases * SCALE) if a not in ("0", "4") else 0.0,
                    found_first_alive_late=float((det & (d < dp) & found(c, dp)).mean() * cases * SCALE) if a not in ("0", "4") else 0.0,
                    notif_by_design=float((notif & (d < dp)).mean() * cases * SCALE) if a not in ("0", "4") else 0.0,
                    tested=float(t100), tested_per_extra=float(t100 / extra) if (extra > 0 and np.isfinite(t100)) else float("nan"),
                    det=float(det.mean()), notif=float(notif.mean()),
                    med_days=float(np.nanmedian(days)) if det.any() else float("nan"),
                    deaths=float(died.mean()), extra=float(extra),
                    extra_notif=float((notif.mean() - b_not.mean()) * cases * SCALE),
                    averted=float((b_died.mean() - died.mean()) * cases * SCALE),
                    averted_sev=float(((b_died & c["sev"]).mean() - (died & c["sev"]).mean()) * cases * SCALE),
                    screened=float(scr100), fp=float(fp100),
                    fp_per_extra=float(fp100 / extra) if extra > 0 else float("nan"),
                    nns=float(scr100 / extra) if extra > 0 else float("nan"),
                    yield_per_1000=float(1000 * extra / scr100) if (np.isfinite(scr100) and scr100 > 0) else float("nan"),
                    tx_per_100_screened=float(100 * (extra + fp100) / scr100) if (np.isfinite(scr100) and scr100 > 0) else float("nan"))
            res[(path, rounds)] = out
    p["unique_frac_4"] = 1 - (1 - p["c_chw"]) ** 4
    p["ultra_pos_pct"] = 100 * (p["prev_adm_out"] * p["sens_stool"] + (1 - p["prev_adm_out"]) * (1 - p["spec_stool"]))
    p["ratio_prev_sent_vs_general"] = p["prev_adm_out"] / (cases / U5)
    return p, res

def q(vals, fmt="{:.3g}"):
    v = np.array(vals, float); v = v[np.isfinite(v)]
    if not len(v):
        return "na"
    return f"{fmt.format(np.median(v))} ({fmt.format(np.percentile(v, 2.5))} to {fmt.format(np.percentile(v, 97.5))})"

def mean(vals):
    v = np.array(vals, float); v = v[np.isfinite(v)]
    return float(v.mean()) if len(v) else float("nan")

RANKS = [("A", "most extra children diagnosed", ["1", "2", "3", "4"], "extra", True),
         ("B", "extra diagnosed per 1,000 screened", ["1", "2", "3"], "yield_per_1000", True),
         ("C", "sentinel vs rounds at the same volume", ["2", "3m"], "extra", True),
         ("D", "household vs rounds at the same volume", ["1", "3h"], "extra", True),
         ("E", "fewest false positives per extra diagnosed", ["1", "2", "3"], "fp_per_extra", False),
         ("F", "most extra children notified", ["1", "2", "3", "4"], "extra_notif", True),
         ("G", "most deaths averted", ["1", "2", "3", "4"], "averted", True),
         ("H", "most deaths averted, household including preventive treatment in year 1", ["1", "2", "3", "4"], "averted_tpt", True),
         ("I", "most deaths averted among non-severe cases", ["1", "2", "3", "4"], "averted_non", True)]

def rank_probs(rs, arms, key, higher=True):
    best = []
    for r in rs:
        vals = {a: r[a][key] for a in arms}
        vals = {a: (v if np.isfinite(v) else (-np.inf if higher else np.inf)) for a, v in vals.items()}
        best.append(max(vals, key=vals.get) if higher else min(vals, key=vals.get))
    best = np.array(best)
    return {a: round(float(np.mean(best == a)), 3) for a in arms}

def prcc(X, y):
    def rank(a):
        return np.argsort(np.argsort(a, axis=0), axis=0).astype(float)
    ok = np.isfinite(y)
    X, y = X[ok], y[ok]
    R = np.column_stack([rank(X), rank(y)])
    C = np.linalg.pinv(np.cov(R, rowvar=False))
    k = R.shape[1] - 1
    out = []
    for j in range(k):
        den = np.sqrt(C[j, j] * C[k, k])
        out.append(float(-C[j, k] / den) if den > 0 else 0.0)
    return out

ROWS = [("det", "diagnosed by 12 months %", 100), ("notif", "notified by 12 months %", 100),
        ("med_days", "median days to diagnosis", 1), ("deaths", "deaths per 100 cases", 100),
        ("extra", "extra diagnosed per 100,000 per year", 1),
        ("extra_notif", "extra notified per 100,000 per year", 1),
        ("averted", "deaths averted per 100,000 per year", 1),
        ("averted_sev", "deaths averted among severe cases per 100,000", 1),
        ("averted_non", "deaths averted among non-severe cases per 100,000", 1),
        ("averted_tpt", "deaths averted including preventive treatment in year 1 per 100,000", 1),
        ("tested", "children given the diagnostic step per 100,000 per year", 1),
        ("tested_per_extra", "children given the diagnostic step per extra diagnosed", 1),
        ("screened", "screened per 100,000 per year", 1), ("fp", "false positives per 100,000 per year", 1),
        ("fp_per_extra", "false positives per extra diagnosed", 1), ("nns", "screened per extra diagnosed", 1),
        ("yield_per_1000", "extra diagnosed per 1,000 screened", 1),
        ("tx_per_100_screened", "treatment starts per 100 screened", 1)]

def summarise(draws, path, rounds):
    rs = [r[(path, rounds)] for _, r in draws]
    S = {"arms": {}, "ranks": {}, "mcse_max": 0.0}
    for a in ARMS:
        S["arms"][a] = {k: {"median_ui": q([r[a][k] * s for r in rs]), "mean": mean([r[a][k] * s for r in rs])}
                        for k, _, s in ROWS}
    nd = len(rs)
    for code, lab, arms, key, hi in RANKS:
        pr = rank_probs(rs, arms, key, hi)
        S["ranks"][code] = pr
        S["mcse_max"] = max(S["mcse_max"], max(math.sqrt(v * (1 - v) / nd) for v in pr.values()))
    pts = {a: (S["arms"][a]["screened"]["mean"], S["arms"][a]["averted"]["mean"]) for a in ["1", "2", "3", "3m", "3h"]}
    dom = {}
    for a, (s, d) in pts.items():
        dom[a] = [b for b, (s2, d2) in pts.items() if b != a and s2 <= s and d2 >= d and (s2 < s or d2 > d)]
    S["dominated_by"] = dom
    return S

def write_report(draws, fname, label, rounds_list=(1, 2, 4)):
    ps = [p for p, _ in draws]
    L = [f"=== {label} ==="]
    L.append("Calibration and checks (median and 95% interval across draws)")
    for k, lab, s in [("incidence", "under-5 incidence per 100,000", 1), ("cdr_target", "notified share target %", 100),
                      ("dx_target", "diagnosed share target %", 100), ("dx_achieved", "diagnosed share achieved %", 100),
                      ("soc_share", "share of passive diagnoses made under standard inpatient care %", 100),
                      ("r_pub", "public diagnoses notified %", 100), ("r_priv", "private diagnoses notified %", 100),
                      ("prev_adm_out", "TB prevalence among screened admissions %", 100),
                      ("ultra_pos_pct", "stool Ultra positive among screened admissions %", 1),
                      ("ratio_prev_sent_vs_general", "TB prevalence ratio, admissions vs all under-5s", 1),
                      ("hh_share_implied", "implied share of under-5 cases found among screened contacts %", 100),
                      ("tpt_prevented100k", "cases prevented by preventive treatment per 100,000", 1),
                      ("tpt_deaths_averted100k", "deaths averted by preventive treatment per 100,000 (2 years)", 1),
                      ("tpt_deaths_y1_100k", "deaths averted by preventive treatment per 100,000 (year 1)", 1),
                      ("death90", "untreated deaths within 90 days of onset %", 100),
                      ("death180", "untreated deaths within 180 days of onset %", 100)]:
        L.append(f"  {lab}: {q([p[k] * s for p in ps])}")
    L.append(f"  draws redrawn because the notification target could not be met: {sum(p['rejected'] for p in ps)} (over {len(ps)} kept)")
    L.append(f"  draws where the cdr cap of 0.6 bound: {sum(p['cdr_raw'] > 0.6 for p in ps)}; dx cap of 0.85 bound: {sum(p['cdr_target'] + p['f_unrep'] * (1 - p['cdr_target']) > 0.85 for p in ps)}")
    L.append(f"  draws where household prevalence exceeded the undiagnosed cases (capped): {sum(bool(p['hh_capped']) for p in ps)}")
    L.append(f"  draws with every passive diagnosis inpatient (standard care share above 99%): {sum(p['soc_share'] > 0.99 for p in ps)}")
    for lo_, hi_ in [(0, 1/6), (1/6, 1/3), (1/3, 0.51)]:
        sel = [r[("clin", 1)] for p, r in draws if lo_ <= p["f_unrep"] < hi_]
        L.append(f"  f_unrep {lo_:.2f} to {min(hi_, 0.5):.2f} ({len(sel)} draws), clin rounds 1, mean extra diagnosed: " +
                 ", ".join(f"{a} {mean([x[a]['extra'] for x in sel]):.2f}" for a in ("1", "2", "3", "4")) +
                 "; mean deaths averted: " + ", ".join(f"{a} {mean([x[a]['averted'] for x in sel]):.2f}" for a in ("1", "2", "3", "4")))
    summ = {}
    for path in PATHS:
        for rounds in rounds_list:
            S = summarise(draws, path, rounds)
            summ[f"{path}_{rounds}"] = S
            L.append(f"--- post-screen pathway {path}, health worker rounds {rounds} a year ---")
            for a in ARMS:
                L.append(ARMS[a])
                for k, lab, _ in ROWS:
                    L.append(f"   {lab}: {S['arms'][a][k]['median_ui']}  [mean {S['arms'][a][k]['mean']:.3g}]")
            L.append("Probability each design ranks first")
            for code, lab, arms, key, hi in RANKS:
                L.append(f"  {code}. {lab}: {S['ranks'][code]}")
            L.append(f"  largest Monte Carlo standard error of a probability: {S['mcse_max']:.3f}")
            L.append(f"  dominated on mean screens vs mean deaths averted: {S['dominated_by']}")
    open(fname, "w").write("\n".join(L) + "\n")
    return summ

PRCC_INPUTS = ["inc014", "share04_inc", "share04_notif", "f_unrep", "s_sev", "cfr_untx", "cfr_sev",
               "care_delay_median", "p_private", "p_adm_sev", "p_adm_non", "p_soc", "adm_rate",
               "k_u5_contacts", "c_hci", "prev_contacts", "sens_sym_hh", "spec_sym_hh", "p_ref_hh",
               "sens_stool", "spec_stool", "sens_clin", "spec_clin", "sens_tda", "spec_tda", "spec_tda_low",
               "p_presump_tb", "p_presump_non", "p_wu_sent", "sens_sym", "spec_sym", "c_chw", "p_ref",
               "ppm_mult", "ppm_report", "rho_priv", "p_notif_active", "rho_dep", "f_fp_priv"]

def write_prcc(draws, fname, rounds_list=(1, 2, 4)):
    X = np.array([[p[k] for k in PRCC_INPUTS] for p, _ in draws])
    L, J = [], {}
    for path in PATHS:
        for rounds in rounds_list:
            rs = [r[(path, rounds)] for _, r in draws]
            outs = {"extra_1": [r["1"]["extra"] for r in rs], "extra_2": [r["2"]["extra"] for r in rs],
                    "extra_3": [r["3"]["extra"] for r in rs], "extra_4": [r["4"]["extra"] for r in rs],
                    "yield_1": [r["1"]["yield_per_1000"] for r in rs], "yield_2": [r["2"]["yield_per_1000"] for r in rs],
                    "yield_3": [r["3"]["yield_per_1000"] for r in rs],
                    "diff_extra_3_minus_2": [r["3"]["extra"] - r["2"]["extra"] for r in rs],
                    "diff_extra_3_minus_4": [r["3"]["extra"] - r["4"]["extra"] for r in rs],
                    "diff_yield_2_minus_1": [r["2"]["yield_per_1000"] - r["1"]["yield_per_1000"] for r in rs],
                    "diff_fpx_2_minus_1": [r["2"]["fp_per_extra"] - r["1"]["fp_per_extra"] for r in rs]}
            L.append(f"--- PRCC, pathway {path}, rounds {rounds} ---")
            for name, y in outs.items():
                pc = prcc(X, np.array(y, float))
                top = sorted(zip(PRCC_INPUTS, pc), key=lambda t: -abs(t[1]))[:6]
                J[f"{path}_{rounds}_{name}"] = dict(zip(PRCC_INPUTS, pc))
                L.append(f"  {name}: " + "; ".join(f"{k} {v:+.2f}" for k, v in top))
    open(fname, "w").write("\n".join(L) + "\n")
    return J

def compact(draws, rounds_list):
    return [{"p": {k: (float(v) if isinstance(v, (int, float, np.floating, bool, np.bool_)) else v) for k, v in p.items()},
             "r": {f"{pa}_{ro}": r[(pa, ro)] for pa in PATHS for ro in rounds_list}} for p, r in draws]
