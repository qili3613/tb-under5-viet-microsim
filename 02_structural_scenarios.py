import model as m
import common as c

SCEN = [("base", {}, False),
        ("rounds reach the same children each round (correlated rounds)", {}, True),
        ("incidence doubled, notifications fixed (notified share halves)", {"incidence_mult": 2.0}, False),
        ("stool Ultra specificity 95%", {"spec_stool": 0.95}, False),
        ("algorithm only after antibiotic failure (fewer judged presumptive, with or without TB)", {"p_presump_non": 0.08, "p_presump_tb": 0.50}, False),
        ("algorithm specificity 36.6% for every child", {"spec_tda": 0.366}, False),
        ("all active finds notified", {"p_notif_active": 1.0}, False),
        ("no severe disease (one-group model)", {"s_sev": 0.0}, False),
        ("severe share 25%", {"s_sev": 0.25}, False),
        ("standard inpatient care never diagnoses TB", {"p_soc": 0.0}, False),
        ("prevalence among under-5 contacts 1.2%", {"prev_contacts": 0.012}, False),
        ("prevalence among under-5 contacts 8.1%", {"prev_contacts": 0.081}, False),
        ("clinical evaluation specificity 97%", {"spec_clin": 0.97}, False),
        ("all draws kept, notification target not enforced", {"keep_all": True}, False),
        ("stool Ultra and second step independent (rho 0)", {"rho_dep": 0.0}, False),
        ("strong dependence between stool Ultra and second step (rho 0.8)", {"rho_dep": 0.8}, False),
        ("deaths spread evenly over the year", {"late_deaths": True}, False),
        ("all uniform inputs as beta-PERT (mode at the midpoint)", {"pert": True}, False)]


def one(a):
    i, fix, corr = a
    m.PERT = bool(fix.get("pert"))
    return m.run_draw(i, c.NCHILD, (1, 4), dict(fix), correlated=corr)


if __name__ == "__main__":
    L, J = [], {}
    for lab, fix, corr in SCEN:
        draws = c.pmap(one, [(i, fix, corr) for i in range(c.NDRAW)])
        ps = [p for p, _ in draws]
        L.append(f"=== scenario: {lab} ({c.NDRAW} draws) ===")
        L.append(f"  notified share target %: {m.q([p['cdr_target'] * 100 for p in ps])}; diagnosed share achieved %: {m.q([p['dx_achieved'] * 100 for p in ps])}; redrawn {sum(p['rejected'] for p in ps)}")
        J[lab] = {"redraws": int(sum(p["rejected"] for p in ps)), "draws_redrawn": int(sum(p["rejected"] > 0 for p in ps))}
        for pth in m.PATHS:
            for rounds in (1, 4):
                S = m.summarise(draws, pth, rounds)
                J[lab][f"{pth}_{rounds}"] = S
                ex = {a: round(S["arms"][a]["extra"]["mean"], 2) for a in ("1", "2", "3", "4")}
                av = {a: round(S["arms"][a]["averted"]["mean"], 2) for a in ("1", "2", "3", "4")}
                L.append(f"  {pth}, rounds {rounds}: mean extra {ex}; mean averted {av}")
                L.append("    " + "; ".join(f"{k} {S['ranks'][k]}" for k in ("A", "B", "C", "E", "G")))
        print(lab, "done", flush=True)
    c.write("\n".join(L), "structural_scenarios.txt")
    c.save(J, "structural_scenarios.json")
