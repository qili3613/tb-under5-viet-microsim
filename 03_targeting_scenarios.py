import model as m
import common as c

SCEN = [("base (output prevalence)", {}),
        ("prevalence 2%, all admitted TB children screened", {"prev_adm": 0.02}),
        ("prevalence 5%, all admitted TB children screened", {"prev_adm": 0.05}),
        ("prevalence 5%, high-risk subgroup holds 60% of admitted TB", {"prev_adm": 0.05, "q_sub": 0.6}),
        ("prevalence 5%, high-risk subgroup holds 40% of admitted TB", {"prev_adm": 0.05, "q_sub": 0.4})]


def one(a):
    i, fix = a
    return m.run_draw(i, c.NCHILD, (1, 4), dict(fix))


if __name__ == "__main__":
    L, J = [], {}
    for lab, fix in SCEN:
        draws = c.pmap(one, [(i, fix) for i in range(c.NDRAW)])
        L.append(f"=== sentinel prevalence: {lab} ({c.NDRAW} draws) ===")
        L.append(f"  prevalence among screened %: {m.q([p['prev_adm_out'] * 100 for p, _ in draws])}")
        J[lab] = {}
        for pth in m.PATHS:
            for rounds in (1, 4):
                S = m.summarise(draws, pth, rounds)
                J[lab][f"{pth}_{rounds}"] = S
                a2 = S["arms"]["2"]
                L.append(f"  {pth}, rounds {rounds}: sentinel extra {a2['extra']['median_ui']}; screened {a2['screened']['median_ui']}; "
                         f"yield/1000 {a2['yield_per_1000']['median_ui']}; fp/extra {a2['fp_per_extra']['median_ui']}")
                L.append("    " + "; ".join(f"{k} {S['ranks'][k]}" for k in ("A", "B", "C", "E", "G")))
        print(lab, "done", flush=True)
    c.write("\n".join(L), "targeting_scenarios.txt")
    c.save(J, "targeting_scenarios.json")
