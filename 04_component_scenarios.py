import sys
import model as m
import common as c

SCEN = {
    "stool_only": {"wu_mode": "stool"},
    "second_only": {"wu_mode": "second"},
    "both_required": {"wu_mode": "both"},
    "hh_index_mix": {"hh_bac_share": 0.6, "prev_nonbac": 0.012},
    "hh_low_reach": {"k_u5_contacts": 0.20, "c_hci": 0.30},
    "hh_prev_1.2": {"prev_contacts": 0.012},
    "age_strata": {"age_strata": True},
}
KEEP = ("prev_contacts", "hh_share_implied", "soc_share", "rejected", "dx_target", "unique_frac_4")


def one(a):
    name, i, rep = a
    fix = dict(SCEN.get(name, {}))
    if rep:
        fix["child_rep"] = rep
    p, r = m.run_draw(i, c.NCHILD, (1, 4), fix)
    return {"p": {k: p[k] for k in KEEP}, "r": {f"{x}_{y}": r[(x, y)] for x, y in r}}


if __name__ == "__main__":
    names = sys.argv[1:] or list(SCEN) + ["stoch"]
    for name in names:
        if name == "stoch":
            jobs = [("base", i, k) for i in range(min(100, c.NDRAW)) for k in range(1, 6)]
        else:
            jobs = [(name, i, 0) for i in range(c.NDRAW)]
        c.save(c.pmap(one, jobs), f"components_{name}.json")
        print(name, "done", flush=True)
