import sys
import numpy as np
import model as m
import common as c

SCEN = {
    "base": {},
    "hh_prev_1.2": {"prev_contacts": 0.012},
    "hh_index_mix": {"hh_bac_share": 0.6, "prev_nonbac": 0.012},
    "spec97": {"spec_clin": 0.97},
    "spec54": {"spec_clin": 0.54},
    "funrep0": {"f_unrep": 0.0},
    "funrep25": {"f_unrep": 0.25},
    "funrep50": {"f_unrep": 0.5},
    "keep_all": {"keep_all": True},
    "lag14": {"tx_lag_max": 28.0},
    "cfr_slope": {"cfr_slope": True},
    "sev_cfr_hi": {"cfr_tx_sev_range": (0.15, 0.31)},
    "tpt_harm": {"tpt_harm": 90.0},
    "rural075": {"rural_mult": 0.75},
}
NUM = (int, float, np.floating, np.integer, bool, np.bool_)


def one(a):
    name, i = a
    p, r = m.run_draw(i, c.NCHILD, (1, 2, 4), dict(SCEN[name]))
    keep = {k: float(v) for k, v in p.items() if isinstance(v, NUM)}
    return {"p": keep, "r": {f"{x}_{y}": r[(x, y)] for x, y in r}}


if __name__ == "__main__":
    for name in sys.argv[1:] or list(SCEN):
        c.save(c.pmap(one, [(name, i) for i in range(c.NDRAW)]), f"alt_{name}.json")
        print(name, "done", flush=True)
