import numpy as np
import common as c


def mi(a):
    a = np.array(a, float)
    a = a[np.isfinite(a)]
    return f"{np.median(a):.3g} ({np.percentile(a, 2.5):.2g} to {np.percentile(a, 97.5):.2g})"


def med(a):
    a = np.array(a, float)
    return np.median(a[np.isfinite(a)])


if __name__ == "__main__":
    d = c.load("draws.json")
    out = []
    P = [x["p"] for x in d]
    for pk in ["clin_1", "clin_4", "alg_1"]:
        R = [x["r"][pk] for x in d]
        out.append("== " + pk)
        for a in ["1", "2", "3", "5"]:
            tpt = [p["tpt_deaths_y1_100k"] if a in "15" else 0 for p in P]
            out.append(f" {a}: screened {med([r[a]['screened'] for r in R]):.4g}; given dx step {med([r[a]['tested'] for r in R]):.4g}; "
                       f"children with TB found first by design {mi([r[a]['found_first'] for r in R])}; of whom passive would also find within 12 mo {mi([r[a]['found_first_alive_late'] for r in R])}; "
                       f"extra diagnosed {mi([r[a]['extra'] for r in R])}; false positives {mi([r[a]['fp'] for r in R])}; treatment starts {mi([r[a]['found_first'] + r[a]['fp'] for r in R])}; "
                       f"extra notified {mi([r[a]['extra_notif'] for r in R])}; deaths averted case finding {mi([r[a]['averted'] for r in R])}; TPT y1 {mi(tpt)}; total {mi([r[a]['averted_tpt'] for r in R])}")
    out.append("TPT cases prevented per 100k (2y): " + mi([p["tpt_prevented100k"] for p in P]))
    out.append("TPT deaths y1 per 100k: " + mi([p["tpt_deaths_y1_100k"] for p in P]))
    c.write("\n".join(out), "flow.txt")
    print("flow done")
