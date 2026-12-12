import model as m
import common as c


def one(i):
    return m.run_draw(i, c.NCHILD)


if __name__ == "__main__":
    draws = c.pmap(one, range(c.NDRAW))
    summ = m.write_report(draws, c.path("main.txt"), f"{c.NDRAW} draws x {c.NCHILD} children")
    pc = m.write_prcc(draws, c.path("prcc.txt"))
    c.save({"summary": summ, "prcc": pc}, "summary.json")
    c.save(m.compact(draws, (1, 2, 4)), "draws.json")
    print("main done", len(draws))
