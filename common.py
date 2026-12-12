import os
import json
from multiprocessing import Pool
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)
NDRAW = int(os.environ.get("NDRAW", "1000"))
NCHILD = int(os.environ.get("NCHILD", "20000"))
NPROC = int(os.environ.get("NPROC", str(os.cpu_count() or 1)))


def path(name):
    return os.path.join(RES, name)


def load(name):
    return json.load(open(path(name)))


def save(obj, name, indent=None):
    json.dump(obj, open(path(name), "w"), default=float, indent=indent)


def write(text, name):
    open(path(name), "w").write(text.rstrip("\n") + "\n")


def pmap(f, jobs):
    with Pool(NPROC) as pool:
        return pool.map(f, jobs, chunksize=10)


def ui(v, f="{:.3g}"):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return "NA"
    return (f + " (" + f + " to " + f + ")").format(np.median(v), np.percentile(v, 2.5), np.percentile(v, 97.5))


def ui_mean(v, f="{:.3g}"):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return "NA"
    return (f + " (" + f + " to " + f + ")").format(v.mean(), np.percentile(v, 2.5), np.percentile(v, 97.5))
