import re, ast, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "figures")
os.makedirs(OUT, exist_ok=True)
SIM = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 9,
                     "axes.titlesize": 10, "axes.labelsize": 9,
                     "xtick.labelsize": 8, "ytick.labelsize": 9, "legend.fontsize": 8})
DPI = 300
plt.rcParams["pdf.fonttype"] = 42
COL = {"1": "#E69F00", "2": "#0072B2", "2b": "#0072B2", "3": "#009E73", "4": "#CC79A7"}
NAME = {"1": "Household contacts", "2a": "Sentinel: stool Ultra",
        "2b": "Sentinel: stool Ultra + algorithm", "3": "Health worker rounds",
        "4": "Private engagement"}

def save(fig, stem):
    png = os.path.join(OUT, stem + "_preview.png")
    fig.savefig(png, dpi=DPI, facecolor="white")
    fig.savefig(os.path.join(OUT, stem + ".pdf"), facecolor="white")
    plt.close(fig)
    im = Image.open(png).convert("RGB")
    im.save(os.path.join(OUT, stem + ".tif"), compression="tiff_lzw", dpi=(DPI, DPI))
    print(stem, im.size)

def box(ax, x, y, w, h, text, fc="#FFFFFF", ec="#333333", bold=False, fs=8.5, tc="black"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012",
                                fc=fc, ec=ec, lw=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", color=tc)

def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", lw=0.9, color="#333333", shrinkA=0, shrinkB=0))

fig = plt.figure(figsize=(7.5, 6.0))
ax = fig.add_axes([0.005, 0.005, 0.99, 0.99]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
box(ax, 0.30, 0.905, 0.40, 0.085, "Child under 5 develops TB (day 0)\nfollowed for 365 days", fc="#EEEEEE", bold=True)
cols = [
    ("Passive\n(baseline)", "Taken for care\nafter a delay\n(halved if severe)\n\nFirst care public\nor private\n\nStandard inpatient\ncare, then a daily\nchance of diagnosis", "#EEEEEE", "black"),
    ("Household\ncontacts", "Under-5 contacts of\nnotified index cases\n(0.20 to 0.40 per case)\n\nHome visited, child\nscreened for\nsymptoms, referred\n\nPreventive treatment\nfor contacts without TB", COL["1"], "black"),
    ("Sentinel\nscreening", "Admitted with\npneumonia or severe\nmalnutrition\n(severe TB admitted\nmore often)\n\nEvery admitted child\noffered the\ndiagnostic step", COL["2b"], "white"),
    ("Health worker\nrounds", "Symptom screen at\n1, 2 or 4 rounds\na year\n\nReferral completed,\nthen diagnostic step\nat the facility", COL["3"], "black"),
    ("Private\nengagement", "Raises the diagnosis\nrate among children\nfirst seen privately\n\nCloses part of the\nprivate reporting gap\n(some false\nnotifications)", COL["4"], "black"),
]
w, gap = 0.18, 0.02
x0 = (1 - (5 * w + 4 * gap)) / 2
X = [x0 + i * (w + gap) for i in range(5)]
for i, (title, body, c, tc) in enumerate(cols):
    x = X[i]
    box(ax, x, 0.745, w, 0.085, title, fc=c, bold=True, fs=9, tc=tc)
    box(ax, x, 0.475, w, 0.265, body, fs=8)
    arrow(ax, 0.5, 0.905, x + w / 2, 0.83)
box(ax, X[0], 0.355, w, 0.08, "Standard care,\nno screening step", fs=8, fc="#EEEEEE")
box(ax, X[4], 0.355, w, 0.08, "Provider's own\ndiagnosis, no\nscreening step", fs=8, fc="#EEEEEE")
box(ax, X[1], 0.355, X[3] + w - X[1], 0.08, "Same diagnostic step after a positive screen or admission:\nstool Xpert Ultra plus clinical evaluation (or WHO algorithm A),\ndiagnosed if either is positive", fs=8, fc="#FFFFFF")
for i in range(5):
    arrow(ax, X[i] + w / 2, 0.475, X[i] + w / 2, 0.435)
box(ax, 0.06, 0.235, 0.88, 0.075, "A child is diagnosed on the earliest day that any route finds them and is counted once.\nChildren without TB who are diagnosed after screening are false positives.", fs=8, fc="#EEEEEE")
for i in range(5):
    arrow(ax, X[i] + w / 2, 0.355, X[i] + w / 2 if 0.06 < X[i] + w / 2 < 0.94 else 0.5, 0.31)
box(ax, 0.03, 0.105, 0.45, 0.095, "Diagnosed by day 365 (treated)\nActive finds notified 70 to 100%.\nPassive: public diagnoses notified to match the target,\nprivate diagnoses 20 to 60% as often", fs=7.8)
box(ax, 0.52, 0.105, 0.45, 0.095, "Not diagnosed by day 365\n(untreated)", fs=8)
arrow(ax, 0.40, 0.235, 0.255, 0.20); arrow(ax, 0.60, 0.235, 0.745, 0.20)
box(ax, 0.03, 0.01, 0.45, 0.07, "Death risk if treated\nnon-severe 0.5 to 3%, severe 14 to 26%", fs=8)
box(ax, 0.52, 0.01, 0.45, 0.07, "Death risk if untreated, front-loaded\noverall 36.8 to 50.6%, severe 80 to 100%", fs=8)
arrow(ax, 0.255, 0.105, 0.255, 0.08); arrow(ax, 0.745, 0.105, 0.745, 0.08)
save(fig, "Fig1")

import json, numpy as np
S = json.load(open(os.path.join(SIM, "summary.json")))["summary"]
OUTS = [("A", "Most extra\nchildren diagnosed"), ("G", "Most deaths\naverted"),
        ("B", "Most extra diagnosed\nper 1,000 screened"), ("E", "Fewest false positives\nper extra child")]
ARMS = [("1", "Household contacts"), ("2", "Sentinel screening"), ("3", "Health worker rounds"), ("4", "Private engagement")]
fig, axes = plt.subplots(2, 4, figsize=(7.5, 4.6), sharey=True)
for r, path in enumerate(["clin", "alg"]):
    for c, (k, title) in enumerate(OUTS):
        ax = axes[r, c]
        xs = np.arange(3); wbar = 0.2
        for j, (a, nm) in enumerate(ARMS):
            v = [S[f"{path}_{n}"]["ranks"][k].get(a, np.nan) for n in (1, 2, 4)]
            v = [x * 100 if x == x else 0 for x in v]
            ax.bar(xs + (j - 1.5) * wbar, v, wbar, color=COL[a], label=nm if (r == 0 and c == 0) else None)
        ax.set_xticks(xs); ax.set_xticklabels(["1", "2", "4"])
        ax.set_ylim(0, 100); ax.spines[["top", "right"]].set_visible(False)
        if r == 0: ax.set_title(title, fontsize=8.5)
        if r == 1: ax.set_xlabel("Health worker rounds a year", fontsize=8)
        if c == 0: ax.set_ylabel(("Clinical evaluation" if path == "clin" else "Treatment decision algorithm") + "\nProbability first (%)", fontsize=8)
fig.legend(loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.06, 1, 1))
save(fig, "Fig2")

LAB = {"prev_contacts": "TB prevalence in contacts", "c_hci": "Homes of index cases visited",
 "f_unrep": "Share of gap that is unreported treatment", "k_u5_contacts": "Under-5 contacts per index case",
 "p_ref_hh": "Referral of symptomatic contacts", "sens_clin": "Clinical evaluation sensitivity",
 "inc014": "TB incidence, ages 0 to 14", "s_sev": "Severe disease share", "p_adm_non": "Admission, non-severe TB",
 "share04_inc": "Share of child cases aged 0 to 4", "p_soc": "Diagnosis under standard inpatient care",
 "p_ref": "Referrals completed (rounds)", "c_chw": "Households reached per round",
 "ppm_mult": "Private diagnosis rate with engagement", "p_private": "First care in the private sector",
 "adm_rate": "Admission rate", "sens_sym_hh": "Contact symptom screen sensitivity",
 "spec_stool": "Stool Ultra specificity", "sens_stool": "Stool Ultra sensitivity", "cfr_untx": "Untreated case fatality", "spec_clin": "Clinical evaluation specificity",
 "spec_tda": "Algorithm specificity, sentinel", "spec_tda_low": "Algorithm specificity, contacts and rounds",
 "f_tpt_y1": "Prevented cases in year 1", "spec_sym_hh": "Contact symptom screen specificity",
 "p_presump_non": "Presumptive TB among admitted without TB", "sens_sym": "Symptom screen sensitivity (rounds)",
 "p_wu_sent": "Diagnostic step completed at sentinel sites", "p_presump_tb": "Presumptive TB among admitted with TB",
 "spec_sym": "Symptom screen specificity (rounds)", "p_private": "First care in the private sector"}
P = {}
blk = None
for line in open(os.path.join(SIM, "prcc.txt")):
    if line.startswith("---"):
        blk = line.strip("- \n")
    elif blk == "PRCC, pathway clin, rounds 1" and ":" in line:
        key, rest = line.strip().split(":", 1)
        P[key] = [(t.rsplit(" ", 1)[0].strip(), float(t.rsplit(" ", 1)[1])) for t in rest.split(";")]
panels = [("extra_1", "Household contacts", COL["1"]), ("extra_2", "Sentinel screening", COL["2"]),
          ("extra_3", "Health worker rounds", COL["3"]), ("extra_4", "Private engagement", COL["4"]),
          ("diff_yield_2_minus_1", "Sentinel minus household,\nextra per 1,000 screened", "#555555"),
          ("diff_fpx_2_minus_1", "Sentinel minus household,\nfalse positives per extra", "#999999")]
fig, axes = plt.subplots(3, 2, figsize=(7.5, 7.6))
for ax, (key, title, col) in zip(axes.flat, panels):
    items = P[key][::-1]
    ax.barh([LAB.get(n, n) for n, _ in items], [v for _, v in items], color=col)
    ax.axvline(0, color="#333333", lw=0.6); ax.set_xlim(-1, 1)
    ax.set_title(title, fontsize=9); ax.tick_params(axis="y", labelsize=7.5)
    ax.spines[["top", "right"]].set_visible(False)
for ax in axes[-1]: ax.set_xlabel("Partial rank correlation", fontsize=8.5)
fig.text(0.01, 0.985, "A", fontweight="bold", fontsize=11); fig.text(0.01, 0.33, "B", fontweight="bold", fontsize=11)
fig.tight_layout(rect=(0.02, 0, 1, 1))
save(fig, "Fig3")

C = json.load(open(os.path.join(SIM, "unreported_treatment_curve.json")))["paths"]["clin_1"]
PAN = [("A", "Most extra\nchildren diagnosed"), ("G", "Most deaths averted,\ncase finding"),
       ("H", "Most deaths averted,\nwith preventive treatment"), ("B", "Most extra diagnosed\nper 1,000 screened")]
fig, axes = plt.subplots(1, 4, figsize=(7.5, 2.9), sharey=True)
for L, ax, (k, title) in zip("ABCD", axes, PAN):
    ax.text(-0.08, 1.16, L, transform=ax.transAxes, fontweight="bold", fontsize=10)
    g = np.array(C[k]["grid"]) * 100
    for a, nm in ARMS:
        if a in C[k]["curve"]:
            ax.plot(g, np.array(C[k]["curve"][a]) * 100, color=COL[a], lw=1.6, label=nm if k == "A" else None)
    ax.set_title(title, fontsize=8.5); ax.set_ylim(0, 100); ax.set_xlim(0, 50)
    ax.set_xticks([0, 10, 20, 30, 40, 50]); ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("Unreported treatment (%)", fontsize=8)
axes[0].set_ylabel("Probability first (%)", fontsize=8)
fig.legend(loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.1, 1, 1))
save(fig, "S1_Fig")
