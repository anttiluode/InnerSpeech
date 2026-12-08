"""Figures for the InnerSpeech paper, drawn from the run files in ../data.

Run from the repository root:  python paper/figures.py
The JSON files in data/ are copied unchanged from OffsetResolvedJspaceLens/runs (Dec 8 2026 runs).
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np

D = "data"
OUT = os.path.join("paper", "fig")
os.makedirs(OUT, exist_ok=True)
M = ["Qwen3-1.7B", "SmolLM2-1.7B", "OLMo-2-1B"]
SHORT = {"Qwen3-1.7B": "Qwen3", "SmolLM2-1.7B": "SmolLM2", "OLMo-2-1B": "OLMo-2"}
COL = {"Qwen3-1.7B": "#d97b0f", "SmolLM2-1.7B": "#2f6fae", "OLMo-2-1B": "#3a8f3a"}
NOW, LATER, GREY, HEAD = "#d97b0f", "#2f6fae", "#9a9a9a", "#8e3b8e"
DEPTHS = np.round(np.linspace(0.10, 0.95, 12), 3)
BINS = ["0 (now)", "1", "2-4", "5-16", "17-48", "49-95"]
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 9, "axes.titlesize": 9,
                     "axes.labelsize": 9, "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


def J(m, f):
    with open(os.path.join(D, m, f + ".json")) as fh:
        return json.load(fh)


# 1. The grid: where a push can go -------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.6, 2.9))
ax.set_axis_off()
npos, nlay = 13, 7
for i in range(npos):
    for j in range(nlay):
        ax.add_patch(Rectangle((i - 0.33, j - 0.25), 0.66, 0.5, fc="#f3f3f3", ec="#d0d0d0", lw=0.5))
p, l = 1, 2
ax.add_patch(Rectangle((p - 0.33, l - 0.25), 0.66, 0.5, fc="#ffe2b8", ec=NOW, lw=1.2))
ax.text(p, l, "push", ha="center", va="center", fontsize=7)
# now: straight up the column
ax.add_patch(FancyArrowPatch((p, l + 0.3), (p, nlay - 0.7), arrowstyle="-|>", mutation_scale=9, color=NOW, lw=1.6))
ax.text(p - 0.5, nlay - 0.35, "now: the next token\n(stays in its own column)", ha="left", va="bottom", fontsize=7.5,
        color=NOW)
# later: up one layer, across through a head, then up
q = 9
ax.add_patch(FancyArrowPatch((p + 0.15, l + 0.3), (p + 0.15, l + 0.95), arrowstyle="-", color=LATER, lw=1.4))
ax.add_patch(FancyArrowPatch((p + 0.3, l + 1.0), (q - 0.3, l + 1.0), connectionstyle="arc3,rad=-0.25",
                             arrowstyle="-|>", mutation_scale=9, color=HEAD, lw=1.6))
ax.text((p + q) / 2, l + 2.55, "an attention head at a later position reads the pushed one",
        ha="center", va="bottom", fontsize=7.5, color=HEAD)
ax.add_patch(FancyArrowPatch((q, l + 1.3), (q, nlay - 0.7), arrowstyle="-|>", mutation_scale=9, color=LATER, lw=1.6))
ax.text(q + 0.45, nlay - 0.35, "later: a prediction\n8 tokens on", ha="left", va="bottom", fontsize=7.5,
        color=LATER)
ax.annotate("", xy=(-0.9, nlay - 0.6), xytext=(-0.9, -0.3), arrowprops=dict(arrowstyle="-|>", color="#555", lw=0.8))
ax.text(-1.15, (nlay - 1) / 2, "layers", rotation=90, ha="center", va="center", fontsize=8, color="#555")
ax.annotate("", xy=(npos - 0.4, -0.75), xytext=(-0.4, -0.75), arrowprops=dict(arrowstyle="-|>", color="#555", lw=0.8))
ax.text((npos - 1) / 2, -1.05, "positions in the text (tokens)", ha="center", va="top", fontsize=8, color="#555")
ax.set_xlim(-1.4, npos + 1.6)
ax.set_ylim(-1.4, nlay + 0.9)
fig.savefig(os.path.join(OUT, "grid.pdf"))

# 2. The weighting by depth ----------------------------------------------------------------------------
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.35), sharey=True)
cm = plt.get_cmap("Blues")
cols = [NOW] + [cm(v) for v in (0.85, 0.7, 0.55, 0.4, 0.25)]
for k, m in enumerate(M):
    S = np.array(J(m, "analysis")["share_of_lens_norm"])
    axs[k].stackplot(DEPTHS, S.T, colors=cols, labels=BINS, lw=0)
    axs[k].set(title=SHORT[m], xlabel="relative depth", xlim=(0.1, 0.95), ylim=(0, 1))
axs[0].set_ylabel("share of the J-lens")
h, lab = axs[0].get_legend_handles_labels()
fig.legend(h[::-1], lab[::-1], title="token offset $\\tau$", loc="center left", bbox_to_anchor=(0.91, 0.5),
           frameon=False, fontsize=7, title_fontsize=7)
fig.subplots_adjust(wspace=0.12, right=0.9)
fig.savefig(os.path.join(OUT, "weighting.pdf"))

# 3. Where a push puts its weight, and how far it reaches -----------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(6.8, 2.45))
x = np.arange(3)
conds = (("now", NOW, "now"), ("full", "#777777", "full lens"), ("later", LATER, "later"), ("random", GREY, "random"))
for i, (key, c, lab) in enumerate(conds):
    v = [J(m, "steer")[f"{key}_later"] / J(m, "steer")[f"{key}_next"] for m in M]
    ax[0].bar(x + (i - 1.5) * 0.2, v, 0.19, color=c, label=lab)
ax[0].set_xticks(x, [SHORT[m] for m in M])
ax[0].set(ylabel="lift 5-16 later / lift at next token", title="timing of one push (depth 0.33)", ylim=(0, 0.27))
ax[0].legend(frameon=False, ncol=2, fontsize=7, loc="upper left")
for m in M:
    Q = np.array(J(m, "p36")["profile_later"])
    ax[1].plot(DEPTHS, Q[:, 29:41].mean(1) / Q[:, 1:5].mean(1), "o-", ms=3, color=COL[m], label=SHORT[m])
ax[1].set(xlabel="push depth", ylabel="lift at 29-40 / lift at 1-4", ylim=(0, 1), title="reach of a 'later' push")
ax[1].legend(frameon=False)
fig.subplots_adjust(wspace=0.35)
fig.savefig(os.path.join(OUT, "timing.pdf"))

# 4. The carriers --------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.35))
ks = [1, 2, 4, 8, 16, 32]
for m in M:
    q = J(m, "p37")
    ax[0].plot(ks, [100 * q[f"top{k}_removed"] for k in ks], "o-", ms=3, color=COL[m], label=SHORT[m])
    ax[0].plot([8], [100 * q["random8_removed"]], "x", ms=6, color=COL[m])
ax[0].set_xscale("log", base=2)
ax[0].set_xticks(ks, [str(k) for k in ks])
ax[0].set(xlabel="heads restored (top $k$)", ylabel="% of delayed lift removed", ylim=(-5, 100),
          title="restoring heads")
ax[0].text(1.0, 6, "x = 8 random heads\n(same layers)", fontsize=7, color="#555")
ax[0].legend(frameon=False, loc="upper left", fontsize=7)
for k, (lab, key) in enumerate((("'later' push", "exact_sel_later"), ("'now' push", "exact_sel_now"))):
    t = [J(m, "p40")[key]["top8"] for m in M]
    r = [J(m, "p40")[key]["random8"] for m in M]
    ax[k + 1].bar(x - 0.18, t, 0.34, color=LATER if k == 0 else NOW, label="relay heads")
    ax[k + 1].bar(x + 0.18, r, 0.34, color=GREY, label="random heads")
    ax[k + 1].axhline(1, color="#555", lw=0.6, ls=":")
    ax[k + 1].set_xticks(x, [SHORT[m] for m in M])
    ax[k + 1].tick_params(axis="x", labelsize=7)
    ax[k + 1].set(title=f"value change, {lab}", ylim=(0, 2.9))
ax[1].set_ylabel("relative to a random push")
ax[1].legend(frameon=False, loc="upper left", fontsize=7)
fig.subplots_adjust(wspace=0.42)
fig.savefig(os.path.join(OUT, "heads.pdf"))
print("figures written to", OUT)
