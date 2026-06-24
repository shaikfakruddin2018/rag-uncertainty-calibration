"""Generate premium dark-themed charts from thesis results."""
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
from matplotlib.patches import FancyBboxPatch

# ---- brand palette ----
BG      = "#0a0c10"
PANEL   = "#11151d"
GRID    = "#1c2230"
TEXT    = "#e6e9f0"
DIM     = "#9aa3b5"
FAINT   = "#5b6478"
CYAN    = "#38bdf8"
INDIGO  = "#818cf8"
TEAL    = "#22d3ee"
GREEN   = "#34d399"
AMBER   = "#f5a623"
RED     = "#ff6b6b"

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "text.color": TEXT, "axes.labelcolor": DIM, "xtick.color": DIM, "ytick.color": DIM,
    "font.family": "DejaVu Sans", "font.size": 12,
    "axes.edgecolor": GRID, "axes.linewidth": 1.0,
})

# ============================================================
# CHART 1 — Embedding model retrieval comparison
# ============================================================
models = ["bge-base", "e5-base", "openai-small", "openai-large", "mpnet-base"]
recall1 = [0.46, 0.39, 0.40, 0.34, 0.28]
recall3 = [0.64, 0.68, 0.58, 0.53, 0.57]
recall5 = [0.77, 0.79, 0.68, 0.67, 0.66]
mrr     = [0.569, 0.545, 0.503, 0.453, 0.422]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.2), gridspec_kw={"width_ratios": [1.5, 1]})
fig.suptitle("Embedding Model Retrieval Performance", fontsize=20, fontweight="bold",
             color=TEXT, x=0.5, y=0.99)
fig.text(0.5, 0.93, "100 QA pairs over financial filings  ·  open-source BGE-base leads on MRR & Recall@1",
         ha="center", fontsize=12, color=FAINT)

# --- left: grouped Recall@K ---
x = np.arange(len(models))
w = 0.26
b1 = ax1.bar(x - w, recall1, w, label="Recall@1", color=CYAN)
b2 = ax1.bar(x,      recall3, w, label="Recall@3", color=INDIGO)
b3 = ax1.bar(x + w,  recall5, w, label="Recall@5", color=TEAL)
ax1.set_xticks(x); ax1.set_xticklabels(models, rotation=15, fontsize=10.5, color=TEXT)
ax1.set_ylim(0, 0.9); ax1.set_ylabel("Score")
ax1.set_title("Recall@K  (higher = better)", fontsize=13, color=DIM, pad=10)
ax1.grid(axis="y", color=GRID, linewidth=0.8, alpha=0.6); ax1.set_axisbelow(True)
for s in ["top", "right"]: ax1.spines[s].set_visible(False)
ax1.legend(frameon=False, loc="upper right", fontsize=10.5, labelcolor=TEXT)

# --- right: MRR ranking horizontal ---
order = np.argsort(mrr)
mods_o = [models[i] for i in order]
mrr_o  = [mrr[i] for i in order]
colors = [GREEN if m == "bge-base" else CYAN for m in mods_o]
bars = ax2.barh(mods_o, mrr_o, color=colors, height=0.62)
ax2.set_xlim(0, 0.65)
ax2.set_title("Mean Reciprocal Rank (MRR)", fontsize=13, color=DIM, pad=10)
ax2.grid(axis="x", color=GRID, linewidth=0.8, alpha=0.6); ax2.set_axisbelow(True)
for s in ["top", "right"]: ax2.spines[s].set_visible(False)
ax2.tick_params(labelsize=10.5)
for b, v in zip(bars, mrr_o):
    ax2.text(v + 0.012, b.get_y() + b.get_height()/2, f"{v:.3f}",
             va="center", ha="left", color=TEXT, fontsize=10.5, fontweight="bold")
ax2.text(0.555, 0.05, "★ best", color=GREEN, fontsize=10, fontweight="bold")

plt.tight_layout(rect=[0, 0, 1, 0.91])
plt.savefig("charts/retrieval_comparison.png", dpi=200, bbox_inches="tight")
plt.close()
print("saved retrieval_comparison.png")

# ============================================================
# CHART 2 — Calibration improvement (isotonic regression)
# ============================================================
fig, (axA, axB) = plt.subplots(1, 2, figsize=(14, 6.4), gridspec_kw={"width_ratios": [1, 1]})
fig.suptitle("Uncertainty Calibration — Post-hoc Isotonic Regression", fontsize=20,
             fontweight="bold", color=TEXT, x=0.5, y=1.0)
fig.text(0.5, 0.935, "Held-out test split  ·  lower = better calibrated  ·  ECE reduced by ~32%",
         ha="center", fontsize=12, color=FAINT)

# --- A: ECE & Brier before/after ---
labels = ["ECE", "Brier Score"]
before = [0.135, 0.198]
after  = [0.092, 0.183]
x = np.arange(len(labels)); w = 0.34
bb = axA.bar(x - w/2, before, w, label="Before", color=AMBER)
ba = axA.bar(x + w/2, after,  w, label="After (calibrated)", color=GREEN)
axA.set_xticks(x); axA.set_xticklabels(labels, fontsize=12, color=TEXT)
axA.set_ylim(0, 0.24); axA.set_ylabel("Error")
axA.grid(axis="y", color=GRID, linewidth=0.8, alpha=0.6); axA.set_axisbelow(True)
for s in ["top", "right"]: axA.spines[s].set_visible(False)
axA.legend(frameon=False, fontsize=11, labelcolor=TEXT, loc="upper right")
for bars in (bb, ba):
    for b in bars:
        axA.text(b.get_x()+b.get_width()/2, b.get_height()+0.005, f"{b.get_height():.3f}",
                 ha="center", color=TEXT, fontsize=10.5, fontweight="bold")
axA.set_title("Calibration error before vs after", fontsize=13, color=DIM, pad=10)

# --- B: headline metrics cards ---
axB.axis("off")
axB.set_title("Study at a glance", fontsize=13, color=DIM, pad=10)
cards = [
    ("100",   "QA pairs evaluated", CYAN),
    ("66%",   "Answer accuracy (LLM-as-judge)", INDIGO),
    ("5",     "Embedding models compared", TEAL),
    ("-32%",  "ECE after calibration", GREEN),
]
for i, (val, lab, col) in enumerate(cards):
    r, c = divmod(i, 2)
    x0, y0 = 0.04 + c*0.5, 0.55 - r*0.45
    box = FancyBboxPatch((x0, y0), 0.42, 0.36, boxstyle="round,pad=0.02,rounding_size=0.03",
                         transform=axB.transAxes, facecolor=PANEL, edgecolor=GRID, linewidth=1.2)
    axB.add_patch(box)
    axB.text(x0+0.21, y0+0.225, val, transform=axB.transAxes, ha="center", va="center",
             fontsize=28, fontweight="bold", color=col)
    axB.text(x0+0.21, y0+0.07, lab, transform=axB.transAxes, ha="center", va="center",
             fontsize=10, color=DIM)

plt.tight_layout(rect=[0, 0, 1, 0.89])
plt.savefig("charts/calibration_improvement.png", dpi=200, bbox_inches="tight")
plt.close()
print("saved calibration_improvement.png")
print("DONE")
