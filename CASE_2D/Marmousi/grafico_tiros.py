import numpy as np
import matplotlib.pyplot as plt

# ====== EDIT HERE ======
SHOTS = np.array([1, 5, 10, 25, 50, 100])                      # x axis
ERR_V = np.array([15.62, 7.18, 5.51, 3.83, 3.20, 2.75])      # velocity
ERR_RHO = np.array([18.03, 9.13, 6.83, 6.01, 5.19, 5.20])    # density
ERR_Z = np.array([4.28, 1.80, 1.44, 1.33, 1.25, 1.20])     # impedance
LOG_X = False          # True for log2 x axis (useful for 2^n shots)
LOG_Y = False          # True for logarithmic y axis
TITLE = "Error versus number of shots (SNR 20 dB)"   # None to omit the title
OUT = "erro_tiros"     # writes erro_tiros.pdf and erro_tiros.png
# =======================

# ---- journal-style formatting (single column, ~3.5 in wide) ----
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.3,
    "lines.markersize": 4.5,
    "pdf.fonttype": 42,   # embeds TrueType fonts (journal-friendly)
    "ps.fonttype": 42,
})

fig, ax = plt.subplots(figsize=(3.5, 2.7))

# colorblind-safe colors + distinct markers/linestyles (readable in grayscale)
ax.plot(SHOTS, ERR_V, "o-", color="#0072B2", label="Velocity")
ax.plot(SHOTS, ERR_RHO, "o-", color="#D55E00", label="Density")
ax.plot(SHOTS, ERR_Z, "o-", color="#000000", label="Impedance")

ax.set_xlabel("Number of shots")
ax.set_ylabel("Relative error")
if TITLE:
    ax.set_title(TITLE, fontsize=10)
if LOG_X:
    ax.set_xscale("log", base=2)
    ax.set_xticks(SHOTS)
    ax.set_xticklabels([str(int(s)) for s in SHOTS])
if LOG_Y:
    ax.set_yscale("log")
ax.grid(True, linewidth=0.4, alpha=0.4)
ax.legend(frameon=False)
fig.tight_layout(pad=0.4)

fig.savefig(OUT + ".pdf")
fig.savefig(OUT + ".png", dpi=300)
print(f"Done: {OUT}.pdf and {OUT}.png")