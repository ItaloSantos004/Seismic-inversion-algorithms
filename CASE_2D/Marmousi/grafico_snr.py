import numpy as np
import matplotlib.pyplot as plt

# ====== EDIT HERE ======
SNR = np.array([10, 15, 20, 25, 30, 35, 40])                    # x axis (dB)
ERR_V = np.array([26.34, 21.08, 15.62, 11.23, 7.27, 4.47, 2.46])     # velocity
ERR_RHO = np.array([27.01, 23.25, 18.03, 13.34, 8.40, 5.00, 2.64])   # density
ERR_Z = np.array([14.93, 7.97, 4.28, 2.44, 1.56, 0.93, 0.63])     # impedance
LOG_Y = False          # True for logarithmic y axis
TITLE = "Error versus SNR"   # None to omit the title (e.g. use LaTeX \caption)
OUT = "erro_snr"       # writes erro_snr.pdf and erro_snr.png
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
ax.plot(SNR, ERR_V, "o-", color="#0072B2", label="Velocity")
ax.plot(SNR, ERR_RHO, "o-", color="#D55E00", label="Density")
ax.plot(SNR, ERR_Z, "o-", color="#000000", label="Impedance")

ax.set_xlabel("SNR (dB)")
ax.set_ylabel("Relative error")
if TITLE:
    ax.set_title(TITLE, fontsize=10)
if LOG_Y:
    ax.set_yscale("log")
ax.grid(True, linewidth=0.4, alpha=0.4)
ax.legend(frameon=False)
fig.tight_layout(pad=0.4)

fig.savefig(OUT + ".pdf")
fig.savefig(OUT + ".png", dpi=300)
print(f"Done: {OUT}.pdf and {OUT}.png")