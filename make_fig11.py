"""
Generate Fig. 11: the system-level validation pipeline (two-tier block diagram).

(a) Physical tier: the proposed 45 nm CMOS encoder -- tunable PTAT core
    driving an adjustable-hysteresis Schmitt trigger -- validated at
    transistor level with edge timing within +/-77 us.
(b) System tier: the validated behavioral model replicated as a population
    of 12 pixels with set-points staggered from 34 C to 76 C through the
    calibration law (8), converting battery thermal traces into sparse
    event streams classified by a two-layer LIF SNN.

Output: fig11_system_pipeline.pdf (vector) and .png (300 dpi), relative paths.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 8,
})

TXT = 7
EDGE = "#2b2b2b"
FILL_A = "#dce9f5"   # physical tier
FILL_B = "#e4f0e2"   # system tier
FILL_D = "#f5e6dc"   # decision
ARROW = dict(arrowstyle="-|>", mutation_scale=8, lw=1.0, color=EDGE)


def box(ax, x, y, w, h, lines, fill, fs=TXT):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.010,rounding_size=0.012",
                                fc=fill, ec=EDGE, lw=1.0))
    ax.text(x + w / 2, y + h / 2, "\n".join(lines),
            ha="center", va="center", fontsize=fs, linespacing=1.3)


def arrow(ax, p0, p1, ls="-"):
    ax.add_patch(FancyArrowPatch(p0, p1, linestyle=ls, **ARROW))


def spike_train(ax, x, y, w, h, positions, color=EDGE, lw=0.9):
    ax.plot([x, x + w], [y, y], color=color, lw=lw)
    for f in positions:
        ax.plot([x + f * w, x + f * w], [y, y + h], color=color, lw=lw)


def main():
    fig, ax = plt.subplots(figsize=(3.5, 3.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # ------------------------------------------------------------------ (a)
    ax.text(0.01, 0.995, "(a)", fontsize=8, fontweight="bold", va="top")
    ax.text(0.52, 0.995, "45 nm CMOS encoder (Secs. II\u2013IV)",
            fontsize=TXT, ha="center", va="top", style="italic")

    ya, ha = 0.775, 0.13
    box(ax, 0.03, ya, 0.24, ha, ["Tunable", "PTAT core"], FILL_A)
    box(ax, 0.38, ya, 0.32, ha, ["Adjustable", "Schmitt trigger"], FILL_A)

    # control inputs from above
    arrow(ax, (0.15, 0.945), (0.15, ya + ha + 0.012))
    ax.text(0.165, 0.945, r"$V_{\mathrm{shift}}$", fontsize=TXT, va="top")
    arrow(ax, (0.55, 0.945), (0.55, ya + ha + 0.012))
    ax.text(0.565, 0.945, r"$\Delta V_{\mathrm{h}}$", fontsize=TXT, va="top")

    arrow(ax, (0.28, ya + ha / 2), (0.37, ya + ha / 2))
    ax.text(0.325, ya + ha / 2 + 0.022, r"$V_{\mathrm{PTAT}}$",
            ha="center", fontsize=TXT)

    arrow(ax, (0.71, ya + ha / 2), (0.77, ya + ha / 2))
    spike_train(ax, 0.78, ya + 0.035, 0.19, 0.055, [0.08, 0.33, 0.55, 0.86])
    ax.text(0.875, ya + 0.005, "spikes", ha="center", va="top", fontsize=TXT)

    ax.text(0.5, ya - 0.055,
            "validated at transistor level: edge timing within \u00b177 \u00b5s",
            ha="center", fontsize=TXT)

    # ------------------------------------------------- tier link (a) -> (b)
    arrow(ax, (0.36, ya - 0.085), (0.36, 0.585), ls=(0, (4, 3)))
    ax.text(0.38, 0.635, "behavioral model (Sec. V)",
            fontsize=TXT, va="center")

    # ------------------------------------------------------------------ (b)
    ax.text(0.01, 0.575, "(b)", fontsize=8, fontweight="bold", va="top")
    ax.text(0.60, 0.575, "system-level demonstration (Sec. VI)",
            fontsize=TXT, ha="center", va="top", style="italic")

    yb, hb = 0.30, 0.21
    box(ax, 0.17, yb, 0.28, hb,
        ["Population", "encoder", "12 pixels", "34\u201376 \u00b0C via (8)"],
        FILL_B)
    box(ax, 0.60, yb + 0.02, 0.22, hb - 0.04,
        ["LIF SNN", "12\u201324\u20132", "(snnTorch)"], FILL_B)
    box(ax, 0.86, yb + 0.05, 0.125, hb - 0.10, ["normal /", "runaway"], FILL_D, fs=6.5)

    # temperature trace input (normal warming, then runaway upturn)
    t = np.linspace(0, 1, 300)
    trace = yb + 0.02 + 0.010 * np.sin(9 * t) + 0.05 * t \
        + 0.55 * np.maximum(0, t - 0.62) ** 2
    ax.plot(0.015 + 0.12 * t, trace, color="#a03020", lw=1.1)
    ax.text(0.075, yb - 0.015, r"$T(t)$", ha="center", va="top", fontsize=TXT)
    arrow(ax, (0.135, yb + 0.10), (0.165, yb + 0.10))

    # arrow encoder -> SNN, with a small population raster underneath
    arrow(ax, (0.46, yb + hb / 2), (0.59, yb + hb / 2))
    rng = np.random.default_rng(3)
    for k in range(5):
        yy = yb - 0.075 - 0.026 * k
        spike_train(ax, 0.30, yy, 0.24, 0.016,
                    np.sort(rng.uniform(0.10 + 0.14 * k, 0.97, 2)),
                    color="#356a35")
    ax.text(0.42, yb - 0.235, "sparse events", ha="center", va="top",
            fontsize=TXT)

    arrow(ax, (0.83, yb + hb / 2), (0.85, yb + hb / 2))

    ax.text(0.5, 0.015,
            "100% accuracy \u00b7 18.2 s median latency \u00b7 "
            "15\u2013150\u00d7 fewer inputs",
            ha="center", fontsize=6.5)

    fig.tight_layout(pad=0.2)
    fig.savefig("fig11_system_pipeline.pdf")
    fig.savefig("fig11_system_pipeline.png", dpi=300)
    print("Saved fig11_system_pipeline.pdf and fig11_system_pipeline.png")


if __name__ == "__main__":
    main()
