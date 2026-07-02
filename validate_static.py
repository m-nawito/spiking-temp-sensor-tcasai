"""
Validate the behavioral PTAT model against Cadence simulation data (Fig. 12).

Two matched pieces of data come from the same 250 Hz Cadence run:
  - the temperature applied over time (the triangular input file)
  - the resulting V_PTAT over time, for four Vshift settings

Because both are functions of time, they can be paired: at each instant the
temperature that went in and the voltage that came out are known. That gives
the sensor's real temperature-to-voltage characteristic, which is compared
against the behavioral model in ptat_sensor.py.

Despiking note: Cadence's adaptive solver emits dense bursts of samples
(~30 ns spacing vs the nominal ~4 us) around the VDD/2 crossing. These
bursts appear as vertical "ticks" in the raw data. They are not value
glitches, so value-based filters (e.g. median) cannot remove them. Instead,
a time-density despike is applied: any sample arriving less than 1 us after
its predecessor is dropped. This removes the solver bursts while leaving
the uniformly sampled data untouched.
"""

import numpy as np
import matplotlib.pyplot as plt

from ptat_sensor import ptat_voltage, VMID, PTAT_SLOPE

TEMP_FILE = "temp_traingular_function_250Hz.txt"
VPTAT_FILE = "icm_2025_fig9_250hz_vptat.csv"
VSHIFT_LABELS = ["60 mV", "90 mV", "120 mV", "150 mV"]

# Samples closer than this to their predecessor are solver bursts, not data.
MIN_DT_S = 1e-6

# Publication figure settings: 3.5 in single-column width, embedded fonts.
plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 8,
    "axes.labelsize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
})


def load_temperature_input(path):
    """Load the (time, temperature) input stimulus into two arrays."""
    times, temps = [], []
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) == 2:
                try:
                    t, temp = float(parts[0]), float(parts[1])
                except ValueError:
                    continue  # skip header lines like "time value"
                times.append(t)
                temps.append(temp)
    return np.array(times), np.array(temps)


def load_cadence_traces(path):
    """Load the Cadence CSV into a list of (time, value) arrays, one per Vshift.

    The file has comment lines starting with ';' and then data rows with eight
    comma-separated fields: time/value pairs for each of the four Vshift traces.
    Each trace can have its own time points, so they are kept separate.
    """
    rows = []
    with open(path) as f:
        for line in f:
            if line.startswith(";") or not line.strip():
                continue
            fields = [field.strip() for field in line.strip().split(",")]
            rows.append(fields)

    traces = []
    for trace_index in range(4):
        t_col, v_col = 2 * trace_index, 2 * trace_index + 1
        times, values = [], []
        for fields in rows:
            if len(fields) > v_col and fields[t_col] and fields[v_col]:
                times.append(float(fields[t_col]))
                values.append(float(fields[v_col]))
        traces.append((np.array(times), np.array(values)))
    return traces


def despike_by_time_density(t, v, min_dt=MIN_DT_S):
    """Drop samples that arrive less than min_dt after their predecessor.

    The Cadence adaptive solver clusters dozens of samples ~30 ns apart at
    the VDD/2 crossing; nominal spacing elsewhere is ~4 us. Dropping every
    sample whose gap to the immediately preceding raw sample is below
    min_dt removes the bursts while leaving uniformly sampled data intact.
    """
    keep = np.concatenate([[True], np.diff(t) >= min_dt])
    return t[keep], v[keep], int(np.count_nonzero(~keep))


def main():
    t_in, temp_in = load_temperature_input(TEMP_FILE)
    traces = load_cadence_traces(VPTAT_FILE)

    print(f"{'Vshift':>8} | {'removed':>7} | {'slope (mV/C)':>13} | "
          f"{'center T (C)':>13} | {'max nonlinearity (mV)':>22}")
    print("-" * 78)

    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    for label, (t_sim, v_sim), color in zip(VSHIFT_LABELS, traces, colors):
        # Remove the adaptive-solver bursts before any fitting.
        t_sim, v_sim, n_removed = despike_by_time_density(t_sim, v_sim)

        # Temperature that produced each V_PTAT sample (interpolate input onto
        # the simulation's time points).
        temp_at_sim = np.interp(t_sim, t_in, temp_in)

        # Keep only the operating range 0..80 C for the fit.
        in_range = (temp_at_sim >= 0) & (temp_at_sim <= 80)
        x = temp_at_sim[in_range]
        y = v_sim[in_range]

        # Straight-line fit: voltage = slope * temperature + intercept.
        slope, intercept = np.polyfit(x, y, 1)
        center_temp = (VMID - intercept) / slope  # temperature where V = VDD/2

        # How far the real data strays from a perfect straight line.
        nonlinearity_mv = np.max(np.abs(y - (slope * x + intercept))) * 1e3

        print(f"{label:>8} | {n_removed:>7} | {slope * 1e3:>13.3f} | "
              f"{center_temp:>13.2f} | {nonlinearity_mv:>22.3f}")

        # Plot real data (dots) and model prediction (dashed) on the same axes.
        ax.scatter(x, y * 1e3, s=1, color=color, alpha=0.25, rasterized=True)
        temp_line = np.linspace(0, 80, 100)
        model_line = ptat_voltage(temp_line, center_temp) * 1e3
        ax.plot(temp_line, model_line, "--", color=color, linewidth=1.0,
                label=rf"$V_{{\mathrm{{shift}}}}$ = {label}")

    ax.axhline(VMID * 1e3, color="black", linestyle=":", linewidth=0.8)
    ax.text(1, VMID * 1e3 + 5, r"$V_{\mathrm{DD}}/2$ = 500 mV", fontsize=7)
    ax.set_xlabel(r"Temperature ($^\circ$C)")
    ax.set_ylabel(r"$V_{\mathrm{PTAT}}$ (mV)")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig("ptat_validation.pdf")
    fig.savefig("ptat_validation.png", dpi=300)

    print("\nModel slope for reference:", PTAT_SLOPE * 1e3, "mV/C")
    print("Saved ptat_validation.pdf and ptat_validation.png")


if __name__ == "__main__":
    main()
