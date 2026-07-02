"""
Validate the dynamic spike encoder against Cadence circuit-simulation VOUT data.

Package A validated the static map (temperature -> V_PTAT). This script validates
the dynamic half: does the Schmitt-trigger model switch its output at the same
instants the real circuit does?

Method
------
The measured VOUT trace is a digital pulse: it goes HIGH while the temperature is
above the set-point and LOW otherwise. We read off the real rising and falling
edge times, run our encoder on the same triangular temperature input, and compare
the model's event times against the measured ones for all four Vshift settings.
"""

import numpy as np
import matplotlib.pyplot as plt

from dynamic_encoder import encode, ptat_from_vshift, VMID, DEFAULT_HYSTERESIS_V

TEMP_FILE = "temp_traingular_function_250Hz.txt"
VOUT_FILE = "icm_2025_fig9_250hz_vout.csv"
VSHIFTS_MV = [60, 90, 120, 150]
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]


def load_temperature_input(path):
    """Load (time, temperature in deg C) from the triangular input file."""
    times, temps = [], []
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) == 2:
                try:
                    t, temp = float(parts[0]), float(parts[1])
                except ValueError:
                    continue
                times.append(t)
                temps.append(temp)
    return np.array(times), np.array(temps)


def load_vout_traces(path):
    """Load the four measured VOUT (time, voltage) traces from the Cadence CSV."""
    rows = []
    with open(path) as f:
        for line in f:
            if line.startswith(";") or not line.strip():
                continue
            rows.append([c.strip() for c in line.strip().split(",")])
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


def measured_edges(t_sim, v_sim, mid=0.5):
    """Rising and falling edge times of a measured digital pulse."""
    hi = v_sim > mid
    rises = np.where(np.diff(hi.astype(int)) == 1)[0]
    falls = np.where(np.diff(hi.astype(int)) == -1)[0]
    rise_t = t_sim[rises + 1] if len(rises) else np.array([])
    fall_t = t_sim[falls + 1] if len(falls) else np.array([])
    return rise_t, fall_t


def main():
    t_in, temp_in = load_temperature_input(TEMP_FILE)
    vout_traces = load_vout_traces(VOUT_FILE)

    # VOUT only covers the first cycle; restrict the input to that window.
    window = t_in <= 4e-3
    t_win, temp_win = t_in[window], temp_in[window]

    print(f"{'Vshift':>7} | {'edge':>7} | {'measured (ms)':>13} | "
          f"{'model (ms)':>11} | {'error (us)':>10}")
    print("-" * 62)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)

    for vshift, (t_sim, v_sim), color, ax in zip(
            VSHIFTS_MV, vout_traces, COLORS, axes.ravel()):

        # Real circuit edges.
        rise_meas, fall_meas = measured_edges(t_sim, v_sim)

        # Model on the same input.
        out = encode(t_win, temp_win, vshift)
        ev_t, ev_edge = out["event_times"], out["event_edges"]
        rise_model = ev_t[ev_edge == 1]
        fall_model = ev_t[ev_edge == -1]

        for name, meas, model in (("rising", rise_meas, rise_model),
                                  ("falling", fall_meas, fall_model)):
            m_ms = meas[0] * 1e3 if len(meas) else float("nan")
            mod_ms = model[0] * 1e3 if len(model) else float("nan")
            err_us = (mod_ms - m_ms) * 1e3
            print(f"{vshift:>5} mV | {name:>7} | {m_ms:>13.3f} | "
                  f"{mod_ms:>11.3f} | {err_us:>10.1f}")

        # Plot: measured VOUT vs model digital output, scaled to overlay.
        ax.plot(t_sim * 1e3, v_sim, color=color, linewidth=1.0,
                label="circuit simulation VOUT")
        ax.plot(out["times"] * 1e3, out["digital"], "k--", linewidth=1.2,
                label="model output")
        ax.set_title(f"Vshift = {vshift} mV", fontsize=10)
        ax.set_ylabel("output (V / state)")
        ax.set_ylim(-0.1, 1.15)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="center right", fontsize=8)

    for ax in axes[1]:
        ax.set_xlabel("time (ms)")
    fig.suptitle("Dynamic encoder vs circuit simulation VOUT", fontsize=12)
    fig.tight_layout()
    fig.savefig("dynamic_validation.png", dpi=150)
    print("\nSaved dynamic_validation.png")
    print(f"(hysteresis window used: {DEFAULT_HYSTERESIS_V*1e3:.1f} mV)")


if __name__ == "__main__":
    main()
