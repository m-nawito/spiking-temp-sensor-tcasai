"""
Synthetic battery thermal traces for the anomaly-detection demo.

These are slow, realistic temperature-vs-time curves on a seconds-to-minutes
scale (not the fast 250 Hz lab stimulus used to validate the encoder). Each
trace belongs to one of two classes:

  normal   -- ordinary charge/discharge warming and cycling. Temperature drifts
              up gently, wobbles a little, and stays within a safe band.
  runaway  -- starts out looking normal, then at a random onset time the cell
              begins to self-heat and the temperature accelerates upward. This
              runaway onset (a sharply rising dT/dt) is what we want to catch.

The generator returns the temperature trace, the per-sample time stamps, and --
for the runaway class -- the onset time, which lets us measure detection latency.
"""

import numpy as np

# Time base for the "true" continuous temperature signal.
WINDOW_S = 120.0        # length of each observation, seconds
DT_S = 0.05             # truth resolution, seconds (20 Hz internal)

SAFE_BASE_C = 30.0      # resting cell temperature
SAFE_CEILING_C = 60.0   # normal operation stays below this


def _time_axis():
    return np.arange(0.0, WINDOW_S, DT_S)


def make_normal(rng):
    """One normal trace: gentle warming + mild cycling + noise."""
    t = _time_axis()
    # Slow warming over the window (charging), random final rise 8-25 C.
    final_rise = rng.uniform(8.0, 25.0)
    warming = final_rise * (t / WINDOW_S)
    # Mild thermal cycling (charge/discharge ripple).
    cycle_period = rng.uniform(15.0, 35.0)
    cycle_amp = rng.uniform(0.5, 2.5)
    cycling = cycle_amp * np.sin(2 * np.pi * t / cycle_period)
    noise = rng.normal(0.0, 0.3, size=t.shape)
    temp = SAFE_BASE_C + warming + cycling + noise
    return t, temp, None


def make_runaway(rng):
    """One runaway trace: normal-looking, then accelerating self-heating."""
    t = _time_axis()
    # Normal-looking baseline first.
    final_rise = rng.uniform(5.0, 18.0)
    warming = final_rise * (t / WINDOW_S)
    cycle_period = rng.uniform(15.0, 35.0)
    cycle_amp = rng.uniform(0.5, 2.5)
    cycling = cycle_amp * np.sin(2 * np.pi * t / cycle_period)
    noise = rng.normal(0.0, 0.3, size=t.shape)
    temp = SAFE_BASE_C + warming + cycling + noise

    # Runaway onset somewhere in the middle of the window.
    onset_s = rng.uniform(0.35 * WINDOW_S, 0.7 * WINDOW_S)
    # Accelerating self-heating after onset: exponential growth.
    tau = rng.uniform(6.0, 14.0)          # growth time constant, seconds
    after = np.clip(t - onset_s, 0.0, None)
    runaway_rise = np.where(t >= onset_s,
                            np.expm1(after / tau), 0.0)
    # Scale so the cell reaches a clearly dangerous temperature.
    runaway_rise *= rng.uniform(2.5, 5.0)
    temp = temp + runaway_rise
    # Cap at a physical-ish ceiling to avoid absurd values.
    temp = np.clip(temp, None, 200.0)
    return t, temp, onset_s


def make_dataset(n_per_class=200, seed=0):
    """Build a labelled dataset of traces.

    Returns:
      times        : shared time axis (s)
      temps        : array [n_samples, n_timepoints] of temperature traces
      labels       : array [n_samples], 0 = normal, 1 = runaway
      onsets       : array [n_samples], runaway onset time (s) or nan for normal
    """
    rng = np.random.default_rng(seed)
    times = _time_axis()
    temps, labels, onsets = [], [], []

    for _ in range(n_per_class):
        _, temp, _ = make_normal(rng)
        temps.append(temp)
        labels.append(0)
        onsets.append(np.nan)

    for _ in range(n_per_class):
        _, temp, onset = make_runaway(rng)
        temps.append(temp)
        labels.append(1)
        onsets.append(onset)

    temps = np.array(temps)
    labels = np.array(labels)
    onsets = np.array(onsets)

    # Shuffle so classes are interleaved.
    order = rng.permutation(len(labels))
    return times, temps[order], labels[order], onsets[order]


if __name__ == "__main__":
    times, temps, labels, onsets = make_dataset(n_per_class=3, seed=1)
    print("dataset:", temps.shape, "labels:", labels)
    for i in range(len(labels)):
        kind = "runaway" if labels[i] == 1 else "normal "
        print(f"  {kind} | peak {temps[i].max():6.1f} C | "
              f"onset {onsets[i] if labels[i] == 1 else float('nan'):.1f} s")
