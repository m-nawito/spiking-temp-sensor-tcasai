"""
Population encoder: a strip of virtual sensor pixels at staggered set-points.

A single threshold sensor only tells you "above or below one temperature." To
encode a whole temperature trajectory as events, we use a population of the same
sensor, each pixel tuned (via its Vshift) to a different set-point spread across
the operating band. As the temperature rises, it trips the pixels one after
another; the *rate* at which pixels trip encodes how fast the temperature is
climbing. Slow normal warming trips a few pixels gently; a runaway rips through
many pixels in quick succession -- a dense burst of events.

This is the event-driven front end: a pixel emits a spike only at the instant it
is crossed. Between crossings it is silent and (in real hardware) draws almost no
power. The output is a [n_timepoints, n_pixels] spike array suitable for an SNN.
"""

import numpy as np

from dynamic_encoder import (center_temp_from_vshift, ptat_from_vshift,
                             VMID, DEFAULT_HYSTERESIS_V)

# Temperature band the pixel set-points cover (deg C).
# Kept inside the Vshift range validated in Package A (60-150 mV -> ~3-77 C),
# so every pixel's set-point uses a calibration point we trust. Runaway is still
# caught cleanly by how fast these in-band set-points are crossed.
BAND_LOW_C = 34.0
BAND_HIGH_C = 76.0


def setpoint_temperatures(n_pixels):
    """Evenly spaced pixel set-point temperatures across the band."""
    return np.linspace(BAND_LOW_C, BAND_HIGH_C, n_pixels)


def setpoints_to_vshift(setpoint_temps_c):
    """Invert the Package-A calibration to get the Vshift for each set-point.

    Calibration: center_temp = CAL_SLOPE * Vshift + CAL_OFFSET, so
                 Vshift = (center_temp - CAL_OFFSET) / CAL_SLOPE.
    """
    from dynamic_encoder import CAL_SLOPE, CAL_OFFSET
    return (setpoint_temps_c - CAL_OFFSET) / CAL_SLOPE


def encode_population(temperature_c, n_pixels=12,
                      hysteresis_v=DEFAULT_HYSTERESIS_V):
    """Turn one temperature trace into a multi-channel spike array.

    temperature_c : 1-D array of temperature over time (deg C)
    n_pixels      : number of staggered set-points (channels)

    Returns spikes : array [n_timepoints, n_pixels] of 0/1, where a 1 marks the
    instant the temperature crossed that pixel's set-point going upward.
    """
    setpoints = setpoint_temperatures(n_pixels)
    spikes = np.zeros((len(temperature_c), n_pixels), dtype=np.float32)

    half = hysteresis_v / 2.0
    for p, set_c in enumerate(setpoints):
        # V_PTAT for this trace as seen by a pixel centered at set_c.
        # Equivalent to comparing temperature directly against the set-point
        # with a small hysteresis expressed in temperature units.
        hyst_c = half / 1.12e-3            # convert mV window to deg C
        state = 0
        for i, temp in enumerate(temperature_c):
            if state == 0 and temp > set_c + hyst_c:
                state = 1
                spikes[i, p] = 1.0        # upward crossing -> spike
            elif state == 1 and temp < set_c - hyst_c:
                state = 0                 # reset, no spike on the way down
    return spikes


def spikes_to_bins(spikes, samples_per_bin):
    """Down-sample a fine spike array into coarser time bins for the SNN.

    Summing spikes within each bin keeps event information while reducing the
    number of SNN time steps. Returns [n_bins, n_pixels].
    """
    n_time, n_pix = spikes.shape
    n_bins = n_time // samples_per_bin
    trimmed = spikes[:n_bins * samples_per_bin]
    binned = trimmed.reshape(n_bins, samples_per_bin, n_pix).sum(axis=1)
    return binned.astype(np.float32)


if __name__ == "__main__":
    from battery_traces import make_dataset
    times, temps, labels, onsets = make_dataset(n_per_class=3, seed=1)
    setpoints = setpoint_temperatures(12)
    print("set-points (C):", np.round(setpoints, 1))
    print("matching Vshift (mV):", np.round(setpoints_to_vshift(setpoints), 1))
    for i in range(len(labels)):
        sp = encode_population(temps[i], n_pixels=12)
        kind = "runaway" if labels[i] == 1 else "normal "
        print(f"  {kind} | total events: {int(sp.sum()):3d} | "
              f"peak temp {temps[i].max():6.1f} C")
