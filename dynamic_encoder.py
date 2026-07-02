"""
Dynamic spike encoder for the tunable temperature sensor.

Package A gave us the steady-state map temperature -> V_PTAT (in ptat_sensor.py).
This file adds the second half of the circuit: the tunable Schmitt trigger that
turns the slowly-varying V_PTAT into a clean digital output and, from that, an
event (spike) stream.

How the circuit behaves
-----------------------
As temperature rises and falls, V_PTAT slides up and down across the mid-rail
reference (VDD/2). A plain comparator at VDD/2 would chatter on noise every time
the signal grazes the threshold. The Schmitt trigger avoids this with hysteresis:
it uses two thresholds, a high one and a low one. The output switches HIGH only
when V_PTAT climbs past the high threshold, and switches LOW again only when
V_PTAT drops below the low threshold. The gap between the two thresholds is the
hysteresis window (set by Vshift / the VLctr-VHctr control in the paper; the
practical value used for Fig. 9 is about 6 mV).

What is a "spike" here
----------------------
Each time the digital output changes state it marks a temperature-threshold
crossing -- an event. These transitions are the spikes the downstream spiking
network consumes. We report both the digital level over time (matches the
measured VOUT) and the list of event times.

Glitch handling
---------------
The Cadence traces contain narrow numerical glitch ticks at the VDD/2 crossing
that are simulation artifacts, not real switching. Two things suppress them here:
the hysteresis window itself (a glitch smaller than the window cannot flip the
output), and an optional minimum-dwell filter that discards any pulse shorter
than a set duration.
"""

import numpy as np

from ptat_sensor import ptat_voltage, VMID, VDD, PTAT_SLOPE

# Calibration extracted from real Cadence data in Package A:
#   center temperature (deg C) = CAL_SLOPE * Vshift(mV) + CAL_OFFSET
# "center temperature" is the temperature at which V_PTAT sits at VDD/2.
CAL_SLOPE = -0.823
CAL_OFFSET = 126.39

# Default Schmitt hysteresis window (full width, in volts). 6 mV per Fig. 9.
DEFAULT_HYSTERESIS_V = 6e-3


def center_temp_from_vshift(vshift_mv):
    """Temperature (deg C) where V_PTAT = VDD/2 for a given Vshift in mV."""
    return CAL_SLOPE * vshift_mv + CAL_OFFSET


def ptat_from_vshift(temperature_c, vshift_mv, slope=PTAT_SLOPE):
    """V_PTAT for a temperature, addressed directly by the Vshift control."""
    center = center_temp_from_vshift(vshift_mv)
    return ptat_voltage(temperature_c, center, slope=slope)


def schmitt_trigger(v_ptat, hysteresis_v=DEFAULT_HYSTERESIS_V,
                    reference_v=VMID, start_high=False):
    """Run a Schmitt trigger over a V_PTAT time series.

    v_ptat       : array of input voltages (volts), one per time sample
    hysteresis_v : full width of the hysteresis window (volts)
    reference_v  : center of the window (the VDD/2 reference)
    start_high   : initial output state before the first crossing

    Returns the digital output as a 0/1 array the same length as v_ptat.
    HIGH means V_PTAT is currently above the set-point (a hot reading).
    """
    high_threshold = reference_v + hysteresis_v / 2.0
    low_threshold = reference_v - hysteresis_v / 2.0

    output = np.zeros(len(v_ptat), dtype=int)
    state = 1 if start_high else 0
    for i, v in enumerate(v_ptat):
        if state == 0 and v > high_threshold:
            state = 1            # crossed upward -> switch HIGH
        elif state == 1 and v < low_threshold:
            state = 0            # crossed downward -> switch LOW
        output[i] = state
    return output


def find_events(times, digital_output, min_dwell_s=0.0):
    """Find transition (spike) times from a digital output series.

    times          : array of time stamps (s)
    digital_output : 0/1 array from schmitt_trigger
    min_dwell_s    : drop any state that lasts shorter than this (glitch filter);
                     0 disables the filter.

    Returns (event_times, event_edges) where event_edges is +1 for a rising
    (LOW->HIGH) transition and -1 for a falling (HIGH->LOW) transition.
    """
    changes = np.where(np.diff(digital_output) != 0)[0] + 1
    event_times = times[changes]
    event_edges = np.where(digital_output[changes] == 1, 1, -1)

    if min_dwell_s > 0 and len(event_times) > 1:
        keep_times, keep_edges = [], []
        for k in range(len(event_times)):
            # time until the next transition (last event runs to the end)
            if k < len(event_times) - 1:
                dwell = event_times[k + 1] - event_times[k]
            else:
                dwell = times[-1] - event_times[k]
            if dwell >= min_dwell_s:
                keep_times.append(event_times[k])
                keep_edges.append(event_edges[k])
        event_times = np.array(keep_times)
        event_edges = np.array(keep_edges)

    return event_times, event_edges


def encode(times, temperature_c, vshift_mv,
           hysteresis_v=DEFAULT_HYSTERESIS_V, min_dwell_s=0.0):
    """Full temperature-to-spike encoding for one Vshift setting.

    Returns a dictionary with the intermediate V_PTAT, the digital output, and
    the event (spike) times/edges -- everything needed to validate or plot.
    """
    v_ptat = ptat_from_vshift(temperature_c, vshift_mv)
    digital = schmitt_trigger(v_ptat, hysteresis_v=hysteresis_v)
    event_times, event_edges = find_events(times, digital, min_dwell_s=min_dwell_s)
    return {
        "times": times,
        "v_ptat": v_ptat,
        "digital": digital,
        "event_times": event_times,
        "event_edges": event_edges,
    }


if __name__ == "__main__":
    # Quick self-check on a synthetic 0->80->0 C triangle over 4 ms.
    t = np.linspace(0, 4e-3, 2000)
    temp = 80 * (1 - np.abs(1 - t / 2e-3))  # triangle peaking at 80 C at 2 ms
    for vshift in (60, 90, 120, 150):
        out = encode(t, temp, vshift)
        ev = out["event_times"] * 1e3
        print(f"Vshift {vshift:3d} mV | center "
              f"{center_temp_from_vshift(vshift):5.1f} C | "
              f"events (ms): {np.round(ev, 3)}")
