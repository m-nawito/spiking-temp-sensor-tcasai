"""
Behavioral model of the tunable PTAT temperature sensor.

This reproduces the steady-state (DC) behavior of the proportional-to-absolute-
temperature (PTAT) sensor: given a temperature, it returns the sensor's output
voltage V_PTAT.

The output rises linearly with temperature. In the circuit, a control voltage
(Vshift) slides this line left or right without changing its slope, setting the
temperature at which the output sits at VDD/2. Here we describe that line by its
"center temperature" -- the temperature where V_PTAT equals VDD/2.
"""

import numpy as np
import matplotlib.pyplot as plt

# --- Circuit constants -------------------------------------------------------
VDD = 1.0            # supply voltage, volts
VMID = VDD / 2.0     # mid-rail reference (VDD/2), volts
PTAT_SLOPE = 1.12e-3  # sensor sensitivity, volts per degree Celsius


def ptat_voltage(temperature_c, center_temp_c, slope=PTAT_SLOPE):
    """Output voltage of the PTAT sensor.

    temperature_c : temperature in degrees Celsius (a number or an array)
    center_temp_c : temperature at which the output equals VDD/2
    slope         : output change per degree Celsius (volts/C)

    Returns the output voltage V_PTAT in volts.
    """
    return VMID + slope * (temperature_c - center_temp_c)


def plot_characteristic_curves():
    """Plot a family of output curves at several center temperatures.

    This mirrors the DC sweep in the paper (Fig. 4): the line keeps the same
    slope and shifts sideways as the center temperature changes.
    """
    temperature_c = np.linspace(-10, 110, 500)
    center_temps = [10, 20, 30, 40, 50, 60, 70]

    plt.figure(figsize=(8, 5))
    for center in center_temps:
        v_out_mv = ptat_voltage(temperature_c, center) * 1e3
        plt.plot(temperature_c, v_out_mv, label=f"center = {center} C")

    plt.axhline(VMID * 1e3, color="black", linestyle="--", linewidth=1)
    plt.text(-8, VMID * 1e3 + 4, "VDD/2 = 500 mV", fontsize=9)

    plt.xlabel("Temperature (C)")
    plt.ylabel("V_PTAT (mV)")
    plt.title("PTAT sensor output vs temperature")
    plt.legend(loc="lower right", fontsize=8)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("ptat_static.png", dpi=150)


if __name__ == "__main__":
    plot_characteristic_curves()
    print("Slope used:", PTAT_SLOPE * 1e3, "mV/C")
    print("Output at center temperature:", ptat_voltage(40, 40) * 1e3, "mV")
    print("Output 10 C above center:", ptat_voltage(50, 40) * 1e3, "mV")
