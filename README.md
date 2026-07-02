# A Tunable ΔT-Triggered Spiking Temperature Sensor — Code and Data

Code and simulation data accompanying:

> M. Nawito, "A Tunable ΔT-Triggered Spiking Temperature Sensor and Its
> System-Level Demonstration for Event-Driven Thermal-Anomaly Detection,"
> *IEEE Transactions on Circuits and Systems for Artificial Intelligence*,
> special issue on ICM 2025.

Extended version of the ICM 2025 conference paper
(doi: [10.1109/ICM66518.2025.11322475](https://doi.org/10.1109/ICM66518.2025.11322475)).
The circuit itself is designed and simulated in Cadence® Virtuoso® (45 nm CMOS);
this repository contains the behavioral model, the system-level demonstration,
and the Cadence simulation exports used for calibration and validation.

## Dependencies

Python 3 with:

```
pip install numpy matplotlib torch snntorch
```

`torch` and `snntorch` are needed only for the SNN demonstration
(`snn_demo.py`, Figs. 14–15); everything else runs with numpy + matplotlib.

## File map

### Behavioral model and validation — Section V of the paper

| File | Role |
|---|---|
| `ptat_sensor.py` | Behavioral model of the tunable PTAT front end (Sec. V-A) |
| `dynamic_encoder.py` | Schmitt-trigger spike encoder on top of the PTAT model; holds the static calibration constants of Eq. (8) (Sec. V-B) |
| `validate_static.py` | Static calibration against Cadence V_PTAT data, including the time-density despike of the adaptive-solver bursts (Sec. V-B) |
| `validate_dynamic.py` | Dynamic validation of spike-edge timing against Cadence V_OUT data, ±77 µs across four V_shift settings (Sec. V-C) |

### System-level demonstration — Section VI of the paper

| File | Role |
|---|---|
| `population_encoder.py` | Population set-point event encoding — the reference implementation of **Algorithm 1** (Sec. VI-A) |
| `battery_traces.py` | Synthetic battery temperature dataset generator, normal vs. thermal-runaway traces (Sec. VI-B) |
| `snn_demo.py` | Two-layer LIF SNN (snnTorch) training and evaluation; reports accuracy, detection latency, and event sparsity (Secs. VI-C–VI-E) |
| `make_fig11.py` | System-level pipeline block diagram |

### Cadence simulation data

| File | Contents |
|---|---|
| `temp_traingular_function_250Hz.txt` | Triangular temperature stimulus (time, °C) of the 250 Hz run |
| `icm_2025_fig9_250hz_vptat.csv` | V_PTAT vs. time for four V_shift settings (60/90/120/150 mV) |
| `icm_2025_fig9_250hz_vout.csv` | Schmitt-trigger V_OUT vs. time for the same four settings |

## Reproducing the figures

One command per figure; all outputs are written to the repository root with
relative paths.

| Figure | Command | Output |
|---|---|---|
| Fig. 11 — system pipeline diagram | `python make_fig11.py` | `fig11_system_pipeline.pdf/.png` |
| Fig. 12 — static validation, model vs. Cadence | `python validate_static.py` | `ptat_validation.pdf/.png` |
| Fig. 13 — dynamic spike-edge validation | `python validate_dynamic.py` | `dynamic_validation.png` |
| Fig. 14 — battery traces and event rasters | `python snn_demo.py` | `snn_traces_raster.png` |
| Fig. 15 — sparsity vs. fixed-rate baselines | `python snn_demo.py` | `sparsity_advantage.png` |

`snn_demo.py` also prints the headline numbers of Section VI: 100% test
accuracy, 18.2 s median detection latency, and 8 events per decision
(15× fewer inputs than a 1 Hz baseline, 150× fewer than 10 Hz).
`validate_static.py` prints the despiked per-setting fits (maximum
nonlinearity below 2.6 mV); `validate_dynamic.py` prints the per-edge
timing errors (maximum 77 µs).

## Notes

- Figs. 1–10 of the paper (schematics, transistor-level results, layout) come
  from the Cadence design database and are not reproducible from this
  repository.
- The despike in `validate_static.py` removes samples arriving less than 1 µs
  after their predecessor; these are dense bursts emitted by the Cadence
  adaptive solver near the V_DD/2 crossing, not measurement values.
- `population_encoder.py` is kept line-for-line in sync with Algorithm 1 as
  printed in the paper.
