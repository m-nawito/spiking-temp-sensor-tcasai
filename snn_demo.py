"""
End-to-end demo: event-driven thermal-runaway detection with a spiking network.

This ties the whole story together. A battery temperature trace is turned into a
sparse population spike train by the validated sensor encoder, and a small
spiking neural network (SNN, built in snnTorch) classifies it as normal warming
or runaway onset. We then measure the thing the paper is really about: how many
events the event-driven front end processes per decision, versus how many samples
a conventional fixed-rate (Nyquist) system would have to process for the same
observation -- the quantified sparsity advantage.

Outputs:
  - test-set accuracy
  - median detection latency after runaway onset
  - events per decision (event-driven) vs samples per decision (clocked baseline)
  - figures: example traces + spike rasters, and the sparsity comparison
"""

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate

from battery_traces import make_dataset, WINDOW_S, DT_S
from population_encoder import encode_population, spikes_to_bins

# ----------------------------- configuration --------------------------------
N_PER_CLASS = 200
N_PIXELS = 12
SAMPLES_PER_BIN = 20          # 20 * 0.05 s = 1.0 s SNN time step
HIDDEN = 24
EPOCHS = 40
BATCH = 32
SEED = 1

# Conventional baseline: a clocked sensor + classifier that samples at a fixed
# rate across the whole window and computes once per sample.
BASELINE_RATE_HZ = 10.0

torch.manual_seed(SEED)
np.random.seed(SEED)
DEVICE = "cpu"


# ----------------------------- the SNN model --------------------------------
class RunawaySNN(nn.Module):
    """Two-layer leaky integrate-and-fire classifier.

    Input is the per-time-step population spike vector. The network integrates
    incoming events over time; a fast burst of events (runaway) drives the
    'runaway' output neuron to fire more than the 'normal' one.
    """

    def __init__(self, n_in, n_hidden, n_out, beta=0.9):
        super().__init__()
        spike_grad = surrogate.fast_sigmoid()
        self.fc1 = nn.Linear(n_in, n_hidden)
        self.lif1 = snn.Leaky(beta=beta, spike_grad=spike_grad)
        self.fc2 = nn.Linear(n_hidden, n_out)
        self.lif2 = snn.Leaky(beta=beta, spike_grad=spike_grad)

    def forward(self, x):
        """x : [n_steps, batch, n_in]. Returns summed output spikes per class
        and the running output-spike record (for latency analysis)."""
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()
        n_steps = x.shape[0]
        out_sum = 0
        out_record = []
        hidden_spike_count = 0
        for step in range(n_steps):
            cur1 = self.fc1(x[step])
            spk1, mem1 = self.lif1(cur1, mem1)
            cur2 = self.fc2(spk1)
            spk2, mem2 = self.lif2(cur2, mem2)
            out_sum = out_sum + spk2
            out_record.append(spk2)
            hidden_spike_count = hidden_spike_count + spk1.sum()
        return out_sum, torch.stack(out_record), hidden_spike_count


# ----------------------------- data preparation -----------------------------
def build_encoded_dataset():
    """Generate traces, encode to binned population spikes, return tensors."""
    times, temps, labels, onsets = make_dataset(N_PER_CLASS, seed=SEED)

    encoded = []
    event_counts = []
    for trace in temps:
        spikes = encode_population(trace, n_pixels=N_PIXELS)      # [T, P]
        event_counts.append(spikes.sum())
        binned = spikes_to_bins(spikes, SAMPLES_PER_BIN)         # [bins, P]
        encoded.append(binned)

    encoded = np.stack(encoded)                                  # [N, bins, P]
    # snnTorch wants time first: [steps, N, P].
    x = torch.tensor(encoded, dtype=torch.float32).permute(1, 0, 2)
    y = torch.tensor(labels, dtype=torch.long)
    return x, y, np.array(event_counts), onsets, times


def main():
    x, y, event_counts, onsets, times = build_encoded_dataset()
    n_steps, n_samples, n_pix = x.shape
    bin_seconds = SAMPLES_PER_BIN * DT_S
    print(f"encoded dataset: {n_samples} traces, {n_steps} SNN steps "
          f"({bin_seconds:.1f}s each), {n_pix} pixels")

    # Train/test split.
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(n_samples)
    n_train = int(0.75 * n_samples)
    tr, te = perm[:n_train], perm[n_train:]
    x_tr, y_tr = x[:, tr, :], y[tr]
    x_te, y_te = x[:, te, :], y[te]

    model = RunawaySNN(n_pix, HIDDEN, 2).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    loss_fn = nn.CrossEntropyLoss()

    # ----------------------------- training ---------------------------------
    for epoch in range(EPOCHS):
        model.train()
        order = torch.randperm(n_train)
        epoch_loss = 0.0
        for start in range(0, n_train, BATCH):
            idx = order[start:start + BATCH]
            xb = x_tr[:, idx, :]
            yb = y_tr[idx]
            out_sum, _, _ = model(xb)
            loss = loss_fn(out_sum, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        if (epoch + 1) % 10 == 0:
            print(f"  epoch {epoch+1:2d} | loss {epoch_loss:.3f}")

    # ----------------------------- evaluation -------------------------------
    model.eval()
    with torch.no_grad():
        out_sum, out_record, hidden_spikes = model(x_te)
        pred = out_sum.argmax(dim=1)
        acc = (pred == y_te).float().mean().item()

    print(f"\ntest accuracy: {acc*100:.1f}%  ({len(y_te)} test traces)")

    # ----------------------- detection latency ------------------------------
    # Alarm = first SNN step where cumulative runaway-class spikes lead normal.
    with torch.no_grad():
        cum = torch.cumsum(out_record, dim=0)          # [steps, batch, 2]
        lead = cum[:, :, 1] - cum[:, :, 0]             # runaway minus normal
    onsets_te = onsets[te]
    latencies = []
    for j in range(len(y_te)):
        if y_te[j].item() != 1:
            continue
        alarm_steps = torch.where(lead[:, j] > 0)[0]
        if len(alarm_steps) == 0:
            continue
        alarm_time = alarm_steps[0].item() * bin_seconds
        onset_time = onsets_te[j]
        if not np.isnan(onset_time) and alarm_time >= onset_time:
            latencies.append(alarm_time - onset_time)
    median_latency = float(np.median(latencies)) if latencies else float("nan")
    print(f"median detection latency after onset: {median_latency:.1f} s "
          f"({len(latencies)} runaway traces detected)")

    # ----------------------- sparsity advantage -----------------------------
    mean_events = float(event_counts[te].mean())
    # Clocked Nyquist baseline: fixed-rate samples over the same window.
    baseline_samples = BASELINE_RATE_HZ * WINDOW_S
    ratio = baseline_samples / mean_events
    print("\n--- event-driven sparsity advantage ---")
    print(f"event-driven front end : {mean_events:.1f} events per decision (mean)")
    print(f"clocked baseline       : {baseline_samples:.0f} samples per decision "
          f"({BASELINE_RATE_HZ:.0f} Hz x {WINDOW_S:.0f} s)")
    print(f"reduction              : {ratio:.0f}x fewer inputs processed")
    print(f"SNN hidden-layer activity (test batch): "
          f"{hidden_spikes.item():.0f} spikes total")

    make_figures(times, model)
    make_sparsity_figure(mean_events)
    return acc, median_latency, mean_events, baseline_samples, ratio


def make_sparsity_figure(mean_events):
    """Show inputs-per-decision: event-driven vs clocked baselines at several
    sampling rates, so the advantage is transparent across assumptions."""
    rates = np.array([1.0, 2.0, 5.0, 10.0, 20.0, 50.0])
    baseline = rates * WINDOW_S

    print("\n--- sparsity vs baseline sampling rate ---")
    for r, b in zip(rates, baseline):
        print(f"  {r:5.0f} Hz baseline : {b:6.0f} samples -> "
              f"{b/mean_events:6.0f}x")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar([f"{r:.0f} Hz" for r in rates], baseline, color="#bbbbbb",
           label="clocked baseline (samples)")
    ax.axhline(mean_events, color="#d62728", linewidth=2,
               label=f"event-driven ({mean_events:.0f} events)")
    ax.set_yscale("log")
    ax.set_ylabel("inputs processed per decision (log scale)")
    ax.set_xlabel("conventional fixed sampling rate")
    ax.set_title("Event-driven vs clocked input activity per decision")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig("sparsity_advantage.png", dpi=150)
    print("Saved sparsity_advantage.png")


def make_figures(times, model):
    """Example traces + spike rasters, and the sparsity comparison bar."""
    # Fresh, clearly-separated examples for illustration.
    _, temps, labels, onsets = make_dataset(n_per_class=1, seed=7)
    fig, axes = plt.subplots(2, 2, figsize=(11, 6))

    for col, want_label in enumerate([0, 1]):
        i = int(np.where(labels == want_label)[0][0])
        spikes = encode_population(temps[i], n_pixels=N_PIXELS)
        kind = "Runaway onset" if want_label == 1 else "Normal warming"

        ax_t = axes[0, col]
        ax_t.plot(times, temps[i], color="#d62728" if want_label else "#1f77b4")
        if want_label == 1 and onsets[i] is not None and not np.isnan(onsets[i]):
            ax_t.axvline(onsets[i], color="gray", linestyle="--", linewidth=1,
                         label="onset")
            ax_t.legend(fontsize=8)
        ax_t.set_title(kind, fontsize=11)
        ax_t.set_ylabel("temperature (C)")
        ax_t.grid(True, alpha=0.3)

        ax_r = axes[1, col]
        for p in range(N_PIXELS):
            ev = np.where(spikes[:, p] > 0)[0]
            ax_r.scatter(times[ev], np.full(len(ev), p), s=18, marker="|",
                         color="#d62728" if want_label else "#1f77b4")
        ax_r.set_ylabel("pixel (set-point)")
        ax_r.set_xlabel("time (s)")
        ax_r.set_ylim(-1, N_PIXELS)
        ax_r.set_title(f"events: {int(spikes.sum())}", fontsize=9)
        ax_r.grid(True, alpha=0.3)

    fig.suptitle("Temperature traces and their event encoding", fontsize=12)
    fig.tight_layout()
    fig.savefig("snn_traces_raster.png", dpi=150)
    print("\nSaved snn_traces_raster.png")


if __name__ == "__main__":
    main()
