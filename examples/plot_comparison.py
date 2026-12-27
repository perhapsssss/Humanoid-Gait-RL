"""Plot complete trajectories for the paired pulse test shown in the GIF."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from examples.benchmark import GAIT, PULSES, WIDE_CAP, episode
from pure_mpc_baseline.config import create_default_config


def main():
    output = Path("outputs")
    output.mkdir(exist_ok=True)
    plt.rcParams.update({"svg.hashsalt": "pulse", "svg.fonttype": "none",
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax, angle) = plt.subplots(2, 1, sharex=True, figsize=(10, 5), layout="constrained")
    ax.set_title("15 mm/s command   /   Lateral pulses at 6.00–6.15 s", loc="left", weight="bold")
    ax.plot([0, 10], [0, 150], "--", color="#536377", label="Command")
    limit = create_default_config().safety.max_pitch_deg
    angle.axhline(limit, color="#536377", ls="--")
    angle.text(0.2, limit - 2.8, f"+{limit:g}° pitch limit", color="#536377")
    summaries = []
    for cap, color in [(None, "#007f79"), (WIDE_CAP, "#b54319")]:
        trace = []

        def observe(env, dx, info):
            trace.append((env.step_count * GAIT.control_dt, dx, info["pitch_deg"]))

        result = episode(15, True, cap, observe)
        summaries.append(result)
        t, x, pitch = np.asarray(trace).T
        label = f"{result['cap_mm']:g} mm cap"
        ax.plot(t, x, label=label, color=color)
        angle.plot(t, pitch, color=color)
        for panel, values in ((ax, x), (angle, pitch)):
            panel.scatter(t[-1], values[-1], color=color, s=24, zorder=5)

    for panel in (ax, angle):
        for tick in PULSES:
            panel.axvline(tick * GAIT.control_dt, color="#91a5b6", alpha=0.65, lw=1)
        panel.set_xlim(0, 10.1)
        panel.grid(alpha=0.18)
    ax.set_ylabel("Base displacement (mm)")
    ax.legend(loc="upper left", frameon=False, ncol=3)
    angle.set_ylabel("Base pitch (deg)")
    angle.set_xlabel("Simulation time after settling (s)")
    path = output / "pulse.svg"
    fig.savefig(path, metadata={"Date": None})
    plt.close(fig)
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("".join(line.rstrip() + "\n" for line in lines), encoding="utf-8")
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
