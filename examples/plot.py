"""Render the recorded teacher trajectory with the optional plotting dependency."""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


def plot(directory: Path):
    t, x, height, roll, pitch = np.loadtxt(directory / "teacher.csv", delimiter=",",
                                         skiprows=1, unpack=True)
    mpl.rcParams.update({"svg.hashsalt": "gait", "svg.fonttype": "none",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#91a5b6", "text.color": "#142f49"})
    fig, axes = plt.subplots(3, 1, figsize=(10, 5.3), sharex=True, layout="constrained")
    fig.suptitle("Flat ground   /   Preview + IK teacher", weight="bold", fontsize=16)
    axes[0].plot(t, x * 1000, color="#007f79")
    axes[1].plot(t, height * 1000, color="#334e99")
    axes[2].plot(t, roll, label="Roll", color="#007f79")
    axes[2].plot(t, pitch, label="Pitch", color="#ba5017")
    axes[2].legend(ncol=2, loc="upper left", frameon=False)
    for ax, label in zip(axes, ["Forward (mm)", "Height (mm)", "Angle (deg)"]):
        ax.set_ylabel(label)
        ax.set_xlim(0, t[-1])
        ax.grid(alpha=0.22)
    axes[2].set_xlabel("Simulation time after settling (s)")
    fig.savefig(directory / "teacher.svg", metadata={"Date": None})
    plt.close(fig)
    path = directory / "teacher.svg"
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("".join(line.rstrip() + "\n" for line in lines), encoding="utf-8")


if __name__ == "__main__":
    plot(Path("outputs/smoke"))
