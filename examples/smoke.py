"""Fixed, headless flat-ground regression. Run from the checkout root."""
import argparse
import csv
import io
import json
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from mpc_guided_drl.evaluate_residual_ppo import evaluate_zero_residual
from pure_mpc_baseline.config import create_default_config
from pure_mpc_baseline.test_mpc_walk import run_walk


def run(output: Path):
    steps, speed = 200, 0.01
    dt = create_default_config().gait.control_dt
    with redirect_stdout(io.StringIO()):
        teacher = run_walk(render=False, max_steps=steps, target_vx=speed)
    zero = evaluate_zero_residual(render=False, max_steps=steps, target_vx=speed)
    with Path(teacher.pop("csv_path")).open(newline="") as stream:
        rows = list(csv.DictReader(stream))

    # CSV states precede each action. Include the last post-action state too.
    x0 = float(rows[0]["base_x"])
    fields = ("base_height", "roll_deg", "pitch_deg")
    trace = [[float(r["sim_time"]), float(r["base_x"]) - x0,
              *(float(r[k]) for k in fields)] for r in rows]
    trace.append([teacher["survival_steps"] * dt, teacher["forward_distance"],
                  teacher["final_height"], teacher["final_roll_deg"], teacher["final_pitch_deg"]])
    if not np.isfinite(trace).all():
        raise ValueError("Non-finite teacher trajectory")

    report = {"max_steps": steps, "target_vx_m_s": speed, "control_dt_s": dt,
              "teacher": teacher, "zero_residual": zero}
    output.mkdir(parents=True, exist_ok=True)
    np.savetxt(output / "teacher.csv", trace, delimiter=",", fmt="%.9f",
               header="time_s,dx_m,height_m,roll_deg,pitch_deg", comments="")
    summary = json.dumps(report, indent=2, allow_nan=False)
    (output / "summary.json").write_text(summary + "\n", encoding="utf-8")
    print(summary)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs/smoke"))
    run(parser.parse_args().out)
