"""Two fixed-camera DIRECT runs, aligned by simulation tick, in real time."""
import json
from pathlib import Path

import pybullet as p
from PIL import Image, ImageDraw, ImageFont

from examples.benchmark import GAIT, WIDE_CAP, episode

WIDTH, HEIGHT = 392, 324
START = 110  # 5.5 s, before the pulses
STRIDE = 2
INK = "#112942"
MINT = "#64e0c9"
CORAL = "#ff957a"


def record(cap):
    frames = {}
    view = p.computeViewMatrixFromYawPitchRoll([0.16, 0, 0.63], 2.5, 26, -9, 0, 2)
    projection = p.computeProjectionMatrixFOV(37, WIDTH / HEIGHT, 0.02, 10)

    def capture(env, dx, info):
        tick = env.step_count
        if tick < START or (tick - START) % STRIDE:
            return
        pixels = p.getCameraImage(WIDTH, HEIGHT, view, projection, shadow=1,
                                  renderer=p.ER_TINY_RENDERER,
                                  physicsClientId=env.episode.client_id)[2]
        frames[tick] = (Image.fromarray(pixels).convert("RGB"), dx, info)

    result = episode(15, True, cap, capture)
    return frames, result


def draw(tick, pair, results):
    frame = Image.new("RGB", (2 * WIDTH + 2, HEIGHT + 103), INK)
    pen = ImageDraw.Draw(frame)
    title = ImageFont.load_default(size=19)
    small = ImageFont.load_default(size=16)
    pen.text((16, 10), "15 mm/s   /   Lateral pulse test", font=title, fill="white")
    pen.text((2 * WIDTH - 14, 10), f"{tick * GAIT.control_dt:.1f} s", font=title,
             fill="white", anchor="ra")
    for i, (image, dx, info) in enumerate(pair):
        x = i * (WIDTH + 2)
        accent = MINT if i == 0 else CORAL
        label = "Default" if i == 0 else "Wider cap"
        statuses = {"running": "", "fall_detected": "FALL", "max_steps_reached": "LIMIT"}
        status = statuses[info["terminated_reason"]]
        if info["disturbance_applied"]:
            status = "PULSE"
        pen.text((x + 16, 39), f"{label}   /   {results[i]['cap_mm']:g} mm", font=title, fill=accent)
        pen.text((x + WIDTH - 14, 39), status, font=title, fill=accent, anchor="ra")
        frame.paste(image, (x, 68))
        text = f"X  {dx:+.1f} mm      Roll  {info['roll_deg']:+.1f}°      Pitch  {info['pitch_deg']:+.1f}°"
        pen.text((x + 14, HEIGHT + 76), text, font=small, fill="white")
    return frame


def main():
    left, baseline = record(None)
    right, wider = record(WIDE_CAP)
    ticks = sorted(left.keys() & right.keys())
    results = [baseline, wider]
    if not ticks or ticks[-1] != min(r["cycles"] for r in results):
        raise RuntimeError("Check start time and stride against the termination tick")
    frames = [draw(t, (left[t], right[t]), results) for t in ticks]
    out = Path("outputs")
    out.mkdir(exist_ok=True)
    delay = round(1000 * GAIT.control_dt * STRIDE)
    frames[0].save(out / "comparison.gif", save_all=True, append_images=frames[1:],
                   duration=[delay] * (len(frames) - 1) + [1200], loop=0)
    (out / "replay.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))
    print(f"{len(ticks)} frames, ticks {ticks[0]} to {ticks[-1]}, {delay} ms + terminal hold")


if __name__ == "__main__":
    main()
