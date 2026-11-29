"""Render synchronized MuJoCo replays into a portfolio video."""

import argparse
import json
from pathlib import Path
import subprocess

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from panda import ROOT, TORQUE, WAYPOINTS, make_model

WIDTH, HEIGHT = 1280, 720
VIEW_W, VIEW_H = 586, 330
FPS = 30
BG, PANEL = "#0b141d", "#122331"
WHITE, MUTED, MINT = "#ecf4fa", "#a4b9c9", "#68e2c4"
BLUE, AMBER = "#76a6f5", "#ffc17d"


def font(size, bold=False, mono=False):
    name = "DejaVuSansMono" if mono else "DejaVuSans"
    return ImageFont.truetype(name + ("-Bold" if bold else "") + ".ttf", size)


TITLE = font(38, bold=True)
HEADING = font(21, bold=True)
BODY = font(16)
SMALL = font(14)
MONO = font(17, mono=True)


def stage():
    canvas = Image.new("RGB", (WIDTH, HEIGHT), BG)
    return canvas, ImageDraw.Draw(canvas)


def draw_header(draw, subtitle, badge):
    draw.text((38, 22), "ArcTempo", font=TITLE, fill=WHITE)
    draw.text((40, 76), subtitle, font=BODY, fill=MUTED)
    draw.text((1242, 36), badge, font=MONO, fill=MINT, anchor="ra")
    draw.line((40, 108, 1240, 108), fill="#304456")


def panel(canvas, draw, x, image, label, accent, clock, duration, effort):
    draw.rounded_rectangle((x, 126, x + 602, 674), radius=12, fill=PANEL)
    draw.text((x + 16, 139), label, font=HEADING, fill=WHITE)
    draw.text((x + 584, 143), f"{duration:.2f} s planned", font=MONO, fill=accent, anchor="ra")
    canvas.paste(Image.fromarray(image), (x + 8, 177))
    # Each bar uses the same applied torque limit and joint order for both arms.
    draw.text((x + 16, 523), "APPLIED TORQUE  /  JOINT LIMIT", font=SMALL, fill=MUTED)
    for i, ratio in enumerate(effort):
        left = x + 16 + i * 82
        draw.text((left, 551), f"J{i + 1}", font=SMALL, fill=MUTED)
        draw.rounded_rectangle((left, 575, left + 65, 584), radius=4, fill="#304456")
        end = left + round(65 * min(1, ratio))
        if end > left:
            draw.rounded_rectangle((left, 575, end, 584), radius=4, fill=AMBER if ratio >= .95 else accent)
    draw.text((x + 16, 615), f"{min(clock, duration):.2f} s", font=MONO, fill=WHITE)
    draw.text((x + 584, 615), "TARGET REACHED" if clock >= duration else "IN MOTION",
              font=MONO, fill=accent, anchor="ra")
    draw.line((x + 16, 650, x + 584, 650), fill="#304456", width=3)
    stop = x + 16 + int(568 * min(clock / duration, 1))
    draw.line((x + 16, 650, stop, 650), fill=accent, width=3)


def load_trace(folder, name, mass):
    with np.load(folder / f"{name}-{mass:g}kg.npz") as data:
        return {key: data[key] for key in ("duration", "times", "position", "applied")}


def compare_frames(folder, mass, poster):
    model = make_model(mass)
    data = mj.MjData(model)
    camera = mj.MjvCamera()
    camera.lookat[:] = [0.23, 0.03, 0.22]
    camera.distance, camera.elevation, camera.azimuth = 1.85, -17, 160
    traces = [load_trace(folder, method, mass) for method in ("quintic", "arctempo")]
    longest = float(traces[0]["duration"])
    with mj.Renderer(model, height=VIEW_H, width=VIEW_W) as renderer:
        for frame in range(round((longest * 2 + 1.4) * FPS)):
            clock = max((frame / FPS - 0.7) / 2, 0.0)
            canvas, draw = stage()
            draw_header(draw, "Panda arm / same path, payload and joint limits", f"{mass:g} kg PAYLOAD")
            for i, (label, accent, trace) in enumerate(zip(("Fixed quintic", "ArcTempo"), (BLUE, MINT), traces)):
                index = min(trace["times"].searchsorted(clock), len(trace["times"]) - 1)
                data.qpos[:] = trace["position"][index]
                mj.mj_forward(model, data)
                renderer.update_scene(data, camera)
                panel(canvas, draw, 32 + 614 * i, renderer.render(), label, accent,
                      clock, float(trace["duration"]), abs(trace["applied"][index]) / TORQUE)
            draw.text((40, 690), "MuJoCo closed-loop replay   /   0.5x playback", font=SMALL, fill=MUTED)
            if poster is not None and frame == round((0.7 + 2 * 2.25) * FPS):
                canvas.save(poster)
            yield canvas


def overload_frame(case):
    static = case["static_hold"]
    model = make_model(case["mass_kg"])
    data = mj.MjData(model)
    data.qpos[:] = WAYPOINTS[-1]
    mj.mj_forward(model, data)
    camera = mj.MjvCamera()
    camera.lookat[:] = [0.25, 0.20, 0.23]
    camera.distance, camera.elevation, camera.azimuth = 1.8, -15, 65
    canvas, draw = stage()
    draw_header(draw, "Rest-to-rest feasibility check", f"{case['mass_kg']:g} kg PAYLOAD")
    with mj.Renderer(model, height=405, width=720) as renderer:
        renderer.update_scene(data, camera)
        canvas.paste(Image.fromarray(renderer.render()), (36, 156))
    draw.text((790, 193), "Target hold infeasible", font=HEADING, fill=AMBER)
    draw.text((790, 245), f"Joint {static['joint']} gravity load", font=BODY, fill=MUTED)
    draw.text((790, 275), f"{static['required_nm']:.2f} Nm required", font=TITLE, fill=WHITE)
    draw.text((790, 344), f"{case['physical_limit_nm']:.0f} Nm actuator limit", font=HEADING, fill=AMBER)
    draw.text((790, 416), "Slowing down cannot reduce gravity torque", font=BODY, fill=MUTED)
    draw.text((790, 456), "Trajectory rejected before execution", font=BODY, fill=MINT)
    draw.text((40, 690), "Static model pose at the requested destination", font=SMALL, fill=MUTED)
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "build/benchmark")
    parser.add_argument("--out", type=Path, default=ROOT / "docs/media")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    case = json.loads((args.input / "results.json").read_text())["overload"]
    command = [
        "ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
        "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(FPS), "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-movflags", "+faststart",
        str(args.out / "arctempo.mp4"),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as ffmpeg:
        for mass in (3.0, 7.0):
            poster = args.out / "preview.png" if mass == 7.0 else None
            for frame in compare_frames(args.input, mass, poster):
                ffmpeg.stdin.write(frame.tobytes())
        last = overload_frame(case).tobytes()
        for _ in range(FPS * 4):
            ffmpeg.stdin.write(last)
        ffmpeg.stdin.close()
        if ffmpeg.wait():
            raise RuntimeError("ffmpeg failed to write the demo")


if __name__ == "__main__":
    main()
