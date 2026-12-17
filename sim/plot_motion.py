"""Plot the published tracking and obstacle results."""
import json

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import CubicSpline

from obstacles import Scene
from panda import ROOT

ink, teal, rust = "#19334d", "#007e77", "#bd4f2a"
plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.labelcolor": ink,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#acbcc9", "xtick.color": ink, "ytick.color": ink})
data = ROOT / "docs/results"
study = json.loads((data / "tracking.json").read_text())["summary"]["evaluation"]
motion = json.loads((data / "obstacles.json").read_text())
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained",
                                gridspec_kw=dict(wspace=0.08))
names = ["midpoint", "margin", "oracle", "calibrated", "combined"]
labels = ["Midpoint", "3% more time", "Exact mass", "Calibration", "Calibration + 3%"]
counts = [study[n]["acceleration_overruns"] for n in names]
bars = left.barh(labels, counts, color=[rust, rust, ink, teal, teal], height=0.6)
left.bar_label(bars, padding=5, color=ink)
left.invert_yaxis()
left.set(xlim=(0, 42), xlabel="Runs above the acceleration limit  /  42 executed")
left.set_title("A   |   Controller comparison", loc="left", weight="bold", pad=12)
scene = Scene()
q = np.array(motion["trials"][0]["shortcut"])
s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
curve = CubicSpline(s/s[-1], q, bc_type="natural")
for path, label, color, style in [
        (np.linspace(q[0], q[-1], 501), "Direct", rust, "--"),
        (curve(np.linspace(0, 1, 501)), "RRT-Connect + spline", teal, "-")]:
    xyz = np.array([scene.fk(p)[0] for p in path])
    right.plot(xyz[:,1], xyz[:,2], style, color=color, lw=2.5, label=label)
right.scatter(xyz[[0,-1],1], xyz[[0,-1],2], c=ink, zorder=5)
_, y, z = motion["box"]
_, w, h = motion["half_extents"]
right.fill_between([y-w,y+w], z-h, z+h, color="#d5dfe7", label="Box projection")
right.set(xlabel="Payload y (m)", ylabel="Payload z (m)", ylim=(-0.36, max(0.46, xyz[:,2].max()+0.2)))
right.set_title("B   |   One simulated transfer, seed 0", loc="left", weight="bold", pad=12)
right.legend(frameon=False, loc="upper left", fontsize=9)
fig.savefig(ROOT / "docs/media/motion.png", dpi=160)
