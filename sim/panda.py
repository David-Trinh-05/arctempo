"""Panda workcell and inverse-dynamics coefficients for a prescribed path."""

from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / ".vendor/menagerie/franka_emika_panda/panda_nohand.xml"
KNOTS = [0, 0.27, 0.54, 0.77, 1]
WAYPOINTS = [
    [-0.88, 0.95, 0.12, -1.95, -0.18, 2.66, 0.20],
    [-0.58, 0.45, 0.06, -2.08, -0.12, 2.50, 0.37],
    [-0.05, 0.28, -0.12, -2.10, 0.20, 2.37, 0.72],
    [0.65, 0.45, -0.12, -2.03, 0.22, 2.48, 1.04],
    [1.02, 0.82, -0.02, -1.92, 0.17, 2.72, 1.34],
]
VELOCITY = np.array([2.175] * 4 + [2.61] * 3)
ACCELERATION = np.array([8, 6, 8, 8, 10, 10, 10], dtype=float)
TORQUE = np.array([87] * 4 + [12] * 3, dtype=float)
# Reference margins leave room for sampled feedback and integration.
PLANNING_VELOCITY = 0.998 * VELOCITY
PLANNING_ACCELERATION = 0.98 * ACCELERATION
PLANNING_TORQUE = 0.96 * TORQUE
PATH_SPEED_CAP = 20.0
PAYLOADS = (0.5, 3.0, 7.0)
OVERLOAD = 8.5
PATH = CubicSpline(KNOTS, WAYPOINTS)


def model_xml(payload):
    if not MODEL.is_file():
        raise FileNotFoundError("Run sim/fetch_model.sh to fetch the pinned Panda model")
    root = ET.parse(MODEL).getroot()
    root.find("compiler").set("meshdir", str(MODEL.parent / "assets"))
    root.find("option").set("timestep", "0.001")
    root.find(".//default[@class='panda']/joint").set("damping", "0")
    root.remove(root.find("actuator"))
    root.remove(root.find("keyframe"))
    attachment = root.find(".//body[@name='attachment']")
    part = ET.SubElement(attachment, "body", name="payload", pos="0 0 0.10")
    ET.SubElement(
        part, "geom", name="workpiece", type="box", size="0.066 0.042 0.032",
        mass=str(payload), rgba="0.15 0.67 0.60 1", contype="0", conaffinity="0",
    )
    ET.SubElement(
        attachment, "geom", type="cylinder", size="0.033 0.035", pos="0 0 0.035",
        mass="0", rgba="0.30 0.34 0.42 1", contype="0", conaffinity="0",
    )
    world = root.find("worldbody")
    ET.SubElement(world, "light", pos="0 -2 4", dir="0 0 -1", diffuse="0.8 0.8 0.8")
    ET.SubElement(
        world, "geom", name="floor", type="plane", pos="0 0 -0.36", size="2 2 0.05",
        rgba="0.20 0.24 0.30 1", contype="0", conaffinity="0",
    )
    ET.SubElement(
        world, "geom", type="box", pos="0 0 -0.18", size="0.125 0.125 0.18",
        rgba="0.28 0.35 0.43 1", contype="0", conaffinity="0",
    )
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "headlight", ambient="0.35 0.36 0.38", diffuse="0.75 0.75 0.75")
    ET.SubElement(visual, "global", offwidth="1280", offheight="720")
    return root


def make_model(payload, path=PATH):
    if not np.isfinite(payload) or payload <= 0:
        raise ValueError("payload mass must be finite and positive")
    root = model_xml(payload)
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mj.MjData(model)
    # The pads mark the endpoints. The payload is rigidly mounted for this
    # transport experiment, and the pads are visual markers.
    for endpoint, color in [(path.x[0], "0.15 0.31 0.43 1"), (path.x[-1], "0.23 0.38 0.33 1")]:
        data.qpos[:] = path(endpoint)
        mj.mj_forward(model, data)
        x, y, z = data.body("payload").xpos
        pad_bottom = max(z - 0.082, -0.35)
        ET.SubElement(
            root.find("worldbody"), "geom", type="box",
            size=f"0.07 0.07 {(pad_bottom + 0.36) / 2}",
            pos=f"{x} {y} {(pad_bottom - 0.36) / 2}",
            rgba="0.27 0.34 0.41 1", contype="0", conaffinity="0",
        )
        ET.SubElement(
            root.find("worldbody"), "geom", type="box", size="0.13 0.13 0.015",
            pos=f"{x} {y} {z - 0.067}", rgba=color, contype="0", conaffinity="0",
        )
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class Dynamics:
    def __init__(self, model, path=PATH):
        self.path = path
        self.model = model
        self.data = mj.MjData(model)
        self.mass = np.empty((model.nv, model.nv))

    @property
    def payload_kg(self):
        return float(self.model.body("payload").mass[0])

    def inverse(self, q, qd, qdd):
        """Compute generalized motor effort M(q) qdd + bias(q, qd)."""
        self.data.qpos[:] = q
        self.data.qvel[:] = qd
        mj.mj_forward(self.model, self.data)
        mj.mj_fullM(self.model, self.mass, self.data.qM)
        return self.mass @ qdd + self.data.qfrc_bias

    def coefficients(self, s):
        """Return columns a, b, c such that torque = a*u + b*x + c."""
        q, tangent, curvature = (self.path(s, order) for order in range(3))
        zero = np.zeros_like(q)
        gravity = self.inverse(q, zero, zero)
        curvature_torque = self.inverse(q, tangent, curvature) - gravity
        acceleration_torque = self.mass @ tangent
        return acceleration_torque, curvature_torque, gravity
