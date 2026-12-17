"""Seeded bidirectional RRT planning and replay for a Panda transfer."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from benchmark import machine
from panda import Dynamics, PATH, ROOT, model_xml
from planning import Trajectory, audit_extrema, refined_solve
from replay import replay

BOX = [0.54, 0.07, -0.13]
HALF = [0.10, 0.09, 0.23]


class Scene:
    def __init__(self):
        xml = model_xml(1.2)
        # Bit 2 enables contacts of the rigid workpiece with the world.
        xml.find(".//geom[@name='workpiece']").set("contype", "2")
        xml.find(".//geom[@name='floor']").set("conaffinity", "3")
        ET.SubElement(xml.find("worldbody"), "geom", name="barrier", type="box",
                      pos=" ".join(map(str, BOX)), size=" ".join(map(str, HALF)),
                      contype="0", conaffinity="3")
        self.model = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
        self.data = mj.MjData(self.model)
        self.lo, self.hi = self.model.jnt_range.T

    def fk(self, q):
        self.data.qpos[:] = q
        mj.mj_forward(self.model, self.data)
        body = self.data.body("payload")
        return body.xpos.copy(), Rotation.from_matrix(body.xmat.reshape(3, 3))

    def ik(self, xyz, rotation, initial):
        def residual(q):
            p, r = self.fk(q)
            return np.r_[p - xyz, (r * rotation.inv()).as_rotvec()]
        result = least_squares(residual, initial, bounds=(self.lo, self.hi), max_nfev=150,
                               gtol=1e-11, ftol=1e-11, xtol=1e-11)
        if np.linalg.norm(result.fun) > 1e-6 or not self.free(result.x):
            raise ValueError("no valid IK solution from this initial guess")
        return result.x

    def free(self, q):
        if not np.all((self.lo <= q) & (q <= self.hi)):
            return False
        self.fk(q)
        return self.data.ncon == 0

    def edge(self, a, b):
        n = max(1, int(np.ceil(np.linalg.norm(b-a)/0.02)))
        return all(self.free(q) for q in np.linspace(a, b, n+1))


class Tree:
    def __init__(self, root):
        self.nodes, self.parents = [root], [-1]

    def extend(self, scene, target):
        i = int(np.argmin(np.linalg.norm(self.nodes - target, axis=1)))
        delta = target - self.nodes[i]
        distance = np.linalg.norm(delta)
        if distance < 1e-12:
            return i, True
        q = target if distance <= 0.25 else self.nodes[i] + delta * (0.25 / distance)
        if not scene.edge(self.nodes[i], q):
            return None, False
        self.nodes.append(q)
        self.parents.append(i)
        return len(self.nodes)-1, distance <= 0.25

    def branch(self, i):
        result = []
        while i >= 0:
            result.append(self.nodes[i])
            i = self.parents[i]
        return result[::-1]


def connect(scene, start, goal, seed, budget=1500):
    if not scene.free(start) or not scene.free(goal):
        raise ValueError("invalid endpoint")
    if np.allclose(start, goal):
        raise ValueError("expected distinct endpoints")
    if scene.edge(start, goal):
        return [start, goal]
    rng = np.random.default_rng(seed)
    a, b = Tree(start), Tree(goal)
    for iteration in range(budget):
        i, _ = a.extend(scene, rng.uniform(scene.lo, scene.hi))
        if i is not None:
            while True:
                k, reached = b.extend(scene, a.nodes[i])
                if k is None:
                    break
                if reached:
                    path = a.branch(i) + b.branch(k)[:-1][::-1]
                    return path[::-1] if iteration % 2 else path
        a, b = b, a
    return None


def shortcut(scene, nodes):
    path, i = [nodes[0]], 0
    while i < len(nodes)-1:
        i = next(j for j in range(len(nodes)-1, i, -1) if scene.edge(nodes[i], nodes[j]))
        path.append(nodes[i])
    return np.asarray(path)


def transfer(scene, start, goal, seed):
    nodes = connect(scene, start, goal, seed)
    if nodes is None:
        return dict(seed=seed, status="search_exhausted")
    short = shortcut(scene, nodes)
    lengths = np.r_[0, np.cumsum(np.linalg.norm(np.diff(short, axis=0), axis=1))]
    path = CubicSpline(lengths/lengths[-1], short, bc_type="natural")
    result = dict(seed=seed, raw_nodes=len(nodes), shortcut=short.tolist(),
                  raw_length_rad=float(np.linalg.norm(np.diff(nodes, axis=0), axis=1).sum()),
                  shortcut_length_rad=float(lengths[-1]))
    samples = path(np.linspace(0, 1, 2001))
    if not all(scene.free(q) for q in samples):
        return dict(**result, status="spline_rejected")
    dynamics = Dynamics(scene.model, path)
    profile, info, _ = refined_solve(dynamics, np.linspace(0,1,129))
    if profile is None:
        return dict(**result, status=info["status"])
    motion = Trajectory(profile.grid, profile.speed/1.03, profile.time*1.03)
    audit = audit_extrema(dynamics, motion, interior=31).max(axis=0)
    if max(audit) > 1.002:
        return dict(**result, status="audit_failed")
    trace = replay(dynamics, motion)
    metrics = trace.metrics()
    valid = (not metrics["contact_steps"] and not metrics["saturation_steps"]
             and max(metrics["peak_velocity_ratio"], metrics["peak_acceleration_ratio"]) <= 1
             and metrics["peak_error_rad"] <= 0.05 and metrics["final_error_rad"] <= 0.03
             and all(scene.free(q) for q in trace.position))
    return dict(**result, status="passed" if valid else "replay_failed",
                duration_s=motion.duration, audit=audit.tolist(), **metrics)


def experiment():
    scene = Scene()
    start = PATH(0)
    target, orientation = scene.fk(PATH(1))
    goal = scene.ik(target, orientation, PATH(1) + 0.1)
    assert not scene.edge(start, goal)
    trials = [transfer(scene, start, goal, seed) for seed in range(12)]
    print([(r["seed"],r["status"]) for r in trials])
    out = ROOT / "build/p2/obstacles.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(machine=machine([Path(__file__)]), box=BOX, half_extents=HALF,
        start=start.tolist(), goal=goal.tolist(), target_xyz=target.tolist(),
        direct_blocked=True, trials=trials), indent=2, allow_nan=False)+"\n")
    assert all(t["status"] == "passed" for t in trials), trials


if __name__ == "__main__":
    experiment()
