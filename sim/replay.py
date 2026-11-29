"""Fixed-step closed-loop execution with actuator saturation."""

from dataclasses import dataclass

import mujoco as mj
import numpy as np

from panda import ACCELERATION, TORQUE, VELOCITY
from planning import evaluate


@dataclass
class Replay:
    times: np.ndarray
    position: np.ndarray
    commanded: np.ndarray
    applied: np.ndarray
    desired: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    contacts: np.ndarray

    def metrics(self):
        error = abs(self.position - self.desired)
        limits = abs(self.commanded) - TORQUE
        return {
            "peak_error_rad": float(error.max()),
            "rms_error_rad": float(np.sqrt(np.mean(error**2))),
            "final_error_rad": float(error[-1].max()),
            "peak_velocity_ratio": float(np.max(abs(self.velocity) / VELOCITY)),
            "peak_acceleration_ratio": float(np.max(abs(self.acceleration) / ACCELERATION)),
            "peak_requested_torque_ratio": float(np.max(abs(self.commanded) / TORQUE)),
            "peak_applied_torque_ratio": float(np.max(abs(self.applied) / TORQUE)),
            "peak_requested_excess_nm": float(max(0.0, limits.max())),
            "saturation_steps": int(np.count_nonzero(np.any(limits > 1e-8, axis=1))),
            "contact_steps": int(np.count_nonzero(self.contacts)),
        }


def replay(dynamics, profile, settle=0.4, *, controller=None):
    """Track a profile with an optional model distinct from the simulated plant."""
    controller = dynamics if controller is None else controller
    if dynamics.path is not controller.path:
        raise ValueError("plant and controller must share the reference path")
    # Separate state from the inverse dynamics workspace. Integrate the actual
    # model from feedback and bounded actuator effort, starting at rest.
    model = dynamics.model
    plant = mj.MjData(model)
    plant.qpos[:] = dynamics.path(profile.state(0)[0])
    step = model.opt.timestep
    count = int(np.ceil((profile.duration + settle) / step)) + 1
    times = np.arange(count) * step
    arrays = np.empty((6, count, model.nv))
    position, commanded, applied, desired, velocity, acceleration = arrays
    contacts = np.empty(count, dtype=int)
    for i, time in enumerate(times):
        q, qd, _, feedforward = evaluate(controller, *profile.state(time))
        position[i] = plant.qpos
        velocity[i] = plant.qvel
        desired[i] = q
        # Computed torque with inertia-weighted PD feedback.
        commanded[i] = feedforward + controller.mass @ (
            400 * (q - plant.qpos) + 40 * (qd - plant.qvel)
        )
        applied[i] = np.clip(commanded[i], -TORQUE, TORQUE)
        plant.qfrc_applied[:] = applied[i]
        mj.mj_step(model, plant)
        acceleration[i] = plant.qacc
        contacts[i] = plant.ncon
    return Replay(times, position, commanded, applied, desired, velocity, acceleration, contacts)
