"""Genuine MuJoCo floating-base WUJI right-hand environment."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import math
import json

import mujoco
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "outputs/assets/wuji_right_locomotion.xml"
STANCE = ROOT / "configs/env/nominal_stance.json"
EXTRA_REWARD_TERMS = ("tilt", "clearance", "joint_limit", "action_penalty")


def scale_reward_terms(terms, regularization_scale, term_scales):
    for name in EXTRA_REWARD_TERMS:
        terms[name] = terms[name] * regularization_scale
    for name, scale in term_scales.items():
        if name in terms:
            terms[name] = terms[name] * scale


@dataclass
class EnvConfig:
    task: str = "forward"
    reward: str = "v1"
    control_dt: float = 0.02
    physics_dt: float = 0.005
    episode_seconds: float = 20.0
    action_scale: float = 0.06
    action_limit: float = 1.0
    filter_hz: float = 3.0
    delay_steps: int = 1
    command: tuple[float, float, float] = (0.05, 0.0, 0.0)
    lift_weight: float = 6.25
    progress_weight: float = 0.0
    yaw_weight: float = 0.0
    footprint_weight: float = -30.0
    footprint_axes: tuple[float, float, float] = (0.25, 1.0, 1.0)
    direction_weight: float = -0.5
    extra_regularization_scale: float = 1.0
    reward_term_scales: dict[str, float] = field(default_factory=dict)
    paper_termination: bool = False
    pad_axes_local: tuple[tuple[float, float, float], ...] | None = None
    body_tilt_weight: float = 0.0
    body_tilt_tolerance_deg: float = 5.0
    pad_tilt_weight: float = 0.0
    pad_max_elevation_deg: float = 15.0
    pad_load_scale_n: float = 1.0
    history: int = 8
    crawl_phase: str = ""
    palm_mass_range: tuple[float, float] = (1.0, 1.0)
    palm_com_radius_m: float = 0.0
    gyro_bias_radius: float = 0.0
    domain_randomization: bool = False
    device_reset_rng: bool = False
    friction_range: tuple[float, float] = (0.3, 1.3)
    gain_range: tuple[float, float] = (0.78, 1.22)

    def __post_init__(self):
        if self.crawl_phase not in ("", "base", "adapt"):
            raise ValueError("invalid crawl phase")
        if self.physics_dt <= 0 or self.control_dt <= 0 or self.episode_seconds <= 0:
            raise ValueError("physical time intervals must be positive")
        if not math.isclose(self.control_dt / self.physics_dt, round(self.control_dt / self.physics_dt)):
            raise ValueError("control_dt must be a multiple of physics_dt")
        if self.delay_steps < 0 or self.history < 1 or self.action_scale <= 0 or self.action_limit <= 0:
            raise ValueError("invalid controller memory or action bounds")
        if len(self.footprint_axes) != 3 or any(
            not math.isfinite(axis) or axis < 0 for axis in self.footprint_axes
        ):
            raise ValueError("footprint_axes must have three finite nonnegative entries")
        valid_terms = {
            "tracking", "progress", "yaw", "tilt", "footprint", "clearance", "smooth",
            "action_penalty", "joint_limit", "effort", "joint_acceleration", "palm",
            "other", "height", "lift", "direction", "vertical_velocity", "roll_pitch_rate",
            "body_orientation", "pad_orientation",
        }
        if any(name not in valid_terms or not math.isfinite(scale)
               for name, scale in self.reward_term_scales.items()):
            raise ValueError("invalid reward_term_scales entry")
        if (not math.isfinite(self.body_tilt_weight) or self.body_tilt_weight < 0
                or not math.isfinite(self.pad_tilt_weight) or self.pad_tilt_weight < 0
                or not 0 <= self.body_tilt_tolerance_deg <= 90
                or not -90 <= self.pad_max_elevation_deg <= 90
                or not math.isfinite(self.pad_load_scale_n) or self.pad_load_scale_n <= 0):
            raise ValueError("invalid optional physical posture reward parameters")
        if self.pad_axes_local is not None:
            axes = np.asarray(self.pad_axes_local)
            if axes.shape != (5, 3) or not np.isfinite(axes).all() or np.any(
                np.linalg.norm(axes, axis=-1) <= 1e-8
            ):
                raise ValueError("pad_axes_local must contain five nonzero distal-link axes")


def quat_rotate_inverse(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    out = np.empty(3)
    mujoco.mju_rotVecQuat(out, v, np.array([q[0], -q[1], -q[2], -q[3]]))
    return out


class WujiEnv:
    """A single physical environment; vector CPU runs use multiple instances."""

    def __init__(self, cfg: EnvConfig | None = None, seed: int = 0, model_path: Path = MODEL):
        self.cfg = cfg or EnvConfig()
        if self.cfg.task not in {"standing", "forward", "omni", "recovery"}:
            raise ValueError(self.cfg.task)
        if not model_path.exists():
            raise FileNotFoundError(f"{model_path}; run scripts/prepare_assets.py")
        stance_path = STANCE
        if self.cfg.crawl_phase:
            from .crawl import CALIBRATION, DOMAIN_FIELDS, build_model, history_order

            stance_path = CALIBRATION
            self.model = build_model(self.cfg.crawl_phase == "adapt", model_path)
            self.order = history_order(self.cfg.history)
            self.domain = {k: getattr(self.model, k) for k in DOMAIN_FIELDS}
            self.base_domain = {k: v.copy() for k, v in self.domain.items()}
            self.footprint_ref = None
        else:
            self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.model.opt.timestep = self.cfg.physics_dt
        self.data = mujoco.MjData(self.model)
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.nj = self.model.nu
        if self.nj != 20 or self.model.nq != 27 or self.model.nv != 26:
            raise ValueError(
                f"unexpected official model dimensions {self.model.nq, self.model.nv, self.nj}"
            )
        self.joint_ids = np.array([self.model.actuator_trnid[i, 0] for i in range(20)])
        self.qidx = self.model.jnt_qposadr[self.joint_ids]
        self.vidx = self.model.jnt_dofadr[self.joint_ids]
        if not (np.array_equal(self.qidx, np.arange(7, 27))
                and np.array_equal(self.vidx, np.arange(6, 26))):
            raise ValueError("actuator order must match the generalized-coordinate state layout")
        joint_limits = self.model.jnt_range[self.joint_ids]
        actuator_limits = self.model.actuator_ctrlrange[:20]
        self.limits = np.stack(
            (
                np.maximum(joint_limits[:, 0], actuator_limits[:, 0]),
                np.minimum(joint_limits[:, 1], actuator_limits[:, 1]),
            ),
            axis=-1,
        )
        self.tip_sites = np.array(
            [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, f"finger{i}_tip")
                for i in range(1, 6)
            ]
        )
        self.distal_bodies = self.model.site_bodyid[self.tip_sites]
        self.tip_bodies = set(self.distal_bodies)
        self.tip_geoms = np.array(
            [
                next(
                    g
                    for g in range(self.model.ngeom)
                    if self.model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
                    and mujoco.mj_id2name(
                        self.model, mujoco.mjtObj.mjOBJ_MESH, int(self.model.geom_dataid[g])
                    )
                    == f"finger{i}_tip_link_collision"
                )
                for i in range(1, 6)
            ]
        )
        self.base_tip_friction = self.model.geom_friction[self.tip_geoms].copy()
        self.base_gain = self.model.actuator_gainprm[:, 0].copy()
        self.base_bias = self.model.actuator_biasprm[:, 1].copy()
        self.ground_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "ground")
        self.palm_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "palm_link")
        stance = json.loads(stance_path.read_text())
        self.nominal_q = np.asarray(stance["joint_positions_rad"], dtype=np.float64)
        if (
            self.nominal_q.shape != (20,)
            or np.any(self.nominal_q < self.limits[:, 0])
            or np.any(self.nominal_q > self.limits[:, 1])
        ):
            raise ValueError("nominal stance violates WUJI joint limits")
        self.reference_q = np.asarray(stance["settled_joint_positions_rad"], dtype=np.float64)
        self.control_offset = np.asarray(stance["control_frame_offset_wxyz"], dtype=np.float64)
        self.nominal_tips = np.asarray(stance["nominal_tip_positions_v_m"], dtype=np.float64)
        if (
            self.reference_q.shape != (20,)
            or self.control_offset.shape != (4,)
            or self.nominal_tips.shape != (5, 3)
        ):
            raise ValueError("invalid settled stance calibration")
        if self.cfg.crawl_phase:
            self.model.qpos0[:7] = stance["settled_root_pos_m"] + stance["settled_root_quat_wxyz"]
            self.rotation = np.empty(9)
            mujoco.mju_quat2Mat(self.rotation, self.control_offset)
            self.rotation = self.rotation.reshape(3, 3)
        self.nominal_height = float(stance["settled_root_pos_m"][2])
        if self.cfg.pad_tilt_weight:
            from .distal_geometry import DistalGeometry

            self.pad_axes = DistalGeometry(self, self.cfg.pad_axes_local).axes
        self.reset()

    @property
    def obs_dim(self):
        return self.cfg.history * (self.nj * 2 + 9)

    @property
    def state_dim(self):
        return (
            (20 + self.obs_dim if self.cfg.crawl_phase else 0)
            + self.model.nq
            + self.model.nv
            + (3 + self.cfg.delay_steps + 1) * self.nj
            + 3
            + 1
            + 10
            + 5
            + 15
            + 5
            + 5
            + 2
            + 2
        )

    def _contact_details(self):
        tip = np.zeros(5, dtype=np.float64)
        tip_force = np.zeros(5, dtype=np.float64)
        palm = False
        other = False
        for k in range(self.data.ncon):
            con = self.data.contact[k]
            if self.ground_id not in (con.geom1, con.geom2):
                continue
            geom = con.geom2 if con.geom1 == self.ground_id else con.geom1
            body = int(self.model.geom_bodyid[geom])
            if body == self.palm_body:
                palm = True
            elif geom in self.tip_geoms:
                finger = np.flatnonzero(self.tip_geoms == geom)[0]
                tip[finger] = 1.0
                wrench = np.zeros(6)
                mujoco.mj_contactForce(self.model, self.data, k, wrench)
                tip_force[finger] += max(0.0, wrench[0])
            else:
                other = True
        return tip, tip_force, palm, other

    def _contact(self):
        tip, _, palm, other = self._contact_details()
        return tip, palm, other

    def _sample_command(self):
        if self.cfg.task in {"standing", "recovery"}:
            return np.zeros(3)
        if self.cfg.task == "forward":
            return np.array(self.cfg.command, dtype=np.float64)
        return self.rng.uniform([0, -0.16, -0.45], [0.16, 0.16, 0.45])

    def set_command(self, command):
        self.command[:] = command
        if self.cfg.crawl_phase:
            self.history[-1, -3:] = self.command
        self.phase = 0.
        self.lift_ema.fill(0.)
        self.had_contact.fill(0.)

    def _apply_domain(self):
        from .crawl import apply_domain

        self.model.geom_friction[self.tip_geoms] = self.base_tip_friction
        self.model.geom_friction[self.tip_geoms, 0] = self.friction_scale
        apply_domain(
            self.domain,
            self.base_domain,
            self.params,
            self.rotation,
            self.cfg.crawl_phase == "adapt",
        )
        mujoco.mj_setConst(self.model, self.data)

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        if self.cfg.domain_randomization:
            self.friction_scale = self.rng.uniform(*self.cfg.friction_range)
            self.gain_scale = self.rng.uniform(*self.cfg.gain_range)
        else:
            self.friction_scale = self.gain_scale = 1.0
        self.model.geom_friction[self.tip_geoms] = self.base_tip_friction * self.friction_scale
        self.model.actuator_gainprm[:, 0] = self.base_gain * self.gain_scale
        self.model.actuator_biasprm[:, 1] = self.base_bias * self.gain_scale
        if self.cfg.crawl_phase:
            from .crawl import domain_bounds

            if self.cfg.domain_randomization:
                self.params = self.rng.uniform(*domain_bounds(self.cfg))
            else:
                self.friction_scale = 0.88
                self.params = np.array([1.0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0])
            self._apply_domain()
        self.data.qpos[:] = self.model.qpos0
        self.data.qpos[self.qidx] = self.reference_q
        self.data.qvel[:] = 0
        self.data.ctrl[:] = self.nominal_q
        self.command = self._sample_command()
        self.target = self.nominal_q.copy()
        self.filtered = self.nominal_q.copy()
        self.delay = np.tile(self.nominal_q, (self.cfg.delay_steps + 1, 1))
        self.previous_action = np.zeros(20)
        self.steps = 0
        self.phase = 0.0
        self.lift_ema = np.zeros((5, 2))
        self.had_contact = np.zeros(5)
        mujoco.mj_forward(self.model, self.data)
        frame = self._frame()
        self.history = np.tile(frame, (self.cfg.history, 1))
        return self.observation(), self.state()

    def snapshot(self):
        return {
            "qpos": self.data.qpos.copy(),
            "qvel": self.data.qvel.copy(),
            "qacc_warmstart": self.data.qacc_warmstart.copy(),
            "time": float(self.data.time),
            "ctrl": self.data.ctrl.copy(),
            "target": self.target.copy(),
            "filtered": self.filtered.copy(),
            "delay": self.delay.copy(),
            "previous_action": self.previous_action.copy(),
            "command": self.command.copy(),
            "phase": self.phase,
            "lift_ema": self.lift_ema.copy(),
            "had_contact": self.had_contact.copy(),
            "history": self.history.copy(),
            "steps": self.steps,
            "friction_scale": self.friction_scale,
            "gain_scale": self.gain_scale,
            **(
                dict(params=self.params.copy(), footprint_ref=self.footprint_ref)
                if self.cfg.crawl_phase
                else {}
            ),
            "rng": self.rng.bit_generator.state,
        }

    def restore(self, snapshot):
        self.model.geom_friction[self.tip_geoms] = self.base_tip_friction * snapshot["friction_scale"]
        self.model.actuator_gainprm[:, 0] = self.base_gain * snapshot["gain_scale"]
        self.model.actuator_biasprm[:, 1] = self.base_bias * snapshot["gain_scale"]
        if self.cfg.crawl_phase:
            self.params = snapshot["params"].copy()
            self.footprint_ref = snapshot["footprint_ref"]
            self.friction_scale = snapshot["friction_scale"]
            self._apply_domain()
        mujoco.mj_resetData(self.model, self.data)
        for name in ("qpos", "qvel", "qacc_warmstart", "ctrl"):
            getattr(self.data, name)[:] = snapshot[name]
        self.data.time = snapshot["time"]
        for name in ("target", "filtered", "delay", "previous_action", "command", "lift_ema", "had_contact", "history"):
            setattr(self, name, snapshot[name].copy())
        self.phase = snapshot["phase"]
        self.steps = snapshot["steps"]
        self.friction_scale = snapshot["friction_scale"]
        self.gain_scale = snapshot["gain_scale"]
        self.rng.bit_generator.state = snapshot["rng"]
        mujoco.mj_forward(self.model, self.data)
        return self.observation(), self.state()

    def _tip_local(self):
        palm_pos = self.data.xpos[self.palm_body]
        palm_quat = self.data.xquat[self.palm_body]
        return np.stack(
            [
                quat_rotate_inverse(palm_quat, p - palm_pos)
                for p in self.data.site_xpos[self.tip_sites]
            ]
        )

    def _control_quat(self):
        out = np.empty(4)
        mujoco.mju_mulQuat(out, self.data.qpos[3:7], self.control_offset)
        return out

    def _tip_v(self):
        return np.stack(
            [
                quat_rotate_inverse(self._control_quat(), p - self.data.xpos[self.palm_body])
                for p in self.data.site_xpos[self.tip_sites]
            ]
        )

    def _frame(self):
        q = self.data.qpos[3:7]
        gravity = quat_rotate_inverse(q, np.array([0.0, 0.0, -1.0]))
        angvel = self.data.qvel[3:6].copy()
        if self.cfg.crawl_phase:
            angvel += self.params[8:]
        return np.concatenate(
            [
                self.data.qpos[self.qidx] - self.reference_q,
                gravity,
                angvel,
                self.previous_action,
                self.command,
            ]
        )

    def observation(self):
        if self.cfg.crawl_phase:
            return self.history.ravel()[self.order].astype(np.float32)
        return self.history.reshape(-1).astype(np.float32).copy()

    def state(self):
        contact, tip_force, palm, other = self._contact_details()
        return np.concatenate(
            [
                self.data.qpos,
                self.data.qvel,
                self.target,
                self.filtered,
                self.delay.reshape(-1),
                self.previous_action,
                self.command,
                [self.phase],
                self.lift_ema.reshape(-1),
                self.had_contact,
                self._tip_local().reshape(-1),
                contact,
                tip_force,
                [float(palm), float(other)],
                [self.friction_scale, self.gain_scale],
                *(
                    [self.data.qfrc_actuator[6:], self.observation()]
                    if self.cfg.crawl_phase
                    else []
                ),
            ]
        ).astype(np.float32)

    def _reward(self, action, old_tip, old_qvel=None):
        if old_qvel is None:
            old_qvel = self.data.qvel[self.vidx]
        q = self._control_quat()
        local_v = quat_rotate_inverse(q, self.data.qvel[:3])
        local_w = quat_rotate_inverse(self.control_offset, self.data.qvel[3:6])
        gravity = quat_rotate_inverse(q, np.array([0.0, 0.0, -1.0]))
        tips = self._tip_v()
        contact, tip_force, palm, other = self._contact_details()
        tracking = math.exp(-np.sum((local_v[:2] - self.command[:2]) ** 2) / 0.1**2)
        speed = np.linalg.norm(self.command[:2])
        progress = (
            self.cfg.progress_weight
            * math.tanh(float(np.dot(local_v[:2], self.command[:2])) / (max(speed, 1e-8) * 0.1))
            if speed >= 0.02 else 0.0
        )
        yaw = self.cfg.yaw_weight * math.exp(-((local_w[2] - self.command[2]) ** 2) / 0.225**2)
        tilt = -np.sum(gravity[:2] ** 2)
        ref = self.nominal_tips
        if self.cfg.crawl_phase:
            if self.footprint_ref is None:
                self.footprint_ref = tips.copy()
            ref = self.footprint_ref
        footprint = self.cfg.footprint_weight * np.sum((tips - ref) ** 2 * self.cfg.footprint_axes)
        clearance = -(max(0.0, 0.06 - self.data.qpos[2]) ** 2) * 10
        smooth = -0.01 * np.sum((action - self.previous_action) ** 2)
        action_penalty = -0.001 * np.sum(action**2)
        qj = self.data.qpos[self.qidx]
        width = self.limits[:, 1] - self.limits[:, 0]
        margin = np.minimum((qj - self.limits[:, 0]) / width, (self.limits[:, 1] - qj) / width)
        joint_limit = -0.1 * np.sum(np.maximum(0.05 - margin, 0) ** 2)
        effort = -2.5e-5 * np.sum(self.data.qfrc_actuator**2)
        joint_acceleration = -2.5e-7 * np.sum(
            ((self.data.qvel[self.vidx] - old_qvel) / self.cfg.control_dt) ** 2
        )
        components = dict(
            tracking=tracking,
            progress=progress,
            yaw=yaw,
            tilt=tilt,
            footprint=footprint,
            clearance=clearance,
            smooth=smooth,
            action_penalty=action_penalty,
            joint_limit=joint_limit,
            effort=effort,
            joint_acceleration=joint_acceleration,
            palm=-float(palm),
            other=-float(other),
        )
        if self.cfg.task == "standing":
            components["tracking"] = 0.0
            components["progress"] = 0.0
            components["yaw"] = 0.0
            components["height"] = -10 * (self.data.qpos[2] - self.nominal_height) ** 2
        elif self.cfg.task == "recovery":
            components["progress"] = 0.0
            components["height"] = -5 * (self.data.qpos[2] - self.nominal_height) ** 2
        if self.cfg.reward == "v2":
            frequency = np.clip(1 + (speed - 0.02) / 0.14 * 2.5, 1, 3.5)
            next_phase = self.phase + 2 * np.pi * frequency * self.cfg.control_dt
            wrapped = next_phase >= 2 * np.pi
            self.phase = next_phase % (2 * np.pi)
            tip_v = (tips - old_tip) / self.cfg.control_dt
            if self.cfg.crawl_phase:
                # cvel is expressed in world about the common subtree COM.
                dv = self.data.cvel[self.distal_bodies] - self.data.cvel[self.palm_body]
                r = self.data.site_xpos[self.tip_sites] - self.data.subtree_com[self.palm_body]
                tip_v = np.array(
                    [quat_rotate_inverse(q, v) for v in dv[:, 3:] + np.cross(dv[:, :3], r)]
                )
            alpha = self.cfg.control_dt / (self.cfg.control_dt + 0.3)
            wave = np.stack(
                [np.cos(self.phase) * tip_v[:, 2], -np.sin(self.phase) * tip_v[:, 2]], -1
            )
            self.lift_ema = (1 - alpha) * self.lift_ema + alpha * wave
            loaded = (tip_force >= 0.15).astype(float)
            self.had_contact = np.maximum(
                np.zeros_like(self.had_contact) if wrapped else self.had_contact, loaded
            )
            amp = np.linalg.norm(self.lift_ema, axis=-1)
            smoothstep = np.clip((amp - 0.005) / 0.010, 0, 1)
            smoothstep = smoothstep**2 * (3 - 2 * smoothstep)
            swing_gate = (tip_force < 0.15) * (speed >= 0.02)
            components["lift"] = self.cfg.lift_weight * 0.015 * np.sum(
                swing_gate * self.had_contact * smoothstep
            )
            direction = np.sum(tip_v[:, :2] * self.command[None, :2], axis=-1) / max(speed, 1e-8)
            components["direction"] = self.cfg.direction_weight * np.sum(
                swing_gate * np.maximum(-direction, 0)
            )
            components["vertical_velocity"] = -2 * local_v[2] ** 2
            components["roll_pitch_rate"] = -0.05 * np.sum(local_w[:2] ** 2)
        if self.cfg.body_tilt_weight:
            tolerance = max(1e-7, math.sin(math.radians(self.cfg.body_tilt_tolerance_deg)))
            excess = max(0., np.linalg.norm(gravity[:2]) - tolerance)
            components["body_orientation"] = -self.cfg.body_tilt_weight * excess**2
        if self.cfg.pad_tilt_weight:
            rotations = self.data.xmat[self.distal_bodies].reshape(5, 3, 3)
            elevation_sine = np.sum(rotations[:, 2, :] * self.pad_axes, axis=-1)
            cutoff = math.sin(math.radians(self.cfg.pad_max_elevation_deg))
            excess = np.maximum(0., elevation_sine - cutoff)
            load = np.minimum(tip_force / self.cfg.pad_load_scale_n, 1.)
            components["pad_orientation"] = -self.cfg.pad_tilt_weight * np.dot(load, excess**2)
        scale_reward_terms(components, self.cfg.extra_regularization_scale, self.cfg.reward_term_scales)
        return self.cfg.control_dt * sum(components.values()), components, contact, palm

    def _fallen(self, palm):
        down = quat_rotate_inverse(self._control_quat(), np.array([0.0, 0.0, -1.0]))
        if self.cfg.paper_termination:
            attitude_lost = (
                abs(down[1]) > -down[2] * math.tan(math.radians(35))
                or abs(down[0]) > math.sin(math.radians(30))
            )
        else:
            attitude_lost = (
                self.data.qpos[2] < 0.04
                or abs(down[0]) > math.sin(math.radians(35))
                or abs(down[1]) > math.sin(math.radians(30))
            )
        return self.cfg.task != "recovery" and bool(
            palm or attitude_lost or not np.all(np.isfinite(self.data.qpos))
        )

    def step(self, action, *, audit_substeps=False):
        action = np.clip(
            np.asarray(action, dtype=np.float64), -self.cfg.action_limit, self.cfg.action_limit
        )
        if action.shape != (20,):
            raise ValueError(f"expected 20 actions, got {action.shape}")
        old_tip = self._tip_v()
        old_joint_velocity = self.data.qvel[self.vidx].copy()
        self.target = np.clip(
            self.target + self.cfg.action_scale * np.tanh(action),
            self.limits[:, 0],
            self.limits[:, 1],
        )
        self.delay = np.concatenate([self.delay[1:], self.target[None]], axis=0)
        alpha = 1 - math.exp(-2 * math.pi * self.cfg.filter_hz * self.cfg.control_dt)
        self.filtered += alpha * (self.delay[0] - self.filtered)
        self.data.ctrl[:] = self.filtered
        forbidden_substeps = 0
        fell_substep = False
        for _ in range(round(self.cfg.control_dt / self.cfg.physics_dt)):
            mujoco.mj_step(self.model, self.data)
            if audit_substeps:
                _, substep_palm, substep_other = self._contact()
                forbidden_substeps += int(substep_palm or substep_other)
                fell_substep |= self._fallen(substep_palm)
        # mj_step integrates qpos after its forward pass; refresh derived poses,
        # contacts and actuator forces for the state at this exact control step.
        mujoco.mj_forward(self.model, self.data)
        reward, terms, contacts, palm = self._reward(action, old_tip, old_joint_velocity)
        self.previous_action = action.copy()
        self.steps += 1
        frame = self._frame()
        self.history = np.concatenate([self.history[1:], frame[None]], axis=0)
        q = self._control_quat()
        terminated = fell_substep or self._fallen(palm)
        truncated = self.steps >= round(self.cfg.episode_seconds / self.cfg.control_dt)
        _, tip_forces, _, other = self._contact_details()
        info = dict(
            components=terms,
            contacts=contacts,
            tip_forces_n=tip_forces,
            palm_contact=palm,
            other_contact=other,
            forbidden_substeps=forbidden_substeps,
            velocity=self.data.qvel[:3].copy(),
            control_velocity=quat_rotate_inverse(q, self.data.qvel[:3]),
            position=self.data.qpos[:3].copy(),
        )
        return self.observation(), self.state(), float(reward), terminated, truncated, info


class CpuVectorEnv:
    def __init__(self, n: int, cfg: EnvConfig, seed: int = 0):
        self.cfg = cfg
        self.envs = [WujiEnv(cfg, seed + i) for i in range(n)]
        self.n = n
        self.obs_dim = self.envs[0].obs_dim
        self.state_dim = self.envs[0].state_dim
        self.reference = self.envs[0]

    @property
    def commands(self):
        return np.stack([e.command for e in self.envs])

    def reset_done(self, done):
        obs = np.zeros((self.n, self.obs_dim), dtype=np.float32)
        state = np.zeros((self.n, self.state_dim), dtype=np.float32)
        for i in np.flatnonzero(done):
            obs[i], state[i] = self.envs[i].reset()
        return obs, state

    def reset(self):
        pairs = [e.reset() for e in self.envs]
        return np.stack([x[0] for x in pairs]), np.stack([x[1] for x in pairs])

    def snapshot(self):
        return [env.snapshot() for env in self.envs]

    def restore(self, snapshots):
        pairs = [env.restore(snapshot) for env, snapshot in zip(self.envs, snapshots)]
        return np.stack([x[0] for x in pairs]), np.stack([x[1] for x in pairs])

    def step(self, actions):
        results = [e.step(a) for e, a in zip(self.envs, actions, strict=True)]
        return (
            np.stack([x[0] for x in results]),
            np.stack([x[1] for x in results]),
            np.array([x[2] for x in results], dtype=np.float32),
            np.array([x[3] for x in results]),
            np.array([x[4] for x in results]),
            [x[5] for x in results],
        )
