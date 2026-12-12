"""Batched physical WUJI simulation through MJLab and MuJoCo Warp.

Physics, controller state, observations, and rewards are batched on the simulation
device. The runner transfers observations to its learner device and keeps replay
storage on CPU.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np
import torch

from mjlab.sim.sim import MujocoCfg, Simulation, SimulationCfg

from .env import MODEL, EnvConfig, WujiEnv
from .models import qmul


def _inverse_rotate(quat: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    imaginary = -quat[..., 1:]
    first = torch.cross(imaginary, vector, dim=-1)
    return vector + 2 * (quat[..., :1] * first + torch.cross(imaginary, first, dim=-1))


class MjlabVectorEnv:
    """MuJoCo Warp batched environments with the same transition contract as CPU."""

    def __init__(self, n: int, cfg: EnvConfig, seed: int = 0, device: str = "cuda:0"):
        if cfg.delay_steps < 0:
            raise ValueError("delay_steps must be non-negative")
        ratio = cfg.control_dt / cfg.physics_dt
        if abs(ratio - round(ratio)) > 1e-6:
            raise ValueError("control_dt must be a multiple of physics_dt")
        self.n = n
        self.cfg = cfg
        self.device = torch.device(device)
        self.decimation = round(ratio)
        self.reference = WujiEnv(cfg, seed=seed)
        self.rng = np.random.default_rng(seed)
        self.model = mujoco.MjModel.from_xml_path(str(MODEL))
        self.sim = Simulation(
            n,
            SimulationCfg(
                mujoco=MujocoCfg(
                    timestep=cfg.physics_dt,
                    integrator="euler",
                    jacobian="sparse",
                    iterations=50,
                    tolerance=1e-10,
                    impratio=10,
                    ccd_iterations=35,
                ),
                nconmax=128,
                njmax=512,
            ),
            model=self.model,
            device=device,
        )
        if self.device.type == "cuda" and not self.sim.wp_device.is_cuda:
            raise RuntimeError("MuJoCo Warp did not initialize on CUDA")
        if cfg.domain_randomization:
            self.sim.expand_model_fields(("geom_friction", "actuator_gainprm", "actuator_biasprm"))
            self.default_geom_friction = self.sim.get_default_field("geom_friction")
            self.default_gainprm = self.sim.get_default_field("actuator_gainprm")
            self.default_biasprm = self.sim.get_default_field("actuator_biasprm")
        self.qidx = torch.as_tensor(self.reference.qidx, device=self.device)
        self.nominal_q = torch.as_tensor(
            self.reference.nominal_q, dtype=torch.float32, device=self.device
        )
        self.reference_q = torch.as_tensor(
            self.reference.reference_q, dtype=torch.float32, device=self.device
        )
        self.control_offset = torch.as_tensor(
            self.reference.control_offset, dtype=torch.float32, device=self.device
        )
        self.limits = torch.as_tensor(
            self.reference.limits, dtype=torch.float32, device=self.device
        )
        self.tip_sites = torch.as_tensor(self.reference.tip_sites, device=self.device)
        self.palm_body = self.reference.palm_body
        self.ground_id = self.reference.ground_id
        self.geom_body = torch.as_tensor(self.model.geom_bodyid, device=self.device)
        self.tip_bodies = torch.as_tensor(
            [self.model.site_bodyid[int(i)] for i in self.reference.tip_sites],
            device=self.device,
        )
        self.tip_geoms = torch.as_tensor(self.reference.tip_geoms, device=self.device)
        self.nominal_tips = torch.as_tensor(
            self.reference.nominal_tips, dtype=torch.float32, device=self.device
        )
        self.obs_dim = self.reference.obs_dim
        self.state_dim = self.reference.state_dim
        self.reset()

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @property
    def commands(self) -> np.ndarray:
        return self.command.detach().cpu().numpy()

    def _sample_commands(self, count: int) -> torch.Tensor:
        if self.cfg.task in {"standing", "recovery"}:
            arr = np.zeros((count, 3), dtype=np.float32)
        elif self.cfg.task == "forward":
            arr = np.tile(np.asarray(self.cfg.command, dtype=np.float32), (count, 1))
        else:
            arr = self.rng.uniform([0, -0.16, -0.45], [0.16, 0.16, 0.45], (count, 3))
        return torch.as_tensor(arr, dtype=torch.float32, device=self.device)

    def _sample_physical_parameters(self, ids: torch.Tensor) -> None:
        if not ids.numel():
            return
        if not self.cfg.domain_randomization:
            self.friction_scale[ids] = 1
            self.gain_scale[ids] = 1
            return
        count = ids.numel()
        self.friction_scale[ids] = torch.as_tensor(
            self.rng.uniform(*self.cfg.friction_range, count),
            dtype=torch.float32,
            device=self.device,
        )
        self.gain_scale[ids] = torch.as_tensor(
            self.rng.uniform(*self.cfg.gain_range, count),
            dtype=torch.float32,
            device=self.device,
        )
        self._sync()
        self.sim.model.geom_friction[ids[:, None], self.tip_geoms[None, :], :] = (
            self.default_geom_friction[self.tip_geoms][None] * self.friction_scale[ids, None, None]
        )
        self.sim.model.actuator_gainprm[ids, :, 0] = (
            self.default_gainprm[:, 0][None] * self.gain_scale[ids, None]
        )
        self.sim.model.actuator_biasprm[ids, :, 1] = (
            self.default_biasprm[:, 1][None] * self.gain_scale[ids, None]
        )

    def _tip_local(self) -> torch.Tensor:
        palm_pos = self.sim.data.xpos[:, self.palm_body]
        palm_quat = self.sim.data.xquat[:, self.palm_body]
        tip_pos = self.sim.data.site_xpos[:, self.tip_sites]
        return _inverse_rotate(palm_quat[:, None].expand(-1, 5, -1), tip_pos - palm_pos[:, None])

    def _control_quat(self) -> torch.Tensor:
        return qmul(self.sim.data.qpos[:, 3:7], self.control_offset.expand(self.n, -1))

    def _tip_v(self) -> torch.Tensor:
        palm_pos = self.sim.data.xpos[:, self.palm_body]
        tip_pos = self.sim.data.site_xpos[:, self.tip_sites]
        return _inverse_rotate(
            self._control_quat()[:, None].expand(-1, 5, -1), tip_pos - palm_pos[:, None]
        )

    def _contact_details(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        contacts = self.sim.data.contact
        pair = contacts.geom
        world = contacts.worldid.long()
        active = (contacts.dim > 0) & (contacts.dist <= 0) & (world >= 0) & (world < self.n)
        # Warp reuses contact allocations. Slots >= nacon retain old dim/geom/
        # world/efc values and must never contribute to labels or reward.
        active &= torch.arange(contacts.dim.shape[0], device=self.device) < self.sim.data.nacon[0]
        ground = (pair[:, 0] == self.ground_id) | (pair[:, 1] == self.ground_id)
        other_geom = torch.where(pair[:, 0] == self.ground_id, pair[:, 1], pair[:, 0])
        body = self.geom_body[other_geom.clamp(0, self.model.ngeom - 1).long()]
        valid = active & ground
        tip = torch.zeros((self.n, 5), dtype=torch.float32, device=self.device)
        tip_force = torch.zeros_like(tip)
        address = contacts.efc_address.long()
        safe_world = world.clamp(0, self.n - 1)
        safe_address = address.clamp(0, self.sim.data.efc.force.shape[1] - 1)
        rows = self.sim.data.efc.force[safe_world[:, None], safe_address]
        normal_force = torch.where(address >= 0, rows, 0).sum(-1).clamp(min=0)
        normal_force = torch.where(valid & (contacts.dim == 3), normal_force, 0)
        for finger in range(5):
            mask = valid & (other_geom == self.tip_geoms[finger])
            tip[:, finger].scatter_add_(0, safe_world, mask.to(tip.dtype))
            tip_force[:, finger].scatter_add_(0, safe_world, torch.where(mask, normal_force, 0))
        tip.clamp_(0, 1)
        palm = torch.zeros(self.n, dtype=torch.float32, device=self.device)
        palm_mask = valid & (body == self.palm_body)
        palm.scatter_add_(0, safe_world, palm_mask.to(palm.dtype))
        palm.clamp_(0, 1)
        other = torch.zeros_like(palm)
        other_mask = valid & (body != self.palm_body)
        for finger_geom in self.tip_geoms:
            other_mask &= other_geom != finger_geom
        other.scatter_add_(0, safe_world, other_mask.to(other.dtype))
        other.clamp_(0, 1)
        return tip, tip_force, palm, other

    def _contacts(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tip, _, palm, other = self._contact_details()
        return tip, palm, other

    def _frame(self) -> torch.Tensor:
        qpos = self.sim.data.qpos
        quat = qpos[:, 3:7]
        gravity = _inverse_rotate(
            quat, torch.tensor([0.0, 0.0, -1.0], device=self.device).expand(self.n, -1)
        )
        angular = self.sim.data.qvel[:, 3:6]
        return torch.cat(
            (
                qpos[:, self.qidx] - self.reference_q,
                gravity,
                angular,
                self.previous_action,
                self.command,
            ),
            dim=-1,
        )

    def _state(self) -> torch.Tensor:
        contact, tip_force, palm, other = self._contact_details()
        parameters = torch.stack((self.friction_scale, self.gain_scale), dim=-1)
        return torch.cat(
            (
                self.sim.data.qpos.clone(),
                self.sim.data.qvel.clone(),
                self.target,
                self.filtered,
                self.delay.flatten(1),
                self.previous_action,
                self.command,
                self.phase[:, None],
                self.lift_ema.flatten(1),
                self.had_contact,
                self._tip_local().flatten(1),
                contact,
                tip_force,
                palm[:, None],
                other[:, None],
                parameters,
            ),
            dim=-1,
        )

    def _outputs(self, tensor=False):
        if tensor:
            return self.history.flatten(1).clone(), self._state()
        obs = self.history.flatten(1).detach().cpu().numpy().copy()
        state = self._state().detach().cpu().numpy().copy()
        if obs.shape != (self.n, self.obs_dim) or state.shape != (self.n, self.state_dim):
            raise RuntimeError("MJLab observation or state layout mismatch")
        return obs, state

    def reset(self, tensor=False):
        self.sim.reset()
        self.sim.data.qpos[:, self.qidx] = self.reference_q
        self.target = self.nominal_q.expand(self.n, -1).clone()
        self.filtered = self.target.clone()
        self.delay = self.nominal_q.expand(self.n, self.cfg.delay_steps + 1, -1).clone()
        self.previous_action = torch.zeros_like(self.target)
        self.sim.data.ctrl[:] = self.target
        self.command = self._sample_commands(self.n)
        self.phase = torch.zeros(self.n, dtype=torch.float32, device=self.device)
        self.lift_ema = torch.zeros((self.n, 5, 2), dtype=torch.float32, device=self.device)
        self.had_contact = torch.zeros((self.n, 5), dtype=torch.float32, device=self.device)
        self.steps = torch.zeros(self.n, dtype=torch.int32, device=self.device)
        self.friction_scale = torch.ones(self.n, dtype=torch.float32, device=self.device)
        self.gain_scale = torch.ones(self.n, dtype=torch.float32, device=self.device)
        self._sample_physical_parameters(torch.arange(self.n, device=self.device))
        self.sim.forward()
        self._sync()
        self.history = self._frame()[:, None].repeat(1, self.cfg.history, 1)
        return self._outputs(tensor)

    def restore_states(self, state: torch.Tensor, obs: torch.Tensor, warmstart=None, steps=None):
        """Restore a replay batch without staging physical/controller state on CPU."""
        from .models import StateLayout

        if state.shape[0] != self.n or obs.shape != (self.n, self.obs_dim):
            raise ValueError("replay batch shape does not match vector environment")
        L = StateLayout(delay_steps=self.cfg.delay_steps)
        state = state.to(self.device)
        self.sim.reset()
        self.sim.data.qpos[:] = state[:, L.qpos]
        self.sim.data.qvel[:] = state[:, L.qvel]
        self.sim.data.qacc_warmstart[:] = (
            torch.zeros_like(self.sim.data.qacc_warmstart)
            if warmstart is None else warmstart.to(self.device)
        )
        self.target = state[:, L.target].clone()
        self.filtered = state[:, L.filtered].clone()
        self.delay = state[:, L.delay].reshape(self.n, self.cfg.delay_steps + 1, 20).clone()
        self.previous_action = state[:, L.previous_action].clone()
        self.command = state[:, L.command].clone()
        self.phase = state[:, L.phase].flatten().clone()
        self.lift_ema = state[:, L.lift_ema].reshape(self.n, 5, 2).clone()
        self.had_contact = state[:, L.had_contact].clone()
        self.friction_scale = state[:, L.physical_params.start].clone()
        self.gain_scale = state[:, L.physical_params.start + 1].clone()
        self.steps = (
            torch.zeros(self.n, dtype=torch.int32, device=self.device)
            if steps is None else steps.to(self.device, dtype=torch.int32).clone()
        )
        self.history = obs.to(self.device).reshape(self.n, self.cfg.history, -1).clone()
        self.sim.data.ctrl[:] = self.filtered
        if self.cfg.domain_randomization:
            ids = torch.arange(self.n, device=self.device)
            self.sim.model.geom_friction[ids[:, None], self.tip_geoms[None, :], :] = (
                self.default_geom_friction[self.tip_geoms][None] * self.friction_scale[:, None, None]
            )
            self.sim.model.actuator_gainprm[ids, :, 0] = self.default_gainprm[:, 0][None] * self.gain_scale[:, None]
            self.sim.model.actuator_biasprm[ids, :, 1] = self.default_biasprm[:, 1][None] * self.gain_scale[:, None]
        self.sim.forward()
        self._sync()
        return self._outputs(tensor=True)

    def snapshot(self):
        names = ("qpos", "qvel", "qacc_warmstart", "time", "ctrl")
        physical = {name: getattr(self.sim.data, name).detach().cpu().numpy().copy() for name in names}
        memory = {
            name: getattr(self, name).detach().cpu().numpy().copy()
            for name in ("target", "filtered", "delay", "previous_action", "command", "phase", "lift_ema", "had_contact", "steps", "friction_scale", "gain_scale", "history")
        }
        return {"physical": physical, "memory": memory, "rng": self.rng.bit_generator.state}

    def restore(self, snapshot):
        self.sim.reset()
        for name, values in snapshot["physical"].items():
            getattr(self.sim.data, name)[:] = torch.as_tensor(values, device=self.device)
        for name, values in snapshot["memory"].items():
            setattr(self, name, torch.as_tensor(values, device=self.device))
        self.rng.bit_generator.state = snapshot["rng"]
        if self.cfg.domain_randomization:
            ids = torch.arange(self.n, device=self.device)
            self.sim.model.geom_friction[ids[:, None], self.tip_geoms[None, :], :] = (
                self.default_geom_friction[self.tip_geoms][None] * self.friction_scale[:, None, None]
            )
            self.sim.model.actuator_gainprm[ids, :, 0] = self.default_gainprm[:, 0][None] * self.gain_scale[:, None]
            self.sim.model.actuator_biasprm[ids, :, 1] = self.default_biasprm[:, 1][None] * self.gain_scale[:, None]
        self.sim.forward()
        self._sync()
        return self._outputs()

    def reset_done(self, done: np.ndarray, tensor=False):
        ids = torch.where(torch.as_tensor(done, device=self.device))[0]
        if ids.numel():
            self.sim.reset(ids)
            self.sim.data.qpos[ids[:, None], self.qidx[None, :]] = self.reference_q
            self.target[ids] = self.nominal_q
            self.filtered[ids] = self.nominal_q
            self.delay[ids] = self.nominal_q
            self.previous_action[ids] = 0
            self.sim.data.ctrl[ids] = self.nominal_q
            self.command[ids] = self._sample_commands(ids.numel())
            self.phase[ids] = 0
            self.lift_ema[ids] = 0
            self.had_contact[ids] = 0
            self.steps[ids] = 0
            self._sample_physical_parameters(ids)
            self.sim.forward()
            self._sync()
            self.history[ids] = self._frame()[ids, None].repeat(1, self.cfg.history, 1)
        return self._outputs(tensor)

    def _reward(
        self, action: torch.Tensor, old_tip: torch.Tensor, old_joint_velocity: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        qpos = self.sim.data.qpos
        qvel = self.sim.data.qvel
        quat = self._control_quat()
        local_v = _inverse_rotate(quat, qvel[:, :3])
        local_w = _inverse_rotate(self.control_offset.expand(self.n, -1), qvel[:, 3:6])
        gravity = _inverse_rotate(
            quat, torch.tensor([0.0, 0.0, -1.0], device=self.device).expand(self.n, -1)
        )
        tips = self._tip_v()
        contact, tip_force, palm, other = self._contact_details()
        tracking = torch.exp(
            -torch.sum((local_v[:, :2] - self.command[:, :2]) ** 2, dim=-1) / 0.1**2
        )
        speed = torch.linalg.vector_norm(self.command[:, :2], dim=-1)
        progress = self.cfg.progress_weight * torch.tanh(
            torch.sum(local_v[:, :2] * self.command[:, :2], dim=-1)
            / (speed.clamp(min=1e-8) * 0.1)
        ) * (speed >= 0.02)
        yaw = self.cfg.yaw_weight * torch.exp(-((local_w[:, 2] - self.command[:, 2]) ** 2) / 0.225**2)
        footprint = -30 * torch.sum(
            (tips - self.nominal_tips) ** 2 * torch.tensor([0.25, 1.0, 1.0], device=self.device),
            dim=(1, 2),
        )
        qj = qpos[:, self.qidx]
        width = self.limits[:, 1] - self.limits[:, 0]
        margin = torch.minimum((qj - self.limits[:, 0]) / width, (self.limits[:, 1] - qj) / width)
        components = {
            "tracking": tracking,
            "progress": progress,
            "yaw": yaw,
            "tilt": -torch.sum(gravity[:, :2] ** 2, dim=-1),
            "footprint": footprint,
            "clearance": -10 * torch.clamp(0.06 - qpos[:, 2], min=0) ** 2,
            "smooth": -0.01 * torch.sum((action - self.previous_action) ** 2, dim=-1),
            "action_penalty": -0.001 * torch.sum(action**2, dim=-1),
            "joint_limit": -0.1 * torch.sum(torch.clamp(0.05 - margin, min=0) ** 2, dim=-1),
            "effort": -2.5e-5 * torch.sum(self.sim.data.qfrc_actuator**2, dim=-1),
            "joint_acceleration": -2.5e-7 * torch.sum(
                ((qvel[:, 6:] - old_joint_velocity) / self.cfg.control_dt) ** 2, dim=-1
            ),
            "palm": -palm,
            "other": -other,
        }
        if self.cfg.task == "standing":
            components["tracking"] = torch.zeros_like(tracking)
            components["progress"] = torch.zeros_like(progress)
            components["yaw"] = torch.zeros_like(yaw)
            components["height"] = -10 * (qpos[:, 2] - self.reference.nominal_height) ** 2
        elif self.cfg.task == "recovery":
            components["progress"] = torch.zeros_like(progress)
            components["height"] = -5 * (qpos[:, 2] - self.reference.nominal_height) ** 2
        if self.cfg.reward == "v2":
            frequency = torch.clamp(1 + (speed - 0.02) / 0.14 * 2.5, 1, 3.5)
            next_phase = self.phase + 2 * math.pi * frequency * self.cfg.control_dt
            wrapped = next_phase >= 2 * math.pi
            self.phase = torch.remainder(next_phase, 2 * math.pi)
            tip_v = (tips - old_tip) / self.cfg.control_dt
            alpha = self.cfg.control_dt / (self.cfg.control_dt + 0.3)
            wave = torch.stack(
                (
                    torch.cos(self.phase)[:, None] * tip_v[:, :, 2],
                    -torch.sin(self.phase)[:, None] * tip_v[:, :, 2],
                ),
                dim=-1,
            )
            self.lift_ema = (1 - alpha) * self.lift_ema + alpha * wave
            loaded = (tip_force >= 0.15).float()
            self.had_contact = torch.maximum(
                torch.where(wrapped[:, None], 0, self.had_contact), loaded
            )
            amp = torch.linalg.vector_norm(self.lift_ema, dim=-1)
            smoothstep = torch.clamp((amp - 0.005) / 0.010, 0, 1)
            smoothstep = smoothstep**2 * (3 - 2 * smoothstep)
            swing_gate = (tip_force < 0.15).float() * (speed >= 0.02)[:, None]
            components["lift"] = self.cfg.lift_weight * 0.015 * torch.sum(
                swing_gate * self.had_contact * smoothstep, dim=-1
            )
            direction = torch.sum(
                tip_v[:, :, :2] * self.command[:, None, :2], dim=-1
            ) / torch.clamp(speed[:, None], min=1e-8)
            components["direction"] = -0.5 * torch.sum(
                swing_gate * torch.clamp(-direction, min=0), dim=-1
            )
            components["vertical_velocity"] = -2 * local_v[:, 2] ** 2
            components["roll_pitch_rate"] = -0.05 * torch.sum(local_w[:, :2] ** 2, dim=-1)
        reward = self.cfg.control_dt * sum(components.values())
        return reward, components, contact, palm

    def step(self, actions: np.ndarray, tensor=False):
        action = torch.as_tensor(actions, dtype=torch.float32, device=self.device)
        if action.shape != (self.n, 20):
            raise ValueError(f"expected actions {(self.n, 20)}, got {tuple(action.shape)}")
        action = torch.clamp(action, -self.cfg.action_limit, self.cfg.action_limit)
        old_tip = self._tip_v().clone()
        old_joint_velocity = self.sim.data.qvel[:, 6:].clone()
        self.target = torch.clamp(
            self.target + self.cfg.action_scale * torch.tanh(action),
            self.limits[:, 0],
            self.limits[:, 1],
        )
        self.delay = torch.cat((self.delay[:, 1:], self.target[:, None]), dim=1)
        alpha = 1 - math.exp(-2 * math.pi * self.cfg.filter_hz * self.cfg.control_dt)
        self.filtered = self.filtered + alpha * (self.delay[:, 0] - self.filtered)
        self._sync()
        self.sim.data.ctrl[:] = self.filtered
        for _ in range(self.decimation):
            self.sim.step()
        self.sim.forward()
        self._sync()
        reward, components, contact, palm = self._reward(action, old_tip, old_joint_velocity)
        self.previous_action = action
        self.steps += 1
        self.history = torch.cat((self.history[:, 1:], self._frame()[:, None]), dim=1)
        qpos = self.sim.data.qpos
        down = _inverse_rotate(
            self._control_quat(),
            torch.tensor([0.0, 0.0, -1.0], device=self.device).expand(self.n, -1),
        )
        terminated = (
            (palm > 0)
            | (qpos[:, 2] < 0.04)
            | (down[:, 0].abs() > math.sin(math.radians(35)))
            | (down[:, 1].abs() > math.sin(math.radians(30)))
            | (~torch.isfinite(qpos).all(dim=-1))
        )
        if self.cfg.task == "recovery":
            terminated = torch.zeros_like(terminated)
        truncated = self.steps >= round(self.cfg.episode_seconds / self.cfg.control_dt)
        obs, state = self._outputs(tensor)
        if tensor:
            return obs, state, reward, terminated, truncated, components
        reward_np = reward.detach().cpu().numpy().copy()
        terminated_np = terminated.detach().cpu().numpy().copy()
        truncated_np = truncated.detach().cpu().numpy().copy()
        contact_np = contact.detach().cpu().numpy()
        tip_force_np = self._contact_details()[1].detach().cpu().numpy()
        palm_np = palm.detach().cpu().numpy()
        velocity_np = self.sim.data.qvel[:, :3].detach().cpu().numpy()
        control_velocity_np = _inverse_rotate(
            self._control_quat(), self.sim.data.qvel[:, :3]
        ).detach().cpu().numpy()
        position_np = qpos[:, :3].detach().cpu().numpy()
        component_np = {k: v.detach().cpu().numpy() for k, v in components.items()}
        infos = [
            {
                "components": {k: float(v[i]) for k, v in component_np.items()},
                "contacts": contact_np[i].copy(),
                "tip_forces_n": tip_force_np[i].copy(),
                "palm_contact": bool(palm_np[i]),
                "velocity": velocity_np[i].copy(),
                "control_velocity": control_velocity_np[i].copy(),
                "position": position_np[i].copy(),
            }
            for i in range(self.n)
        ]
        return obs, state, reward_np, terminated_np, truncated_np, infos
