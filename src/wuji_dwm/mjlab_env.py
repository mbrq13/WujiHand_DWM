"""Batched physical WUJI simulation through MJLab and MuJoCo Warp.

Physics, controller state, observations, and rewards are batched on the simulation
device. The runner transfers observations to its learner device and keeps replay
storage on CPU.
"""

from __future__ import annotations

import math
import copy
from dataclasses import replace

import mujoco
import numpy as np
import torch
import warp as wp

from mjlab.sim.sim import MujocoCfg, Simulation, SimulationCfg

from .env import MODEL, EnvConfig, WujiEnv, scale_reward_terms
from .models import qmul


def _inverse_rotate(quat: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    imaginary = -quat[..., 1:]
    first = torch.cross(imaginary, vector, dim=-1)
    return vector + 2 * (quat[..., :1] * first + torch.cross(imaginary, first, dim=-1))


@wp.kernel
def _aggregate_ground_contacts(
    nacon: wp.array(dtype=wp.int32), dim: wp.array(dtype=wp.int32),
    dist: wp.array(dtype=wp.float32), pair: wp.array(dtype=wp.vec2i),
    worlds: wp.array(dtype=wp.int32), address: wp.array2d(dtype=wp.int32),
    force: wp.array2d(dtype=wp.float32), kind: wp.array(dtype=wp.int32),
    ground: int, need_force: bool, labels: wp.array2d(dtype=wp.float32),
    tip_force: wp.array2d(dtype=wp.float32),
):
    i = wp.tid()
    if i >= nacon[0] or dim[i] <= 0 or not dist[i] <= 0.0:
        return
    w = worlds[i]
    if w < 0 or w >= labels.shape[0]:
        return
    a, b = pair[i][0], pair[i][1]
    if a != ground and b != ground:
        return
    geom = wp.where(a == ground, b, a)
    if geom < 0 or geom >= kind.shape[0]:
        return
    k = kind[geom]
    if need_force or k >= 5:
        wp.atomic_add(labels, w, k, 1.0)
    if need_force and k < 5 and dim[i] == 3:
        f = float(0.0)
        for j in range(address.shape[1]):
            row = address[i, j]
            if row >= 0:
                f += force[w, wp.min(row, force.shape[1] - 1)]
        wp.atomic_add(tip_force, w, k, wp.max(f, 0.0))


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
        self.reference = WujiEnv(
            replace(cfg, domain_randomization=False) if cfg.crawl_phase else cfg, seed=seed
        )
        self.rng = np.random.default_rng(seed)
        self.reset_rng = (
            torch.Generator(device=self.device).manual_seed(seed) if cfg.device_reset_rng else None
        )
        self.fixed_command = torch.tensor(cfg.command, dtype=torch.float32, device=self.device)
        self.command_low = self.fixed_command.new_tensor([0., -0.16, -0.45])
        self.command_width = self.fixed_command.new_tensor([0.16, 0.32, 0.90])
        self.model = (
            copy.deepcopy(self.reference.model)
            if cfg.crawl_phase
            else mujoco.MjModel.from_xml_path(str(MODEL))
        )
        if cfg.crawl_phase:
            from .crawl import domain_bounds

            self.order = torch.as_tensor(self.reference.order, device=device)
            self.rotation = self.fixed_command.new_tensor(self.reference.rotation)
            self.bounds = tuple(self.fixed_command.new_tensor(x) for x in domain_bounds(cfg))
            self.params = self.fixed_command.new_tensor(self.reference.params).repeat(n, 1)
            self.footprint_ref = None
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
            fields = ("geom_friction", "actuator_gainprm", "actuator_biasprm")
            if cfg.crawl_phase:
                from .crawl import DOMAIN_FIELDS

                fields += DOMAIN_FIELDS + (
                    "body_subtreemass",
                    "dof_invweight0",
                    "body_invweight0",
                    "actuator_acc0",
                )
            self.sim.expand_model_fields(fields)
            if cfg.crawl_phase:
                self.domain = {k: getattr(self.sim.model, k) for k in DOMAIN_FIELDS}
                self.base_domain = {k: self.sim.get_default_field(k) for k in DOMAIN_FIELDS}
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
        kind = np.full(self.model.ngeom, 6, dtype=np.int32)
        kind[self.model.geom_bodyid == self.palm_body] = 5
        kind[self.reference.tip_geoms] = np.arange(5)
        self._contact_kind = wp.array(kind, device=self.sim.wp_device)
        self._down = torch.tensor([0., 0., -1.], device=self.device).expand(self.n, -1)
        self.nominal_tips = torch.as_tensor(
            self.reference.nominal_tips, dtype=torch.float32, device=self.device
        )
        self.footprint_axes = self.nominal_tips.new_tensor(cfg.footprint_axes)
        if cfg.pad_tilt_weight:
            self.pad_axes = self.nominal_tips.new_tensor(self.reference.pad_axes)
        self.obs_dim = self.reference.obs_dim
        self.state_dim = self.reference.state_dim
        self._control_graph = None
        self.reset(tensor=True)

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @property
    def commands(self) -> np.ndarray:
        return self.command.detach().cpu().numpy()

    def _sample_commands(self, count: int) -> torch.Tensor:
        if self.cfg.task in {"standing", "recovery"}:
            return self.fixed_command.new_zeros(count, 3)
        if self.cfg.task == "forward":
            return self.fixed_command.expand(count, 3).clone()
        if self.reset_rng is not None:
            return self.command_low + self.command_width * torch.rand(
                count, 3, device=self.device, generator=self.reset_rng
            )
        arr = self.rng.uniform([0, -0.16, -0.45], [0.16, 0.16, 0.45], (count, 3))
        return torch.as_tensor(arr, dtype=torch.float32, device=self.device)

    def _sample_physical_parameters(self, ids: torch.Tensor) -> None:
        if not ids.numel():
            return
        if not self.cfg.domain_randomization:
            self.friction_scale[ids] = 0.88 if self.cfg.crawl_phase else 1
            self.gain_scale[ids] = 1
            return
        count = ids.numel()
        for scale, (lo, hi) in ((self.friction_scale, self.cfg.friction_range),
                                (self.gain_scale, self.cfg.gain_range)):
            if self.reset_rng is None:
                scale[ids] = torch.as_tensor(self.rng.uniform(lo, hi, count),
                                             dtype=torch.float32, device=self.device)
            else:
                scale[ids] = lo + (hi - lo) * torch.rand(
                    count, device=self.device, generator=self.reset_rng
                )
        if self.cfg.crawl_phase:
            low, high = self.bounds
            noise = (
                torch.rand(count, len(low), device=self.device, generator=self.reset_rng)
                if self.reset_rng is not None
                else low.new_tensor(self.rng.random((count, len(low))))
            )
            self.params[ids] = low + noise * (high - low)
        self._apply_physics(ids)

    def _apply_physics(self, ids):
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

        if self.cfg.crawl_phase:
            from .crawl import apply_domain

            self.sim.model.geom_friction[ids[:, None], self.tip_geoms[None, :], 1:] = (
                self.default_geom_friction[self.tip_geoms, 1:]
            )
            self.sim.model.geom_friction[ids[:, None], self.tip_geoms[None, :], 0] = (
                self.friction_scale[ids, None]
            )
            apply_domain(
                self.domain,
                self.base_domain,
                self.params,
                self.rotation,
                self.cfg.crawl_phase == "adapt",
            )
            if (
                self.cfg.crawl_phase == "adapt"
                or self.cfg.palm_com_radius_m
                or tuple(self.cfg.palm_mass_range) != (1.0, 1.0)
            ):
                from mujoco_warp import SetConstGroup

                with wp.ScopedStream(self._torch_stream()):
                    self.sim.recompute_constants(SetConstGroup.ALL)

    def set_command(self, command, ids=slice(None)):
        self.command[ids] = torch.as_tensor(command, device=self.device, dtype=self.command.dtype)
        self.history[ids, -1, -3:] = self.command[ids]
        self.phase[ids] = 0
        self.lift_ema[ids] = 0
        self.had_contact[ids] = 0

    def _observation(self):
        frames = self.history.flatten(1)
        return frames[:, self.order] if self.cfg.crawl_phase else frames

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

    def _contact_details(self, need_force=True):
        data = self.sim.wp_data
        c = data.contact
        labels = torch.zeros((self.n, 7), device=self.device)
        tip_force = torch.zeros((self.n, 5), device=self.device)
        wp.launch(
            _aggregate_ground_contacts, dim=c.dim.shape[0], device=self.sim.wp_device,
            stream=self._torch_stream(), inputs=[
                data.nacon, c.dim, c.dist, c.geom, c.worldid, c.efc_address,
                data.efc.force, self._contact_kind, self.ground_id, need_force,
                wp.from_torch(labels), wp.from_torch(tip_force),
            ],
        )
        labels.clamp_(0, 1)
        return labels[:, :5], tip_force, labels[:, 5], labels[:, 6]

    def _torch_stream(self):
        return wp.stream_from_torch(torch.cuda.current_stream(self.device)) if self.device.type == "cuda" else None

    def _contacts(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tip, _, palm, other = self._contact_details()
        return tip, palm, other

    def _frame(self) -> torch.Tensor:
        qpos = self.sim.data.qpos
        quat = qpos[:, 3:7]
        gravity = _inverse_rotate(
            quat, self._down
        )
        angular = self.sim.data.qvel[:, 3:6]
        if self.cfg.crawl_phase:
            angular = angular + self.params[:, 8:]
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

    def _state(self, contacts=None) -> torch.Tensor:
        contact, tip_force, palm, other = self._contact_details() if contacts is None else contacts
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
                *(
                    (self.sim.data.qfrc_actuator[:, 6:], self._observation())
                    if self.cfg.crawl_phase
                    else ()
                ),
            ),
            dim=-1,
        )

    def _outputs(self, tensor=False):
        if tensor:
            return self._observation().clone(), self._state()
        obs = self._observation().detach().cpu().numpy().copy()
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
        if not self.cfg.crawl_phase:
            self.command = self._sample_commands(self.n)
        self.phase = torch.zeros(self.n, dtype=torch.float32, device=self.device)
        self.lift_ema = torch.zeros((self.n, 5, 2), dtype=torch.float32, device=self.device)
        self.had_contact = torch.zeros((self.n, 5), dtype=torch.float32, device=self.device)
        self.steps = torch.zeros(self.n, dtype=torch.int32, device=self.device)
        self.friction_scale = torch.ones(self.n, dtype=torch.float32, device=self.device)
        self.gain_scale = torch.ones(self.n, dtype=torch.float32, device=self.device)
        self._sample_physical_parameters(torch.arange(self.n, device=self.device))
        if self.cfg.crawl_phase:
            self.command = self._sample_commands(self.n)
        self.sim.forward()
        self._sync()
        self.history = self._frame()[:, None].repeat(1, self.cfg.history, 1)
        return self._outputs(tensor)

    def restore_states(self, state: torch.Tensor, obs: torch.Tensor, warmstart=None, steps=None):
        """Restore a replay batch without staging physical/controller state on CPU."""
        from .models import StateLayout

        if self.cfg.crawl_phase:
            raise ValueError("crawl requires a full snapshot including domain and footprint")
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
            self._apply_physics(ids)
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
        if self.cfg.crawl_phase:
            memory["params"] = self.params.cpu().numpy().copy()
            if self.footprint_ref is not None:
                memory["footprint_ref"] = self.footprint_ref.cpu().numpy().copy()
        result = {"physical": physical, "memory": memory, "rng": self.rng.bit_generator.state}
        if self.reset_rng is not None:
            result["device_reset_rng"] = self.reset_rng.get_state()
        return result

    def restore(self, snapshot, tensor=False):
        self.sim.reset()
        for name, values in snapshot["physical"].items():
            getattr(self.sim.data, name)[:] = torch.as_tensor(values, device=self.device)
        if self.cfg.crawl_phase:
            self.footprint_ref = None
        for name, values in snapshot["memory"].items():
            setattr(self, name, torch.as_tensor(values, device=self.device))
        self.rng.bit_generator.state = snapshot["rng"]
        if self.reset_rng is not None and "device_reset_rng" in snapshot:
            self.reset_rng.set_state(snapshot["device_reset_rng"].clone())
        if self.cfg.domain_randomization:
            ids = torch.arange(self.n, device=self.device)
            self._apply_physics(ids)
        self.sim.forward()
        self._sync()
        return self._outputs(tensor)

    def reset_done(self, done: np.ndarray, tensor=False, skip_empty=False):
        ids = torch.where(torch.as_tensor(done, device=self.device))[0]
        if skip_empty and not ids.numel():
            return None
        if ids.numel():
            self.sim.reset(ids)
            self.sim.data.qpos[ids[:, None], self.qidx[None, :]] = self.reference_q
            self.target[ids] = self.nominal_q
            self.filtered[ids] = self.nominal_q
            self.delay[ids] = self.nominal_q
            self.previous_action[ids] = 0
            self.sim.data.ctrl[ids] = self.nominal_q
            if not self.cfg.crawl_phase:
                self.command[ids] = self._sample_commands(ids.numel())
            self.phase[ids] = 0
            self.lift_ema[ids] = 0
            self.had_contact[ids] = 0
            self.steps[ids] = 0
            self._sample_physical_parameters(ids)
            if self.cfg.crawl_phase:
                self.command[ids] = self._sample_commands(ids.numel())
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
        gravity = _inverse_rotate(quat, self._down)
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
        ref = self.nominal_tips
        if self.cfg.crawl_phase:
            if self.footprint_ref is None:
                self.footprint_ref = tips.clone()
            ref = self.footprint_ref
        footprint = self.cfg.footprint_weight * torch.sum(
            (tips - ref) ** 2 * self.footprint_axes,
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
            if self.cfg.crawl_phase:
                data = self.sim.data
                dv = data.cvel[:, self.tip_bodies] - data.cvel[:, self.palm_body, None]
                radius = (
                    data.site_xpos[:, self.tip_sites] - data.subtree_com[:, self.palm_body, None]
                )
                tip_v = _inverse_rotate(
                    quat[:, None].expand(-1, 5, -1),
                    dv[..., 3:] + torch.linalg.cross(dv[..., :3], radius),
                )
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
            components["direction"] = self.cfg.direction_weight * torch.sum(
                swing_gate * torch.clamp(-direction, min=0), dim=-1
            )
            components["vertical_velocity"] = -2 * local_v[:, 2] ** 2
            components["roll_pitch_rate"] = -0.05 * torch.sum(local_w[:, :2] ** 2, dim=-1)
        if self.cfg.body_tilt_weight:
            tolerance = max(1e-7, math.sin(math.radians(self.cfg.body_tilt_tolerance_deg)))
            excess = (gravity[:, :2].norm(dim=-1) - tolerance).clamp(min=0)
            components["body_orientation"] = -self.cfg.body_tilt_weight * excess.square()
        if self.cfg.pad_tilt_weight:
            rotations = self.sim.data.xmat[:, self.tip_bodies]
            elevation_sine = (rotations[:, :, 2, :] * self.pad_axes).sum(-1)
            cutoff = math.sin(math.radians(self.cfg.pad_max_elevation_deg))
            excess = (elevation_sine - cutoff).clamp(min=0)
            load = (tip_force / self.cfg.pad_load_scale_n).clamp(max=1)
            components["pad_orientation"] = -self.cfg.pad_tilt_weight * (load * excess.square()).sum(-1)
        scale_reward_terms(components, self.cfg.extra_regularization_scale, self.cfg.reward_term_scales)
        reward = self.cfg.control_dt * sum(components.values())
        return reward, components, (contact, tip_force, palm, other)

    def _action(self, actions):
        action = torch.as_tensor(actions, dtype=torch.float32, device=self.device)
        if action.shape != (self.n, 20):
            raise ValueError(f"expected actions {(self.n, 20)}, got {tuple(action.shape)}")
        return torch.clamp(action, -self.cfg.action_limit, self.cfg.action_limit)

    def _prepare(self, action):
        self.target.copy_(torch.clamp(
            self.target + self.cfg.action_scale * torch.tanh(action),
            self.limits[:, 0],
            self.limits[:, 1],
        ))
        self.delay.copy_(torch.cat((self.delay[:, 1:], self.target[:, None]), dim=1))
        alpha = 1 - math.exp(-2 * math.pi * self.cfg.filter_hz * self.cfg.control_dt)
        self.filtered.copy_(self.filtered + alpha * (self.delay[:, 0] - self.filtered))
        self.sim.data.ctrl.copy_(self.filtered)

    def _simulate(self, *, audit_substeps=False):
        with wp.ScopedStream(self._torch_stream()):
            if self._control_graph is not None and not audit_substeps:
                wp.capture_launch(self._control_graph)
                return
            if audit_substeps:
                forbidden = torch.zeros(self.n, dtype=torch.int32, device=self.device)
                falls = torch.zeros_like(forbidden, dtype=torch.bool)
            for _ in range(self.decimation):
                self.sim.step()
                if audit_substeps:
                    _, _, palm, other = self._contact_details(need_force=False)
                    forbidden += (palm > 0) | (other > 0)
                    falls |= self._terminated(palm)
            self.sim.forward()
            if audit_substeps:
                return forbidden, falls

    def capture_control(self):
        """Record a single Warp graph for all substeps of a control transition."""
        import mujoco_warp as mjwarp

        if not self.sim.use_cuda_graph:
            raise RuntimeError("captured control requires Warp CUDA graphs")
        with wp.ScopedDevice(self.sim.wp_device), wp.ScopedCapture() as capture:
            for _ in range(self.decimation):
                mjwarp.step(self.sim.wp_model, self.sim.wp_data)
            mjwarp.forward(self.sim.wp_model, self.sim.wp_data)
        self._control_graph = capture.graph

    def _observation_step(self, action):
        self.previous_action.copy_(action)
        self.steps += 1
        self.history.copy_(torch.cat((self.history[:, 1:], self._frame()[:, None]), dim=1))

    def _terminated(self, palm):
        qpos = self.sim.data.qpos
        down = _inverse_rotate(self._control_quat(), self._down)
        if self.cfg.paper_termination:
            attitude_lost = (
                (down[:, 1].abs() > -down[:, 2] * math.tan(math.radians(35)))
                | (down[:, 0].abs() > math.sin(math.radians(30)))
            )
        else:
            attitude_lost = (
                (qpos[:, 2] < 0.04)
                | (down[:, 0].abs() > math.sin(math.radians(35)))
                | (down[:, 1].abs() > math.sin(math.radians(30)))
            )
        terminated = (palm > 0) | attitude_lost | (~torch.isfinite(qpos).all(dim=-1))
        return torch.zeros_like(terminated) if self.cfg.task == "recovery" else terminated

    def step_progress(self, actions):
        """Physical forward, shared controller and safety checks for nominal line search."""
        action = self._action(actions)
        self._prepare(action)
        self._simulate()
        return self._progress_result(action)

    def _progress_result(self, action):
        _, _, palm, other = self._contact_details(need_force=False)
        self._observation_step(action)
        return self._terminated(palm), (palm > 0) | (other > 0)

    def step(self, actions: np.ndarray, tensor=False, *, audit_substeps=False):
        action = self._action(actions)
        old_tip = self._tip_v()
        old_joint_velocity = self.sim.data.qvel[:, 6:].clone()
        self._prepare(action)
        substeps = self._simulate(audit_substeps=audit_substeps)
        reward, components, contacts = self._reward(action, old_tip, old_joint_velocity)
        if audit_substeps:
            components["forbidden_substeps"] = substeps[0]
        self._observation_step(action)
        terminated = self._terminated(contacts[2])
        if audit_substeps:
            terminated |= substeps[1]
        truncated = self.steps >= round(self.cfg.episode_seconds / self.cfg.control_dt)
        obs, state = self._observation().clone(), self._state(contacts)
        if tensor:
            return obs, state, reward, terminated, truncated, components
        reward_np = reward.detach().cpu().numpy().copy()
        terminated_np = terminated.detach().cpu().numpy().copy()
        truncated_np = truncated.detach().cpu().numpy().copy()
        obs, state = obs.detach().cpu().numpy(), state.detach().cpu().numpy()
        contact_np, tip_force_np, palm_np, _ = (x.detach().cpu().numpy() for x in contacts)
        velocity_np = self.sim.data.qvel[:, :3].detach().cpu().numpy()
        control_velocity_np = _inverse_rotate(
            self._control_quat(), self.sim.data.qvel[:, :3]
        ).detach().cpu().numpy()
        position_np = self.sim.data.qpos[:, :3].detach().cpu().numpy()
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
