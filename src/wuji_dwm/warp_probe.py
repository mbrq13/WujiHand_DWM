"""Batched nominal physical comparison of one Adam direction at several scales."""

from dataclasses import replace
import math
import time

import torch

from .mjlab_env import MjlabVectorEnv, _inverse_rotate


class WarpProgressProbe:
    def __init__(self, actor, cfg, device, scales=(0., 0.25, 0.5, 1.), graph=False,
                 steps=None, anchor_steps=(), combined=False, audit_substeps=False):
        if scales[0] != 0 or sorted(set(scales)) != list(scales) or scales[-1] > 1:
            raise ValueError("probe scales must increase from zero to at most one")
        self.actor, self.scales = actor, tuple(scales)
        cfg = replace(cfg, task="forward", command=(.05, 0., 0.), episode_seconds=20.,
                      domain_randomization=False)
        full_steps = round(cfg.episode_seconds / cfg.control_dt)
        self.steps = full_steps if steps is None else steps
        self.anchor_steps = tuple(anchor_steps)
        if (not 0 < self.steps <= full_steps or tuple(sorted(set(anchor_steps))) != self.anchor_steps
                or any(not 0 <= s <= full_steps - self.steps for s in anchor_steps)):
            raise ValueError("probe windows must fit inside the nominal physical episode")
        self.anchor_count = max(1, len(anchor_steps))
        self.anchors = None
        self.anchor_env = None
        self.audit_substeps = audit_substeps
        self.reference_interactions = 0
        self.reference_seconds = 0.
        self.warmup_interactions = 0
        n = len(scales) * self.anchor_count
        self.env = env = MjlabVectorEnv(n, cfg, seed=33000, device=str(device))
        self.weights = {
            key: p.detach().unsqueeze(0).repeat(len(scales), *([1] * p.ndim))
            for key, p in actor.named_parameters()
        }
        self.fraction = torch.tensor(scales, device=device)
        self.apply = torch.vmap(lambda parameters, obs: torch.func.functional_call(actor, parameters, obs))
        self.memory = {k: getattr(env, k) for k in (
            "target", "filtered", "delay", "previous_action", "command", "steps", "history"
        )}
        self.alive = torch.ones(n, device=device, dtype=torch.bool)
        self.forbidden = torch.zeros(n, device=device, dtype=torch.int32)
        self.position = torch.empty((n, 3), device=device)
        self.action = torch.zeros((n, 20), device=device)
        self.input_graph = self.output_graph = None
        if audit_substeps and graph:
            raise ValueError("substep audits use the eager controller with Warp physics graphs")
        if combined:
            env.capture_control()
        if graph:
            if env.device.type != "cuda" or not env.sim.use_cuda_graph:
                raise RuntimeError("captured physical probe requires Warp CUDA graphs")
            # Warm kernels and torch dispatch on a non-default capture stream.
            stream = torch.cuda.Stream(device=env.device)
            stream.wait_stream(torch.cuda.current_stream(env.device))
            with torch.no_grad(), torch.cuda.stream(stream):
                self._step()
                self._step()
            self.warmup_interactions = 2 * n
            torch.cuda.current_stream(env.device).wait_stream(stream)
            # Warp's already-captured physics runs between these two graphs.
            self.input_graph, self.output_graph = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
            with torch.no_grad(), torch.cuda.graph(self.input_graph, stream=stream):
                self._input()
            with torch.no_grad(), torch.cuda.graph(self.output_graph, stream=stream):
                self._output()

    def _input(self):
        obs = self.env.history.reshape(len(self.scales), self.anchor_count, self.env.obs_dim)
        self.action.copy_(self.env._action(self.apply(self.weights, obs).reshape_as(self.action)))
        self.env._prepare(self.action)

    def _output(self):
        env = self.env
        falls, forbidden = env._progress_result(self.action)
        if self.audit_substeps:
            substep_forbidden, substep_falls = self.substep_status
            forbidden |= substep_forbidden > 0
            falls |= substep_falls
        self.forbidden.add_(self.alive & forbidden)
        self.position.copy_(torch.where(self.alive[:, None], env.sim.data.qpos[:, :3], self.position))
        self.alive.logical_and_(~falls)

    def _step(self):
        self._input()
        self.substep_status = self.env._simulate(audit_substeps=self.audit_substeps)
        self._output()

    def _graph_step(self):
        self.input_graph.replay()
        self.env._simulate()
        self.output_graph.replay()

    def _make_anchors(self, before):
        """Use full physical states and controller memory along the incumbent trajectory."""
        start = time.monotonic()
        if self.anchor_env is None:
            self.anchor_env = MjlabVectorEnv(1, self.env.cfg, seed=33000, device=str(self.env.device))
        env = self.anchor_env
        env.reset(tensor=True)
        snapshots = []
        for step in range(max(self.anchor_steps) + 1):
            if step in self.anchor_steps:
                obs, state = env._outputs(tensor=True)
                snapshots.append((state, obs, env.sim.data.qacc_warmstart.clone(), env.steps.clone()))
            if step < max(self.anchor_steps):
                action = torch.func.functional_call(self.actor, before, env.history.flatten(1))
                env.step(action, tensor=True)
        self.anchors = tuple(torch.cat(items).repeat(len(self.scales), *([1] * (items[0].ndim - 1)))
                             for items in zip(*snapshots))
        self.reference_interactions = max(self.anchor_steps)
        self.reference_seconds = time.monotonic() - start

    @torch.no_grad()
    def compare(self, before, after):
        env = self.env
        self.reference_interactions = 0
        self.reference_seconds = 0.
        for name, weights in self.weights.items():
            fraction = self.fraction.view(-1, *([1] * (weights.ndim - 1)))
            weights.copy_(torch.lerp(before[name], after[name], fraction))
        if self.anchor_steps:
            if self.anchors is None:
                self._make_anchors(before)
            env.restore_states(*self.anchors)
        else:
            env.reset(tensor=True)
        for name, buffer in self.memory.items():
            buffer.copy_(getattr(env, name))
            setattr(env, name, buffer)
        self.alive.fill_(True)
        self.forbidden.zero_()
        first = env.sim.data.qpos[:, :3].clone()
        self.position.copy_(first)
        quat = env._control_quat()
        forward = _inverse_rotate(
            torch.cat((quat[:, :1], -quat[:, 1:]), dim=-1),
            first.new_tensor([1., 0., 0.]).expand_as(first),
        )
        forward[:, 2] = 0
        forward = torch.nn.functional.normalize(forward, dim=-1)
        step = self._step if self.input_graph is None else self._graph_step
        for _ in range(self.steps):
            step()
        distances = ((self.position - first) * forward).sum(-1)
        result = torch.stack((distances.reshape(-1, self.anchor_count).mean(-1),
                              self.forbidden.reshape(-1, self.anchor_count).sum(-1),
                              (~self.alive).reshape(-1, self.anchor_count).any(-1)), dim=-1).cpu().tolist()
        return [dict(scale=scale, distance_m=distance, forbidden_steps=int(forbidden), fell=bool(fell))
                for scale, (distance, forbidden, fell) in zip(self.scales, result)]


class WarpPolicyVerifier:
    """Filter a proposal, then require a complete substep-audited Warp episode."""

    def __init__(self, actor, cfg, device, scales, graph, steps, anchors, combined):
        self.actor, self.cfg, self.device = actor, cfg, device
        self.probe_scales, self.probe_graph = scales, graph
        self.probe_steps, self.probe_anchors, self.probe_combined = steps, anchors, combined
        self.quick = self.full = None

    def invalidate_references(self):
        if self.quick is not None:
            self.quick.anchors = None

    @torch.no_grad()
    def verify(self, prior_actor, prior_optimizer, optimizer):
        probe_start = time.monotonic()
        warmup_interactions = 0
        if self.quick is None:
            self.quick = WarpProgressProbe(
                self.actor, self.cfg, self.device, self.probe_scales, self.probe_graph,
                self.probe_steps, self.probe_anchors, self.probe_combined,
            )
            warmup_interactions = self.quick.warmup_interactions
        proposed = self.actor.state_dict()
        comparisons = self.quick.compare(prior_actor, proposed)
        baseline = comparisons[0]
        valid = [trial for trial in comparisons if math.isfinite(trial["distance_m"])
                 and not trial["fell"] and not trial["forbidden_steps"]]
        best = max(valid, key=lambda trial: trial["distance_m"], default=baseline)
        accepted = best["scale"] > 0 and (
            baseline["fell"] or baseline["forbidden_steps"]
            or not math.isfinite(baseline["distance_m"])
            or best["distance_m"] > baseline["distance_m"] + max(2e-5, 2e-7 * self.quick.steps)
        )
        quick_seconds = time.monotonic() - probe_start
        full_trials = None
        full_seconds = 0.
        verification_steps = (
            self.quick.steps * len(comparisons) * self.quick.anchor_count
            + self.quick.reference_interactions
            + warmup_interactions
        )
        if accepted:
            full_start = time.monotonic()
            if self.full is None:
                self.full = WarpProgressProbe(
                    self.actor, self.cfg, self.device, scales=(0., 1.), audit_substeps=True
                )
            candidate = dict(proposed)
            for name, _ in self.actor.named_parameters():
                candidate[name] = torch.lerp(prior_actor[name], proposed[name], best["scale"])
            full_trials = self.full.compare(prior_actor, candidate)
            incumbent, challenger = full_trials
            accepted = (
                not challenger["fell"] and not challenger["forbidden_steps"]
                and math.isfinite(challenger["distance_m"])
                and (incumbent["fell"] or incumbent["forbidden_steps"]
                     or not math.isfinite(incumbent["distance_m"])
                     or challenger["distance_m"] > incumbent["distance_m"] + 2e-5)
            )
            verification_steps += self.full.steps * len(full_trials)
            full_seconds = time.monotonic() - full_start
        if not accepted:
            self.actor.load_state_dict(prior_actor)
            optimizer.load_state_dict(prior_optimizer)
        elif best["scale"] < 1.0:
            with torch.no_grad():
                for name, param in self.actor.named_parameters():
                    param.copy_(torch.lerp(prior_actor[name], param, best["scale"]))
        return dict(
            physical_update_verified=True, physical_update_accepted=accepted,
            probe_forward_distance_before=baseline["distance_m"],
            probe_forward_distance_candidate=best["distance_m"],
            probe_forbidden_steps_before=baseline["forbidden_steps"],
            probe_forbidden_steps_candidate=best["forbidden_steps"],
            probe_candidates=comparisons,
            probe_selected_scale=best["scale"] if accepted else 0.,
            probe_horizon_control_steps=self.quick.steps,
            probe_anchors=self.quick.anchor_count,
            policy_verification_interactions=verification_steps,
            probe_reference_interactions=self.quick.reference_interactions,
            probe_reference_seconds=self.quick.reference_seconds,
            probe_quick_seconds=quick_seconds - self.quick.reference_seconds,
            probe_full_episode_trials=full_trials,
            probe_full_episode_seconds=full_seconds,
            policy_verification_seconds=time.monotonic() - probe_start,
        )
