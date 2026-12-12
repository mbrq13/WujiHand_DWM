"""Batched nominal physical comparison of one Adam direction at several scales."""

from dataclasses import replace

import torch

from .mjlab_env import MjlabVectorEnv, _inverse_rotate


class WarpProgressProbe:
    def __init__(self, actor, cfg, device, scales=(0., 0.25, 0.5, 1.), graph=False,
                 steps=None, anchor_steps=(), combined=False):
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
        self.forbidden.add_(self.alive & forbidden)
        self.position.copy_(torch.where(self.alive[:, None], env.sim.data.qpos[:, :3], self.position))
        self.alive.logical_and_(~falls)

    def _step(self):
        self._input()
        self.env._simulate()
        self._output()

    def _graph_step(self):
        self.input_graph.replay()
        self.env._simulate()
        self.output_graph.replay()

    def _make_anchors(self, before):
        """Use full physical states and controller memory along the incumbent trajectory."""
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

    @torch.no_grad()
    def compare(self, before, after):
        env = self.env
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
