"""Adapted from HybridRobotics/supermimic (Apache-2.0), commit 5fb92297.

Original implementation is retained apart from formatting and package placement.
See THIRD_PARTY_NOTICES.md and LICENSE.
"""

from dataclasses import dataclass

import torch
from tensordict import TensorDict


@dataclass(frozen=True)
class FieldSpec:
    dim: int = 0  # 0 = scalar (no trailing axis); >0 = vector with trailing dim
    dtype: torch.dtype = torch.float32

    def shape(self, num_envs: int, buffer_size: int) -> tuple[int, ...]:
        return (num_envs, buffer_size, self.dim) if self.dim else (num_envs, buffer_size)


class ReplayBuffer:
    """Per-env circular buffer over a TensorDict, with env-stratified window sampling."""

    def __init__(
        self,
        schema: dict[str, FieldSpec],
        buffer_size: int,
        num_envs: int,
        device: str = "cpu",
    ):
        if not {"terminated", "truncated"} <= schema.keys():
            raise ValueError("schema needs 'terminated' and 'truncated'")
        self.num_transitions = 0
        self.buffer_size = buffer_size
        self.num_envs = num_envs
        self.device = device
        self._step = 0
        self._lane_counts = None
        self._contact_pools = {}
        self._storage = TensorDict(
            {
                name: torch.zeros(
                    spec.shape(num_envs, buffer_size), dtype=spec.dtype, device=device
                )
                for name, spec in schema.items()
            },
            batch_size=[num_envs, buffer_size],
        )

    def insert(self, td: TensorDict) -> None:
        if td.batch_size != torch.Size([self.num_envs]):
            raise ValueError(
                f"insert expects batch_size=[{self.num_envs}], got {list(td.batch_size)}"
            )
        if set(td.keys()) != set(self._storage.keys()):
            raise ValueError("schema mismatch")
        self._storage[:, self._step] = td
        self._step = (self._step + 1) % self.buffer_size
        self.num_transitions = min(self.buffer_size, self.num_transitions + 1)
        if self._lane_counts is not None:
            self._lane_counts.add_(1).clamp_(max=self.buffer_size)
            self._lane_countdown -= 1
            if not self._lane_countdown:
                self._lane_counts = None
        self._contact_pools.clear()

    def restore(self, storage, count, step, lane_counts=None, *, migrate=False):
        old_envs, old_slots = storage.batch_size
        if not migrate:
            if old_envs != self.num_envs or old_slots > self.buffer_size:
                raise ValueError("replay shape changed without migration")
            for field in self._storage.keys():
                self._storage[field][:, :old_slots].copy_(storage[field])
            self._step, self.num_transitions = step, count
            self._lane_counts = lane_counts.to(self.device, copy=True) if lane_counts is not None else None
            if self._lane_counts is not None:
                self._lane_countdown = self.buffer_size - int(self._lane_counts.min())
            return
        common = min(old_envs, self.num_envs)
        keep = min(count, self.buffer_size)
        if not keep:
            return
        start = (step - keep) % old_slots if count == old_slots else count - keep
        first = min(keep, old_slots - start)
        for field in self._storage.keys():
            self._storage[field][:common, :first].copy_(storage[field][:common, start:start + first])
            self._storage[field][:common, first:keep].copy_(storage[field][:common, :keep - first])
        self._step, self.num_transitions = keep % self.buffer_size, keep
        if common < self.num_envs or lane_counts is not None:
            self._lane_counts = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
            self._lane_counts[:common] = keep if lane_counts is None else lane_counts[:common].clamp(max=keep)
            self._lane_countdown = self.buffer_size - int(self._lane_counts.min())
            if not self._lane_countdown:
                self._lane_counts = None

    def _oldest_ages(self):
        if self._lane_counts is None:
            return 0
        return (self.num_transitions - self._lane_counts)[:, None]

    def sample_contact_stratified(self, sequence_length: int, batch_size: int, layout):
        """Draw valid windows across stable, liftoff, touchdown, forbidden, and fall events.

        Pools are built once per replay snapshot. Done transitions can be the final
        element of a window, but a reset can never occur inside it.
        """
        L, E, T, n = sequence_length, self.num_envs, self.buffer_size, self.num_transitions
        if L > T:
            raise ValueError(f"sequence_length {L} exceeds buffer_size {T}")
        if n < L:
            raise RuntimeError(f"insufficient replay for sequence length {L}")
        if not {"state", "next_state", "action"} <= set(self._storage.keys()):
            raise ValueError("contact sampling needs state, next_state and action")
        key = (L, layout.dim, layout.contact.start)
        if key not in self._contact_pools:
            base = self._step if n == T else 0
            slots = (base + torch.arange(T, device=self.device)) % T
            ended = (self._storage["terminated"] | self._storage["truncated"])[:, slots]
            c = torch.cat([ended.new_zeros(E, 1), ended.long().cumsum(1)], dim=1)
            ages = torch.arange(T, device=self.device)
            valid = torch.zeros((E, T), dtype=torch.bool, device=self.device)
            valid[:, : T - L + 1] = (
                (ages[: T - L + 1] + L <= n)
                & (ages[: T - L + 1] >= self._oldest_ages())
                & (c[:, L - 1 : T] == c[:, : T - L + 1])
            )
            before = (self._storage["state"][:, slots, layout.contact] > 0.5) & (
                self._storage["state"][:, slots, layout.tip_force] >= 0.15
            )
            after = (self._storage["next_state"][:, slots, layout.contact] > 0.5) & (
                self._storage["next_state"][:, slots, layout.tip_force] >= 0.15
            )
            liftoff_step = (before & ~after).any(-1)
            touchdown_step = (~before & after).any(-1)
            forbidden_step = (
                self._storage["next_state"][..., layout.palm_contact.start : layout.other_contact.stop][:, slots] > 0.5
            ).any(-1)
            def present(event):
                window = torch.zeros_like(valid)
                for offset in range(L):
                    window[:, : T - offset] |= event[:, offset:]
                return window
            fall = torch.zeros_like(valid)
            fall[:, : T - L + 1] = ended[:, L - 1 :]
            fall &= valid
            touchdown = valid & present(touchdown_step) & ~fall
            liftoff = valid & present(liftoff_step) & ~fall & ~touchdown
            forbidden = valid & present(forbidden_step) & ~fall & ~touchdown & ~liftoff
            stable = valid & ~(fall | touchdown | liftoff | forbidden)
            pools = [torch.nonzero(mask) for mask in (stable, liftoff, touchdown, forbidden, fall)]
            if not any(len(pool) for pool in pools):
                raise RuntimeError("no valid contact windows")
            self._contact_pools[key] = (base, pools)
        base, pools = self._contact_pools[key]
        fractions = (0.30, 0.25, 0.25, 0.10, 0.10)
        counts = [int(batch_size * f) for f in fractions]
        counts[0] += batch_size - sum(counts)
        selected = []
        for count, pool in zip(counts, pools):
            if count and len(pool):
                selected.append(pool[torch.randint(len(pool), (count,), device=self.device)])
        missing = batch_size - sum(len(x) for x in selected)
        if missing:
            available = torch.cat([pool for pool in pools if len(pool)])
            selected.append(available[torch.randint(len(available), (missing,), device=self.device)])
        pairs = torch.cat(selected)
        pairs = pairs[torch.randperm(batch_size, device=self.device)]
        slots = (base + pairs[:, 1, None] + torch.arange(L, device=self.device)) % T
        return self._storage[pairs[:, 0, None], slots]

    def sample_causal(
        self, sequence_length: int, batch_size: int
    ) -> tuple[TensorDict, torch.Tensor]:
        """Sample a window of ``L`` frames ENDING at a uniformly-drawn filled frame.

        The newest frame (index ``-1``) is the sampled "current" state — drawn like
        a 1-step ``sample``, so its distribution is independent of ``L``. Preceding
        slots hold the current frame's real in-episode predecessors; slots before
        the episode start (a stored ``terminated``/``truncated``) or before the
        oldest filled frame are clamped to the first in-episode frame, matching the
        real-sim history ring's reset padding.

        Returns ``(window, padded)``: the ``(B, L)`` window and a ``(B, L)`` bool
        mask that is ``True`` on the clamp-padded slots, so the caller can noise the
        oldest real frame once and share that realization across them.
        """
        L, B, E, T = sequence_length, batch_size, self.num_envs, self.buffer_size
        dev, n = self.device, self.num_transitions
        if L > T:
            raise ValueError(f"sequence_length {L} exceeds buffer_size {T}")
        if n < 1:
            raise RuntimeError("sample_causal on empty buffer")
        base = self._step if n == T else 0
        if self._lane_counts is None:
            env_idx = torch.randint(E, (B,), device=dev)
            current_age = torch.randint(n, (B,), device=dev)
            oldest = 0
        else:
            env_idx = torch.multinomial((self._lane_counts > 0).float(), B, replacement=True)
            local_count = self._lane_counts[env_idx]
            oldest = (n - local_count)[:, None]
            current_age = oldest[:, 0] + (torch.rand(B, device=dev) * local_count).long()
        ages = current_age[:, None] + (torch.arange(L, device=dev) - (L - 1))  # (B, L), newest last
        ended = (self._storage["terminated"] | self._storage["truncated"])[
            env_idx[:, None], (base + ages.clamp(min=0)) % T
        ]
        # Reachable = contiguous in-episode suffix ending at the (always-valid) newest
        # frame; a stored done at an earlier slot ends the prior episode there.
        valid = (ages >= oldest) & ~ended.bool()
        valid[:, -1] = True
        reachable = torch.cummin(valid.flip(-1).int(), dim=-1).values.flip(-1).bool()
        first_age = torch.where(reachable, ages, current_age[:, None]).amin(dim=-1, keepdim=True)
        slot = (base + torch.where(reachable, ages, first_age)) % T
        return self._storage[env_idx[:, None], slot], ~reachable

    def sample(self, sequence_length: int, batch_size: int) -> TensorDict:
        L, B, E, T = sequence_length, batch_size, self.num_envs, self.buffer_size
        dev, n = self.device, self.num_transitions
        if L > T:
            raise ValueError(f"sequence_length {L} exceeds buffer_size {T}")
        if n < L:
            raise RuntimeError(f"no valid sequences L={L} n={n}")
        # Index by age (0 = oldest filled, n-1 = newest); slot = (base + age) % T.
        # In age-space windows are linear, so wrap and warm-up collapse into one predicate.
        base = self._step if n == T else 0
        if L == 1:
            if self._lane_counts is None:
                env_idx = torch.randint(E, (B,), device=dev)
                age = torch.randint(n, (B,), device=dev)
            else:
                env_idx = torch.multinomial((self._lane_counts > 0).float(), B, replacement=True)
                sizes = self._lane_counts[env_idx]
                age = n - sizes + (torch.rand(B, device=dev) * sizes).long()
            return self._storage[env_idx[:, None], ((base + age) % T)[:, None]]
        ages = torch.arange(T, device=dev)
        ended = (self._storage["terminated"] | self._storage["truncated"])[
            :, (base + ages) % T
        ].long()
        # Interior [a, a+L-2] is done-free iff c[a+L-1] == c[a] (c is cumsum with leading 0).
        c = torch.cat([ended.new_zeros(E, 1), ended.cumsum(1), ended.new_zeros(E, L - 1)], dim=1)
        valid = (c[:, L - 1 : L - 1 + T] == c[:, :T]) & (ages + L - 1 < n) & (ages >= self._oldest_ages())
        csum = valid.cumsum(dim=1, dtype=torch.long)
        total = csum[:, -1]
        if not (total > 0).any():
            raise RuntimeError(f"no valid sequences L={L} n={n}")
        env_idx = torch.multinomial((total > 0).float(), B, replacement=True)
        u = (torch.rand(B, device=dev) * total[env_idx].float()).long()
        age_start = torch.searchsorted(csum[env_idx], u[:, None], right=True).squeeze(-1)
        storage_idx = (base + age_start[:, None] + torch.arange(L, device=dev)) % T
        return self._storage[env_idx[:, None], storage_idx]
