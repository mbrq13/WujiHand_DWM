"""Recompute historical predictions and paired root-cluster resampling from NPZ windows."""

from probe import *
from wuji_dwm.experience import HistoricalReplay
from wuji_dwm.models import Dynamics, StateLayout
from wuji_dwm.kinematics import DifferentiableFingertips
from wuji_dwm.offline import measure_rollouts
import csv, hashlib

torch.set_num_threads(2)
run = O / "runs/wuji-compiled-v1"
c = read(run / "config.json")["config"]
ec = EnvConfig(**c["env"])
env = WujiEnv(ec)
m = Dynamics(
    StateLayout(delay_steps=ec.delay_steps),
    DifferentiableFingertips(env.model, env.tip_sites),
    tuple(c["model_hidden"]),
    ec.control_dt,
    ec.action_scale,
    ec.filter_hz,
    reward_version=ec.reward,
    control_offset=env.control_offset,
    geometry_features=c["wm_geometry_features"],
    action_limit=ec.action_limit,
).eval()
limits = torch.tensor(env.limits, dtype=torch.float32)


def labels(src):
    # Mirror HistoricalReplay.sample exactly, using a separate generator for row IDs.
    rng = np.random.default_rng(1729)
    ids = rng.choice(len(src.blocks), 256, p=src.probabilities)
    u = []
    for i in np.unique(ids):
        pairs = src.pairs[i]
        t, lane = pairs[rng.integers(len(pairs), size=int((ids == i).sum()))].T
        with np.load(src.blocks[i]) as d:
            u.extend(
                zip(
                    d["root_seed"][t, lane],
                    d["episode_id"][t, lane],
                    d["step"][t, lane],
                    d["state"][t, lane],
                )
            )
    return u


rng = np.random.default_rng(20261226)
summary = []
detail = []
checks = []
with torch.no_grad():
    for dataset in ["motor_h100_v2_verified", "motor_cpu_v1", "correlated_cpu_v1"]:
        path = O / "research" / dataset
        for H in (1, 4, 8, 16, 32):
            src = HistoricalReplay(path, H, split=1, seed=1729)
            tags = labels(src)
            s = src.sample(256)
            assert np.array_equal(np.stack([t[3] for t in tags]), s["state"][:, 0].numpy())
            for name in ["initial", "best", "final"]:
                cp = torch.load(
                    run / f"checkpoints/{name}_checkpoint.pt",
                    map_location="cpu",
                    weights_only=False,
                    mmap=True,
                )
                m.load_state_dict(cp["dynamics"])
                result = measure_rollouts(m, {H: s}, limits)[str(H)]
                ref = read(O / f"paper_audit/{name}_prediction.json")[dataset][str(H)]
                checks.append(dict(data=dataset, H=H, model=name, **result))
                for key in [
                    "base_velocity_m_s",
                    "persistence_base_velocity_m_s",
                    "contact_switch_velocity_error_m_s",
                    "force_rmse_n",
                    "contact_brier",
                    "contact_switch_windows",
                ]:
                    assert np.isclose(result[key], ref[key], atol=1e-6), (
                        H,
                        name,
                        key,
                        result[key],
                        ref[key],
                    )
            x = s["state"][:, 0]
            for a in s["action"].unbind(1):
                x = m(x, a, limits)
            vel = s["next_state"][:, -1, 27:30]
            err = lambda u: 1000 * (u[:, 27:30] - vel).norm(dim=-1).numpy()
            ep, em = err(s["state"][:, 0]), err(x)
            diff = em - ep
            roots, idx = np.unique([t[0] for t in tags], return_inverse=True)
            n = len(roots)
            ks = rng.integers(n, size=(5000, n))
            draws = np.bincount(idx, diff)[ks].sum(1) / np.bincount(idx)[ks].sum(1)
            lo, hi = np.percentile(draws, [2.5, 97.5])
            summary.append([dataset, H, n, len(set(t[:3] for t in tags)), np.mean(diff), lo, hi])
            detail.extend([[dataset, H, *t[:3], a, b] for t, a, b in zip(tags, em, ep)])
            print(summary[-1], flush=True)
for file, head, rows in [
    ("clusters", "data H roots unique mean_mm_s low high", summary),
    ("paired", "data H root episode step model_mm_s persistence_mm_s", detail),
]:
    with (V / f"tables/{file}.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(head.split())
        w.writerows(rows)
save("models.json", checks)
