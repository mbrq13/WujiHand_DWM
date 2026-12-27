"""Small CPU checks. All weights belong to the local project. No optimizer steps."""

import os, json
from pathlib import Path
import numpy as np
import torch, mujoco as mj
from wuji_dwm.env import WujiEnv, EnvConfig
from wuji_dwm.cli import load_actor
from wuji_dwm.crawl_dwm import physical_state, CrawlDynamics, Actor, load_config
from wuji_dwm.locomotion_quality import fixed_config
import audit_crawl as ac

V = Path(__file__).resolve().parents[1]
os.chdir(V.parents[1])
O = Path("outputs")
P = V / "provenance"
torch.set_num_threads(1)
base = O / "crawl/crawl-43-yaw-pilot-base"
cfg = load_config("crawl_base")


def save(name, d):
    (P / name).write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")


def read(f):
    return json.loads(f.read_text())


def audit():
    r = read(base / "eval_cpu_best/report.json")
    repeat = read(V / "build/replay/report.json")
    for k in ["fixed", "randomized"]:
        assert r[k] == repeat[k]
        x = np.load(base / f"eval_cpu_best/{k}.npz")
        y = np.load(V / f"build/replay/{k}.npz")
        assert all(
            np.array_equal(x[a], y[a], equal_nan=True)
            if x[a].dtype.kind == "f"
            else np.array_equal(x[a], y[a])
            for a in x.files
        )
    csv = np.genfromtxt(
        "docs/assets/overview/ppo-crawl-2099-fixed.csv", delimiter=",", skip_header=1
    )
    x = np.load(base / "eval_cpu_best/fixed.npz")
    diff = np.abs(
        csv
        - np.column_stack([x[a] for a in ["time_s", "forward_m", "normal_n", "forbidden_substeps"]])
    ).max(0)
    assert diff.max() < 1e-7
    e = WujiEnv(EnvConfig(task="standing"))
    q = e.data.qpos[:3].copy()
    counts = np.zeros(5)
    mins = np.full(5, np.inf)
    bad = 0
    for i in range(1000):
        *_, info = e.step(np.zeros(20), audit_substeps=True)
        counts += info["contacts"]
        mins = np.minimum(mins, info["tip_forces_n"])
        bad += int(info["forbidden_substeps"])
    drift = np.linalg.norm(e.data.qpos[:3] - q) * 1000
    print("drift", drift)
    d = dict(
        identical_replay=True,
        csv_max_abs=diff.tolist(),
        standing=dict(drift_mm=drift, geom_samples=counts.tolist(), min_n=mins.tolist(), bad=bad),
    )
    for phase in ["base", "adapt"]:
        c = fixed_config(cfg)
        c.crawl_phase = phase
        d[phase] = ac.stance(c)
    print(d, flush=True)
    run = O / "crawl/crawl-base-43"
    for key, path in [
        ("zero", run / "final_checkpoint.pt"),
        ("999", next(run.glob("recovered/audits/iteration-999-*.pt"))),
        ("3623", run / "final_checkpoint.pt"),
        ("2099", base / "cpu_best_checkpoint.pt"),
    ]:
        d[key] = ac.replay(path, zero=key == "zero")
        print(key, d[key]["distance"], d[key]["late"], flush=True)
    save("checks.json", d)


@torch.no_grad()
def moving():
    seed = 1841
    e = WujiEnv(
        EnvConfig(
            **(cfg["env"] | dict(task="forward", domain_randomization=False, yaw_weight=0.0))
        ),
        seed,
    )
    ck = torch.load(O / "b0_cuda2/stage-3.pt", map_location="cpu", weights_only=True)
    a = Actor(392, cfg["actor_hidden"], clip_limit=3, elu=True)
    a.load_state_dict(ck["actor"])
    m = CrawlDynamics(e)
    m.load_state_dict(ck["dynamics"])
    rng = np.random.default_rng(seed + 1000)
    for _ in range(6):
        e.step(np.zeros(20))
    for _ in range(12):
        e.step(a(torch.tensor(e.observation())).numpy() + rng.normal(0, 0.35, 20))
    s = torch.tensor(physical_state(e))[None]
    o = torch.tensor(e.observation())[None]
    rows = []
    for i in range(9):
        rows.append(
            [
                i,
                *e.data.qvel[:3],
                *s[0, 27:30].tolist(),
                *e._contact_details()[1],
                *s[0, m.layout.tip_force].tolist(),
            ]
        )
        if i < 8:
            s = m(s, a(o), m.limits)
            o = m.observe(o, s)
            e.step(a(torch.tensor(e.observation())).numpy())
    v = np.linalg.norm(np.subtract(rows[-1][1:4], rows[-1][4:7]))
    ref = read(O / "b0_cuda2/pure.json")["stages"]["stage-3"]["horizons"]["8"]
    print(v, ref["velocity_error"], flush=True)
    assert abs(v - ref["velocity_error"]) < 1e-6
    np.savetxt(
        P / "moving.csv",
        rows,
        delimiter=",",
        header="step,vx,vy,vz,pred_vx,pred_vy,pred_vz,T,I,M,R,L,pred_T,pred_I,pred_M,pred_R,pred_L",
        comments="",
    )


@torch.no_grad()
def failure(export=None):
    run = O / "runs/20261207T020833Z_23ec2403"
    a, c = load_actor(run, "final_checkpoint.pt")
    e = WujiEnv(EnvConfig(**c["env"]), 1000)
    o, _ = e.reset()
    start = e.data.qpos[:3].copy()
    R = np.empty(9)
    mj.mju_quat2Mat(R, e._control_quat())
    u = R.reshape(3, 3)[:2, 0]
    u = u / np.linalg.norm(u)
    bad = []
    poses = {}
    movie = []
    for k in range(1, 1001):
        o, _, _, f, t, info = e.step(a(torch.tensor(o)).numpy(), audit_substeps=True)
        bad.append(info["forbidden_substeps"])
        if export and k % 2 == 0:
            movie.append([k * 0.02, *e.data.qpos])
        if k in [1, 250, 500, 750, 1000]:
            poses[k] = e.data.qpos.tolist()
        if t or f:
            break
    result = dict(
        poses=poses, substeps=bad, forward_m=float(u @ (e.data.qpos[:2] - start[:2])), fell=bool(f)
    )
    if export:
        expected = read(P / "dmo.json")
        print(
            "replayed",
            result["forward_m"],
            "archived",
            expected["forward_m"],
            "substep differences",
            sum(i != j for i, j in zip(bad, expected["substeps"])),
        )
        assert json.loads(json.dumps(result)) == expected
        np.savetxt(
            export,
            movie,
            delimiter=",",
            fmt="%.17g",
            header="time_s," + ",".join(f"qpos_{i}" for i in range(27)),
            comments="",
        )
    else:
        save("dmo.json", result)
    print(k, sum(np.array(bad) > 0), sum(bad), poses.keys())


if __name__ == "__main__":
    moving()
    failure()
    audit()
