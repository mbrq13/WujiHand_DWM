"""Recompute statistics and tables from immutable local runs."""

from probe import *
import hashlib, csv

T = V / "tables"


def table(name, rows):
    with (T / (name + ".csv")).open("w") as f:
        w = csv.DictWriter(f, lineterminator="\n", fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def tex(name, lines):
    (T / (name + ".tex")).write_text("".join(line + r" \\" + "\n" for line in lines))


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def logs(path):
    return [json.loads(x) for x in (path / "metrics.jsonl").read_text().splitlines()]


def ckpt(p):
    return torch.load(p, weights_only=False, mmap=True, map_location="cpu")


a = read(P / "r10.json")
r = read(O / "stance_search/nominal_validation.json")
assert abs(a["standing_20s"]["root_drift_m"] - r["standing_20s"]["root_drift_m"]) < 1e-10
assert all(t["lifted"] and t["replanted"] for t in a["single_finger_cycles"])
br = read(O / "stance_search/broad_candidates.json")
print(
    br["attempted"],
    len(br["candidates"]),
    len(read(O / "stance_search/local_refinement.json")["records"]),
)
assert [
    int(np.load(O / f"experience/302r10_{k}.npz")["valid"].sum()) for k in ["train", "validation"]
] == [5007, 1082]
d = read(P / "checks.json")
rows = []
curves = []
audit = []
ledger = []
for run, name in zip(
    ["crawl-base-43", "crawl-43-yaw-pilot-base", "crawl-43-yaw-pilot-y0", "wuji-compiled-v1"],
    ["Original", "Base", "Y0", "Compiled"],
):
    p = O / ("runs" if name == "Compiled" else "crawl") / run
    m = logs(p)
    s = m[-1]
    controls = 0
    for f in sorted((O / "review_20261214/campaigns" / run / "run/audits").glob("*.json")):
        rr = read(f)["episodes"]
        controls += sum(e["steps"] for e in rr)
        it = int(f.name.split("-")[1])
        audit.append(
            dict(
                run=name,
                index=it,
                cm=100 * rr[0]["forward_distance"],
                steps=rr[0]["steps"],
                fell=int(rr[0]["fell"]),
            )
        )
    if name == "Compiled":
        start = ckpt(p / "checkpoints/initial_checkpoint.pt")
        best = ckpt(p / "checkpoints/best_checkpoint.pt")
        assert all(torch.equal(v, best["actor"][k]) for k, v in start["actor"].items())
        print("Accepted", sum(x["physical_update_accepted"] for x in m), len(m))
        wall = read(O / "paper_audit/remote/segment.json")["training_seconds"]
    else:
        start = {}
        wall = read(p / "segment.json")["training_seconds"]
        for i in m:
            curves.append(
                dict(
                    run=name,
                    update=i["iteration"] + 1,
                    controls=i["physical_steps"],
                    reward=i["physical_reward_mean"],
                    track=i["velocity_tracking_error_mean"],
                    yaw=i["yaw_weight"],
                    lift=i["lift_weight"],
                    kl=i["ppo_kl"],
                    post_kl=i.get("ppo_kl_after_norm", ""),
                )
            )
        if name != "Original":
            for role in ["cpu_best", "final"]:
                i = ckpt(p / f"{role}_checkpoint.pt")["iteration"]
                r = read(p / f"eval_{role}/report.json")
                a = r["fixed"]["episodes"][0]
                q = r["randomized"]["episodes"]
                speeds = np.array([x["task_speed_m_s"] for x in q]) * 100
                assert len(q) == 16 and all(x["steps"] == 1000 and not x["fell"] for x in [a] + q)
                count = sum(
                    min(x["loaded"]["touchdowns"]) >= 3
                    and min(x["loaded"]["contact_fraction"]) >= 0.05
                    for x in q
                )
                rows.append(
                    dict(
                        run=name,
                        index=i,
                        role=role,
                        cm=100 * a["forward_distance"],
                        fixed_speed=100 * a["task_speed_m_s"],
                        fixed_bad=a["forbidden_contact_substeps"],
                        speed=speeds.mean(),
                        sd=speeds.std(ddof=1),
                        count=count,
                        bad=sum(x["forbidden_contact_substeps"] for x in q),
                    )
                )
    ledger.append(
        dict(
            run=name,
            collect=s["physical_steps"] - start.get("physical_steps", 0),
            forward=s["physical_gradient_steps"] - start.get("physical_gradient_steps", 0),
            verify=s["policy_verification_steps"] - start.get("policy_verification_steps", 0),
            eval=s["evaluation_physical_steps"] - start.get("evaluation_physical_steps", 0),
            audit=controls,
            imagined=s["imagined_steps"],
            seconds=wall,
        )
    )
for p in [O / "runs/20261204T234155Z_bbaeeab5", O / "runs/20261207T020833Z_23ec2403"]:
    s = logs(p)[-1]
    ledger.append(
        dict(
            run=p.name[-8:],
            collect=s["physical_steps"],
            forward=s.get("physical_gradient_steps", 0),
            verify=0,
            eval=s["evaluation_physical_steps"],
            audit=0,
            imagined=s["imagined_steps"],
            seconds=s["wall_seconds"],
        )
    )
for n, r in zip(["AR", "IID", "L4"], ["b0_local", "b0_iid", "b0_cuda2"]):
    a = read(O / r / "train.json")
    ledger.append(
        dict(
            run=n,
            collect=a["physical"],
            forward=0,
            verify=0,
            eval=0,
            audit=0,
            imagined=a["imagined_actor"],
            seconds=a["history"][-1]["elapsed"],
        )
    )
table("budget", ledger)
table("training", curves)
table("audits", audit)
table("ppo", rows)
tex(
    "ppo",
    [
        r"{run} {index} & {cm:.2f} & {fixed_speed:.2f} & {speed:.2f} $\pm$ {sd:.2f} & {count} & {bad}".format(
            **x
        )
        for x in rows
    ],
)
tex(
    "budget",
    [
        r"{run} & {collect:,} & {forward:,} & {verify:,} & {eval:,} & {audit:,} & {imagined:,} & {seconds:,.2f}".format(
            **x
        )
        for x in ledger
    ],
)
r = read(base / "eval_cpu_best/report.json")["fixed"]["episodes"][0]
x = np.load(base / "eval_cpu_best/fixed.npz")["normal_n"]
load = x >= 0.15
frows = []
for i, f in enumerate(["Thumb", "Index", "Middle", "Ring", "Little"]):
    n = int((np.diff(np.r_[1, load[:, i].astype(int)]) == 1).sum())
    assert n == r["loaded"]["touchdowns"][i]
    y = d["2099"]["swings"][i]
    frows.append(
        f"{f} & {load[:, i].mean() * 100:.1f} & {x[:, i].sum() / x.sum() * 100:.2f} & {n} & {y['count']} & {y['sustained']}"
    )
tex("digits", frows)
tex(
    "reward",
    [
        r"{} & {:.2f} & {:.2f} & {:.2f} & {:.2f} & {:.2f}".format(
            k,
            100 * d[k]["distance"],
            d[k]["early"],
            d[k]["late"],
            d[k]["terms"]["tracking"],
            d[k]["terms"]["yaw"],
        )
        for k in ["zero", "999", "3623", "2099"]
    ],
)
pred = []
grad = []
abl = []
for name, i in zip(["initial", "best", "final"], [136, 384, 1041]):
    p = O / "paper_audit"
    g = read(p / f"{name}_gradient.json")
    w = O / f"runs/wuji-compiled-v1/checkpoints/{name}_checkpoint.pt"
    assert g["checkpoint_sha256"] == digest(w) and ckpt(w)["iteration"] == i
    for group, series in read(p / f"{name}_prediction.json").items():
        for h, r in series.items():
            pred.append(dict(stage=i, data=group, H=h, **r))
    for h, groups in g["horizons"].items():
        samples = [row for v in groups.values() for row in v["rows"]]
        rows = [t for row in samples for t in row["central_summaries"] if t["epsilon"] == 0.01]

        def med(v):
            return (
                np.median([x for x in v if x is not None])
                if any(x is not None for x in v)
                else np.nan
            )

        vel = []
        for row in samples:
            a = [
                s for s in row["perturbations"] if s["epsilon"] == 0.01 and s["contact_preserving"]
            ]
            if a:
                u, v = [
                    np.array([s[k + "_velocity_derivative"] for s in a]).flatten()
                    for k in ["model", "physical"]
                ]
                if min(np.linalg.norm(u), np.linalg.norm(v)) > 1e-12:
                    vel.append(u @ v / np.linalg.norm(u) / np.linalg.norm(v))
        grad.append(
            dict(
                stage=i,
                H=h,
                windows=len(rows),
                coords=sum(x["return_gradient"]["coordinates"] for x in rows),
                cos=med([x["return_gradient"]["cosine"] for x in rows]),
                vel=med(vel),
                ratio=med([x["return_gradient"]["norm_ratio"] for x in rows]),
                wins=sum(
                    t["return_delta"] > 0 and t["contact_preserving"]
                    for t in [x["direction_utility"]["return_only"] for x in rows]
                ),
            )
        )
for suffix in ["0", "003", "01", "03"]:
    p = O / ("local_ablation/jacobian_weight_" + suffix)
    r = read(p / "finetune_metrics.json")
    for h, g in read(p / "jacobians.json")["groups"].items():
        abl.append(
            dict(
                weight=r["jacobian_weight"],
                H=h,
                error=1000 * r["history"][-1]["validation"]["base_velocity_error_m_s"],
                **{k: v["0.001"]["mean_jacobian_cosine"] for k, v in g.items()},
            )
        )
data = [read(O / f"local_ablation/wm_curve_v3_{k}k/pretrain_metrics.json") for k in [4, 16, 32, 64]]
table(
    "sizes",
    [
        dict(
            n=x["train_transitions"],
            updates=x["history"][-1]["step"],
            mm_s=1000 * x["history"][-1]["validation"]["base_velocity_error_m_s"],
            persistence=1000 * x["validation_persistence_base_velocity_m_s"],
        )
        for x in data
    ],
)
table("prediction", pred)
table("gradient", grad)
table("jacobian", abl)
tex(
    "jacobian",
    [
        r"{weight:g} & {error:.2f} & {contact_change:.3f} & {no_contact_change:.3f} & ".format(**x)
        + r"{contact_change:.3f} & {no_contact_change:.3f}".format(**y)
        for x, y in zip(abl[::3], abl[2::3])
    ],
)
v = []
full = []
ledger = []
for name in [
    "b0_local/audit",
    "b0_local/extended",
    "b0_local/moving",
    "b0_iid/pure",
    "b0_cuda2/pure",
]:
    r = read(O / (name + ".json"))
    ledger.append(dict(file=name, controls=sum(t["physical"] for t in r["stages"].values())))
    for stage, s in r["stages"].items():
        for h, t in s["horizons"].items():
            for k, m in t["metrics"].items():
                full.append(
                    dict(
                        run=name,
                        stage=stage,
                        H=h,
                        method=k,
                        rel=m["variance"] / t["metrics"]["score"]["variance"],
                        **m,
                    )
                )
    for k in t["metrics"]:
        u = [a for a in full if a["method"] == k and a["run"] == name]
        v.append(
            dict(
                run=name,
                method=k,
                **{
                    key: np.mean([x[key] for x in u])
                    for key in ["rel", "cos", "gain", "norm", "error"]
                },
            )
        )
table("cv", v)
table("cells", full)
table("diagnostics", ledger)
names = {
    "score": "Simulator (24)",
    "score_equal_cost": "Simulator (48)",
    "scalar": "Scalar",
    "support": "Support",
    "random": "Rotation",
    "permuted": "Permutation",
    "coordinate": "Coordinate",
    "fd": "FD",
    "dwm": "BPTT",
    "palm_geometry": "Palm geometry",
    "imagined_score": "Model (24)",
    "imagined_equal_cost": "Model (48)",
    "imagined_scalar": "Model scalar",
    "imagined_support": "Model support",
    "imagined_random": "Model rotation",
}
lines = []
for a in v:
    if a["run"] == "b0_cuda2/pure" and a["method"] in names:
        s = a["rel"]
        rel = (
            f"{s:.4f}"
            if s > 0.001
            else (
                "$%.2f\\,10^{%d}$" % (s / 10 ** np.floor(np.log10(s)), np.floor(np.log10(s)))
                if s
                else "0"
            )
        )
        lines.append(
            names[a["method"]]
            + " & "
            + rel
            + " & {cos:.3f} & {norm:.5f} & {error:.5f} & ".format(**a)
            + f"{a['gain'] * 1000:.3f}"
        )
tex("cv", lines)
