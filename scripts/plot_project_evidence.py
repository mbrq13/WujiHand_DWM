"""Regenerate the project figures from the published MuJoCo measurements."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs" / "assets"
SOURCE = ASSETS / "overview"
FINGERS = ("thumb", "index", "middle", "ring", "little")
INK = "#192824"
TEAL = "#126d67"
MUTED = "#536362"
GRID = "#d9e1df"


def plot_ppo():
    trace = np.genfromtxt(SOURCE / "ppo-crawl-2099-fixed.csv", delimiter=",", names=True)
    meta = json.loads((SOURCE / "ppo-crawl-2099-evaluation.json").read_text())
    time = np.r_[0, trace["time_s"]]
    distance = np.r_[0, trace["forward_m"]] * 100
    reference = time * meta["fixed"]["command"][0] * 100
    threshold = meta["load_threshold_n"]

    fig, (advance, support) = plt.subplots(
        2, 1, figsize=(7.5, 5.1), sharex=True, gridspec_kw={"height_ratios": [1.1, 1]}
    )
    fig.subplots_adjust(left=0.14, right=0.88, bottom=0.12, top=0.91, hspace=0.42)
    advance.set_title("A   Forward progress", loc="left", fontweight="bold", pad=10)
    advance.plot(time, reference, "--", color=MUTED, lw=1.25, label="Reference · 5 cm/s")
    advance.plot(time, distance, color=TEAL, lw=2, label="Measured")
    advance.scatter(time[-1], distance[-1], color=TEAL, s=17, zorder=3, clip_on=False)
    advance.annotate(
        f"{distance[-1]:.1f} cm",
        xy=(time[-1], distance[-1]),
        xytext=(7, 0),
        textcoords="offset points",
        va="center",
        color=TEAL,
    )
    advance.set(ylabel="Displacement (cm)", ylim=(0, 105), yticks=[0, 25, 50, 75, 100])
    advance.grid(axis="y", color=GRID, linewidth=0.7)
    advance.legend(loc="upper left", frameon=False)

    support.set_title(
        f"B   Fingertip loading ≥ {threshold:g} N", loc="left", fontweight="bold", pad=10
    )
    support.text(1.015, 1.02, "Loaded time", transform=support.transAxes, fontsize=8, color=MUTED)
    for index, finger in enumerate(FINGERS):
        loaded = trace[f"{finger}_normal_n"] >= threshold
        edges = np.flatnonzero(np.diff(np.r_[False, loaded, False]))
        starts, stops = edges[::2], edges[1::2]
        support.broken_barh(
            list(zip(time[starts], time[stops] - time[starts])), (index - 0.31, 0.62), color=TEAL
        )
        support.text(
            1.015,
            index,
            f"{loaded.mean():.1%}",
            va="center",
            transform=support.get_yaxis_transform(),
            color=MUTED,
        )
    support.set(
        yticks=np.arange(5),
        yticklabels=[f.title() for f in FINGERS],
        ylim=(4.6, -0.6),
        xlabel="Time (s)",
        xlim=(0, time[-1]),
        xticks=[0, 5, 10, 15, 20],
    )
    support.grid(axis="x", color=GRID, linewidth=0.7)
    return fig


def plot_stance():
    data = json.loads((SOURCE / "stance-302r10.json").read_text())
    tips = np.asarray(data["tip_positions_world_m"])[:, :2] * 1000
    center = np.asarray(data["center_of_mass_world_m"])[:2] * 1000
    hull = data["support_polygon_vertex_indices"]
    fig, (scene, plan) = plt.subplots(
        1, 2, figsize=(8.2, 3.55), gridspec_kw={"width_ratios": [1, 1.1]}
    )
    fig.subplots_adjust(left=0.06, right=0.96, bottom=0.19, top=0.86, wspace=0.30)
    render = plt.imread(ASSETS / "stance" / "nominal_side.png")
    scene.imshow(render[90:530, 125:680])
    scene.set_title("A   MuJoCo side view", loc="left", fontweight="bold", pad=9)
    scene.set_axis_off()

    plan.fill(*tips[hull].T, color="#e4f0ee", ec=TEAL, lw=1.2)
    plan.scatter(*tips.T, c=TEAL, s=27, zorder=3)
    offsets = ((-5, 7), (5, 6), (6, 1), (4, -11), (-4, -16))
    for label, point, offset in zip(FINGERS, tips, offsets, strict=True):
        plan.annotate(label.title(), xy=point, xytext=offset, textcoords="offset points")
    plan.scatter(*center, c=INK, marker="x", s=42, zorder=3)
    plan.annotate("CoM", xy=center, xytext=(-7, 8), ha="right", textcoords="offset points")
    plan.set(
        xlabel="World X (mm)",
        ylabel="World Y (mm)",
        aspect="equal",
        xlim=(-38, 114),
        ylim=(-81, 55),
    )
    plan.xaxis.set_major_locator(MultipleLocator(25))
    plan.yaxis.set_major_locator(MultipleLocator(25))
    plan.grid(color=GRID, linewidth=0.6)
    plan.set_title("B   Fingertip support polygon", loc="left", fontweight="bold", pad=9)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=SOURCE)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": MUTED,
            "axes.axisbelow": True,
            "svg.fonttype": "none",
            "svg.hashsalt": "wuji-hand-evidence",
        }
    )
    for name, plot in (
        ("ppo-crawl-2099-evidence", plot_ppo),
        ("stance-302r10-evidence", plot_stance),
    ):
        fig = plot()
        fig.savefig(args.output / f"{name}.png", dpi=180, facecolor="white")
        svg = args.output / f"{name}.svg"
        fig.savefig(svg, facecolor="white", metadata={"Date": None})
        lines = svg.read_text(encoding="utf-8").splitlines()
        svg.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")
        plt.close(fig)


if __name__ == "__main__":
    main()
