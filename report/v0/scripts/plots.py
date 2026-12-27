from probe import *
from scipy.spatial import ConvexHull
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from PIL import Image

C, B, O1, G, K = "#006e73", "#355fa4", "#be4c1c", "#6e7983", "#152e39"
cols = [C, B, O1, "#78539a", "#805619"]
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.titleweight": "bold",
        "legend.fontsize": 7.2,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": G,
        "axes.linewidth": 0.6,
        "axes.labelcolor": K,
        "text.color": K,
        "axes.axisbelow": True,
        "grid.color": "#dce3e6",
        "grid.linewidth": 0.5,
        "axes.grid": True,
        "xtick.color": K,
        "ytick.color": K,
        "xtick.major.size": 2,
        "ytick.major.size": 2,
        "xtick.labelsize": 7.3,
        "ytick.labelsize": 7.3,
        "lines.linewidth": 1.35,
        "lines.markersize": 3.3,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "mathtext.fontset": "stix",
        "axes.labelpad": 2,
    }
)


def data(name):
    return np.genfromtxt(
        V / f"tables/{name}.csv", names=True, delimiter=",", encoding="utf-8", dtype=None
    )


def save(fig, name):
    for ext in ["pdf", "svg"]:
        fig.savefig(V / f"figures/{name}.{ext}", dpi=320, bbox_inches="tight", pad_inches=0.03)
    svg = V / f"figures/{name}.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    fig.savefig(V / f"build/{name}.jpg", dpi=155, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def photo(ax, name, cut=0):
    im = np.array(Image.open(V / f"build/{name}.png"))
    ax.imshow(im[:, cut : 1050 - cut])
    ax.axis("off")


def title(a, t):
    a.set_title(t, loc="left", pad=5)


def timeline(ax, x, t0, t1):
    for i in range(5):
        a, b = np.flatnonzero(np.diff(np.r_[False, x[:, i] >= 0.15, False])).reshape(-1, 2).T * 0.02
        ax.broken_barh(list(zip(a, b - a)), (i - 0.34, 0.68), fc=C if i != 2 else O1)
    ax.set(
        yticks=range(5),
        yticklabels=["Thumb", "Index", "Middle", "Ring", "Little"],
        ylim=(4.6, -0.6),
        xlim=(t0, t1),
        xlabel="Time (s)",
    )
    ax.grid(axis="y", visible=False)


x = np.load(base / "eval_cpu_best/fixed.npz")
f = plt.figure(figsize=(7.05, 3.48))
for i, t in enumerate([1, 250, 500, 1000]):
    ax = f.add_axes([i * 0.251, 0.585, 0.246, 0.388])
    photo(ax, "ppo" + str(t), 67)
    ax.text(
        0.03,
        0.965,
        f"{t / 50:g} s",
        transform=ax.transAxes,
        va="top",
        weight="bold",
        bbox=dict(fc="white", alpha=0.87, ec="none", pad=1.6),
    )
    ax.text(
        0.97,
        0.035,
        f"{x['forward_m'][t - 1] * 100:.1f} cm",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        bbox=dict(fc="white", alpha=0.87, ec="none", pad=1.5),
    )
ax = f.add_axes([0.064, 0.09, 0.365, 0.38])
title(ax, "(a)   Initial-heading displacement")
ax.plot([0, 20], [0, 100], "--", c=G, label="Command integral")
ax.plot(x["time_s"], x["forward_m"] * 100, c=C, label="PPO 2099")
ax.set(
    xlim=(0, 20),
    ylim=(0, 105),
    xlabel="Time (s)",
    ylabel="Distance (cm)",
    xticks=[0, 5, 10, 15, 20],
)
ax.legend(loc=2, borderaxespad=0.15)
ax = f.add_axes([0.55, 0.09, 0.385, 0.38])
title(ax, "(b)   Loaded intervals, first 3 s")
timeline(ax, x["normal_n"], 0, 3)
for i, z in enumerate((x["normal_n"] >= 0.15).mean(0)):
    ax.text(3.06, i, f"{z:.1%}", va="center", color=O1 if i == 2 else K, fontsize=7.4)
ax.text(3.06, -0.94, "Full run", fontsize=7.1)
save(f, "overview")
# True orthographic projections of hinge origins and distal sites.
e = WujiEnv(EnvConfig(task="standing"))
a = read(P / "r10.json")
e.data.qpos[:] = a["reset_qpos"]
mj.mj_forward(e.model, e.data)
f, axs = plt.subplots(1, 3, figsize=(7.12, 2.17), gridspec_kw={"width_ratios": [1.04, 1, 1]})
f.subplots_adjust(left=0.012, right=0.99, bottom=0.16, top=0.88, wspace=0.24)
ax = axs[0]
photo(ax, "stance", 135)
title(ax, "(a)   302r10 at reset")
ax = axs[1]
p = e.data.qpos[:3]
R = np.empty(9)
mj.mju_quat2Mat(R, e._control_quat())
R = R.reshape(3, 3)
for i in range(5):
    line = (
        (np.vstack((e.data.xanchor[1 + 4 * i : 5 + 4 * i], e.data.site_xpos[e.tip_sites[i]])) - p)
        @ R
        * 1e3
    )
    ax.plot(line[:, 0], line[:, 1], c=cols[i], marker="o", mfc="white", lw=1.6)
    ax.scatter(*line[-1, :2], s=19, c=cols[i], zorder=5)
    ax.text(
        line[-1, 0] + [-12, -7, -4, -9, -12][i],
        line[-1, 1] + [4, 7, 7, 3, -8][i],
        "TIMRL"[i],
        c=cols[i],
        weight="bold",
    )
for vec, txt, c in [
    (np.array([1, 0]), r"$x_V$", K),
    (np.array([0, 1]), r"$y_V$", K),
    ((R.T @ e.data.xmat[e.palm_body].reshape(3, 3))[:2, 0], r"$x_B$", O1),
]:
    end = vec * 24
    ax.annotate("", xy=end, xytext=(0, 0), arrowprops={"arrowstyle": "->", "color": c, "lw": 1.2})
    ax.text(*(end * 1.24 + [0, -4]), txt, color=c, fontsize=9)
ax.set(
    aspect="equal",
    xlim=(-38, 110),
    ylim=(-69, 66),
    xlabel="Forward in V (mm)",
    ylabel="Lateral (mm)",
)
title(ax, "(b)   Hinge chains")
ax = axs[2]
xy = np.array(a["tip_positions_world_m"])[:, :2] * 1000
com = np.array(a["center_of_mass_world_m"])[:2] * 1000
for pts, color, ls in [(xy, C, "-"), (xy[1:], O1, "--")]:
    h = ConvexHull(pts)
    b = pts[np.r_[h.vertices, h.vertices[0]]]
    ax.plot(*b.T, ls, c=color, lw=1.1)
    if color == C:
        ax.fill(*b.T, color=C, alpha=0.08)
ax.scatter(*com, marker="x", color=K, lw=1.5, s=28)
ax.text(*(com + [-2, -13]), "CoM", fontsize=7.4)
for i, pt in enumerate(xy):
    ax.scatter(*pt, s=86 * a["tip_forces_n"][i], color=C, edgecolor="white", zorder=5)
    ax.text(
        *(pt + [[-10, 10], [-18, 10], [-4, -14], [-18, -14], [-10, -14]][i]),
        "%s %.2f" % ("TIMRL"[i], a["tip_forces_n"][i]),
        fontsize=7.1,
    )
ax.set(
    aspect="equal", xlim=(-36, 106), ylim=(-80, 60), xlabel="World x (mm)", ylabel="World y (mm)"
)
title(ax, "(c)   Site hull and load (N)")
save(f, "mechanics")
f, (a, b) = plt.subplots(1, 2, figsize=(7, 1.93))
f.subplots_adjust(left=0.08, right=0.99, bottom=0.2, top=0.86, wspace=0.28)
y = data("training")
z = data("audits")
for n, c, style, mk in zip(
    ["Original", "Base", "Y0"], [G, C, O1], [":", "-", "--"], ["^", "o", "s"]
):
    d = y[y["run"] == n]
    win = 50
    a.plot(
        d["update"][win - 1 :],
        np.convolve(d["reward"], np.ones(win) / win, "valid") * 1000,
        style,
        c=c,
        label=n,
    )
    u = np.sort(z[z["run"] == n], order="index")
    b.plot(u["index"], u["cm"], style, c=c, marker=mk, ms=2.6, lw=1)
for ax in [a, b]:
    for xx in [750, 2250]:
        ax.axvline(xx, ls="--", c="#8e9d9f", lw=0.9)
    ax.set(xlim=(0, 3700), xticks=np.arange(0, 3501, 500))
a.set(ylabel=r"Reward / control ($\times 10^{-3}$)", xlabel="PPO update")
a.legend(ncol=3, loc="lower right", columnspacing=1, handlelength=1.5)
b.set(ylabel="Progress (cm)", xlabel="Checkpoint index")
title(a, "(a)   Randomized training")
title(b, "(b)   Fixed-command CPU audits")
save(f, "learning")


def triptych():
    f, axs = plt.subplots(1, 3, figsize=(7.08, 1.85))
    f.subplots_adjust(left=0.073, bottom=0.21, top=0.86, right=0.988, wspace=0.4)
    return f, axs


f, axs = triptych()
d = data("prediction")
for a, n, t in zip(
    axs,
    ["motor_h100_v2_verified", "correlated_cpu_v1", "motor_cpu_v1"],
    ["(a)   Motor · Warp", "(b)   Correlated · CPU", "(c)   Motor · CPU"],
):
    title(a, t)
    for k, c, ls, mk in zip([136, 384, 1041], [G, B, C], [":", "-.", "-"], ["^", "s", "o"]):
        u = d[(d["stage"] == k) & (d["data"] == n)]
        a.plot(range(5), u["base_velocity_m_s"] * 1000, ls, marker=mk, c=c, label=str(k))
    a.plot(
        range(5),
        u["persistence_base_velocity_m_s"] * 1000,
        "--",
        c=O1,
        marker="x",
        label="Persistence",
    )
    a.set(xticks=range(5), xticklabels=u["H"], xlabel="Horizon (controls)", ylim=(0, None))
axs[0].set_ylabel("Velocity error (mm/s)")
f.legend(
    *axs[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.51, 1.18), ncol=4
)
save(f, "prediction")
f, axs = triptych()
d = data("gradient")
for i, k in enumerate([136, 384, 1041]):
    u = d[(d["stage"] == k) & (d["H"] > 1)]
    axs[0].plot(
        range(4),
        u["cos"],
        [":", "-.", "-"][i],
        c=[G, B, C][i],
        marker=["^", "s", "o"][i],
        label=str(k),
    )
axs[0].legend(
    ncol=3, loc="lower center", handlelength=1, columnspacing=0.8, handletextpad=0.25, fontsize=6.9
)
axs[0].set(ylabel="Median cosine", ylim=(-0.35, 0.45))
axs[0].axhline(0, c=G, lw=0.7)
axs[1].plot(range(4), u["ratio"], "-o", color=O1)
axs[1].axhline(1, ls="--", color=G, lw=1)
axs[1].set(ylabel="Model / FD", ylim=(0, 6))
frac = u["coords"] / (20 * u["windows"]) * 100
axs[2].bar(range(4), frac, width=0.57, color=C)
for i, x0 in enumerate(frac):
    axs[2].text(i, x0 + 2, f"{x0:.1f}%", ha="center", fontsize=7.3)
axs[2].set(ylabel="Retained (%)", ylim=(0, 114))
for ax, t in zip(
    axs, ["(a)   Return direction", "(b)   Norm ratio · 1041", "(c)   Mode preservation"]
):
    title(ax, t)
    ax.set(xticks=range(4), xticklabels=u["H"], xlabel="Horizon (controls)")
save(f, "alignment")
f, axs = triptych()
tr = np.loadtxt(P / "moving.csv", delimiter=",", skiprows=1)
for a, j, t in zip(axs[:2], [2, 3], ["(a)   Lateral world axis y", "(b)   Vertical world axis z"]):
    a.plot(tr[:, 0] * 20, tr[:, j] * 1000, "o-", c=C, label="MuJoCo")
    a.plot(tr[:, 0] * 20, tr[:, j + 3] * 1000, "s--", c=O1, label="DWM")
    a.set(xticks=range(0, 161, 40), xlabel="Time (ms)", ylabel="Velocity (mm/s)")
    title(a, t)
a = axs[2]
title(a, "(c)   Normal force at H8")
for i in range(2):
    a.bar(
        np.arange(5) + (2 * i - 1) * 0.18,
        tr[-1, 7 + 5 * i : 12 + 5 * i],
        width=0.36,
        color=[C, O1][i],
        label=["MuJoCo", "DWM"][i],
    )
a.axhline(0.15, c=K, ls=":", lw=1)
a.set(xticks=range(5), xticklabels=list("TIMRL"), xlabel="Fingertip", ylabel="Force (N)")
a.legend()
save(f, "moving")
f, axs = plt.subplots(1, 3, figsize=(7, 1.72))
f.subplots_adjust(left=0, right=1, wspace=0.05)
for a, n, t in zip(
    axs, ["fall", "dmo500", "top"], ["(a)   DWM · 0.68 s", "(b)   DMO · 10 s", "(c)   PPO · 20 s"]
):
    photo(a, n, 85)
    title(a, t)
save(f, "failure")
