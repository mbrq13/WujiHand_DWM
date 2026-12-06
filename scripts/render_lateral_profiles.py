"""Show each central finger's side chain before and after local refinement."""

import json

import matplotlib.pyplot as plt
import numpy as np

from wuji_dwm.env import ROOT


LABELS = ("base 1", "base 2", "falange 3", "falange 4", "punta")
NAMES = ("índice", "medio", "anular")


def main():
    candidates = json.loads((ROOT / "outputs/stance_search/local_refinement.json").read_text())[
        "records"
    ]
    selected = next(c for c in candidates if c["index"] == 10)
    before = np.asarray(selected["profile_302_v_m"]) * 1000
    after = np.asarray(selected["profile_v_m"]) * 1000
    fig, axes = plt.subplots(
        1, 3, figsize=(13, 4.6), sharex=True, sharey=True, constrained_layout=True
    )
    for i, ax in enumerate(axes):
        ax.plot(before[i, :, 0], before[i, :, 2], "o--", color="#7f8c8d", label="302 original")
        ax.plot(after[i, :, 0], after[i, :, 2], "o-", color="#175e8d", lw=2.5, label="302 refinada")
        for p, label in zip(after[i], LABELS, strict=True):
            ax.annotate(label, (p[0], p[2]), xytext=(3, 3), textcoords="offset points", fontsize=8)
        ax.set_title(NAMES[i])
        ax.set_xlabel("Xᵥ hacia delante (mm)")
        ax.grid(alpha=0.3)
        ax.set_aspect("equal", adjustable="box")
    axes[0].set_ylabel("Z respecto a la palma (mm)")
    axes[0].legend(loc="lower left", fontsize=8)
    fig.suptitle("Perfil lateral de cada dedo central: base → punta", fontsize=14)
    destination = ROOT / "docs/assets/stance/central_lateral_profiles.png"
    fig.savefig(destination, dpi=180)
    print(destination)


if __name__ == "__main__":
    main()
