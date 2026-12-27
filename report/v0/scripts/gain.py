import csv
from pathlib import Path

t = Path(__file__).resolve().parents[1] / "tables"
d = list(csv.DictReader((t / "cells.csv").open()))
for arm in ["score_equal_cost", "support", "dwm", "imagined_support"]:
    with (t / (arm + ".dat")).open("w") as f:
        print("x gain se", file=f)
        for i, r in enumerate(a for a in d if a["run"] == "b0_cuda2/pure" and a["method"] == arm):
            print(i, 1000 * float(r["gain"]), 1000 * float(r["gain_se"]), file=f)
