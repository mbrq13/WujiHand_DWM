"""Run the test suite and count physical substeps in this Python process."""

from collections import Counter
from unittest.mock import patch

import mujoco
import pytest

from wuji_dwm.mjlab_env import MjlabVectorEnv


def main():
    counts = Counter()
    cpu_step = mujoco.mj_step
    warp_simulate = MjlabVectorEnv._simulate

    def step(*args, **kwargs):
        out = cpu_step(*args, **kwargs)
        counts["cpu_substeps"] += kwargs.get("nstep", args[2] if len(args) > 2 else 1)
        return out

    def simulate(env, *args, **kwargs):
        out = warp_simulate(env, *args, **kwargs)
        counts["warp_substeps"] += env.n * env.decimation
        return out

    with patch.object(mujoco, "mj_step", step), patch.object(MjlabVectorEnv, "_simulate", simulate):
        status = pytest.main(["-q", "tests"])
    print(counts)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
