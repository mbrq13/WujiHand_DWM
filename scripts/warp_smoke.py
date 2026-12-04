"""Compile and step the generated WUJI scene in the MuJoCo Warp backend."""

import argparse
import time
import numpy as np
import mujoco
import mujoco_warp as mjwarp
import warp as wp

from wuji_dwm.env import MODEL


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    p.add_argument("--num-envs", type=int, default=2)
    p.add_argument("--steps", type=int, default=2)
    a = p.parse_args()
    wp.init()
    wp.set_device(a.device)
    model = mujoco.MjModel.from_xml_path(str(MODEL))
    data = mujoco.MjData(model)
    wmodel = mjwarp.put_model(model)
    wdata = mjwarp.put_data(
        model, data, nworld=a.num_envs, nconmax=128 * a.num_envs, njmax=512 * a.num_envs
    )
    mjwarp.step(wmodel, wdata)  # compile and warm up
    wp.synchronize_device()
    started = time.perf_counter()
    for _ in range(a.steps):
        mjwarp.step(wmodel, wdata)
    wp.synchronize_device()
    elapsed = time.perf_counter() - started
    qpos = wdata.qpos.numpy()
    if not np.isfinite(qpos).all():
        raise FloatingPointError("Warp qpos contains NaN or Inf")
    print(
        dict(
            device=a.device,
            worlds=a.num_envs,
            qpos_shape=qpos.shape,
            root_z=qpos[:, 2].tolist(),
            physics_steps_per_second=a.num_envs * a.steps / elapsed,
        )
    )


if __name__ == "__main__":
    main()
