"""Compile and step the generated WUJI model through MJLab's MuJoCo Warp bridge."""

import argparse
import json
import time

import mujoco
import torch
import warp as wp

from mjlab.sim.sim import MujocoCfg, Simulation, SimulationCfg

from wuji_dwm.env import MODEL


def run(num_envs: int, steps: int, device: str) -> dict:
    model = mujoco.MjModel.from_xml_path(str(MODEL))
    sim = Simulation(
        num_envs,
        SimulationCfg(
            mujoco=MujocoCfg(
                timestep=0.005,
                integrator="euler",
                jacobian="sparse",
                iterations=50,
                tolerance=1e-10,
                impratio=10,
                ccd_iterations=35,
            ),
            nconmax=128,
            njmax=512,
        ),
        model=model,
        device=device,
    )
    if sim.data.qpos.shape != (num_envs, 27) or sim.data.ctrl.shape != (num_envs, 20):
        raise RuntimeError("MJLab returned unexpected WUJI simulation dimensions")
    sim.data.ctrl[:] = 0
    sim.step()
    wp.synchronize_device(device)
    start = time.perf_counter()
    for _ in range(steps):
        sim.step()
    wp.synchronize_device(device)
    elapsed = time.perf_counter() - start
    if not torch.isfinite(sim.data.qpos).all() or not torch.isfinite(sim.data.qvel).all():
        raise FloatingPointError("non-finite MJLab physical state")
    return {
        "backend": "mjlab_mujoco_warp",
        "device": device,
        "worlds": num_envs,
        "physics_steps": steps,
        "physics_steps_per_second": num_envs * steps / elapsed,
        "seconds": elapsed,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-envs", type=int, default=2)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    print(json.dumps(run(args.num_envs, args.steps, args.device)))
