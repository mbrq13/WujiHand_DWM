import json
import runpy
from pathlib import Path

import mujoco
import numpy as np

from wuji_dwm.env import WujiEnv


editor = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/pose_editor.py"))
load_pose = editor["load_pose"]
save_pose = editor["save_pose"]


def test_manual_pose_roundtrip_preserves_joint_targets_and_spawn_root(tmp_path):
    env = WujiEnv()
    targets = env.nominal_q.copy()
    targets[0] = np.clip(targets[0] + 0.03, *env.limits[0])
    root = env.model.qpos0[:7].copy()
    root[2] += 0.015
    delta = np.empty(4)
    rotated = np.empty(4)
    mujoco.mju_axisAngle2Quat(delta, np.array([0.0, 1.0, 0.0]), 0.12)
    mujoco.mju_mulQuat(rotated, delta, root[3:7])
    root[3:7] = rotated

    path = tmp_path / "pose.json"
    save_pose(path, env, targets, root)
    loaded_targets, loaded_root = load_pose(path, env)
    np.testing.assert_allclose(loaded_targets, targets)
    np.testing.assert_allclose(loaded_root, root)
    payload = json.loads(path.read_text())
    assert payload["spawn_root_position_m"][2] == root[2]
