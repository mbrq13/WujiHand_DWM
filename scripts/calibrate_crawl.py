"""Regenerate the independent IV-B calibration from the saved manual stance."""

import json
import math

import mujoco
import numpy as np
from scipy.spatial import ConvexHull

from wuji_dwm.crawl import CALIBRATION, build_model
from wuji_dwm.env import quat_rotate_inverse


def calibrate():
    source = json.loads(CALIBRATION.with_name("mi_postura_viable.json").read_text())
    m = build_model(True)
    d = mujoco.MjData(m)
    limits = np.maximum(m.jnt_range[1:] * [1, -1], m.actuator_ctrlrange * [1, -1]) * [1, -1]
    target = np.clip(source["actual_joint_positions_rad"], *limits.T)
    d.qpos[:] = np.r_[source["spawn_root_position_m"], source["spawn_root_quat_wxyz"], target]
    d.ctrl[:] = target
    mujoco.mj_step(m, d, round(4 / m.opt.timestep))
    mujoco.mj_forward(m, d)
    origins = np.array([d.body(f"finger{i}_link4").xpos for i in range(1, 6)])
    sites = np.array([d.site(f"finger{i}_tip").xpos for i in range(1, 6)])
    direction = origins[1:].mean(0) - d.qpos[:3]
    yaw = math.atan2(direction[1], direction[0])
    level = np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
    offset = np.empty(4)
    mujoco.mju_mulQuat(offset, d.qpos[3:7] * [1, -1, -1, -1], level)
    forces = np.zeros(5)
    ground = m.geom("ground").id
    meshes = [m.mesh(f"finger{i}_tip_link_collision").id for i in range(1, 6)]
    for k, c in enumerate(d.contact):
        if ground not in c.geom:
            raise ValueError("self contact")
        geom = c.geom2 if c.geom1 == ground else c.geom1
        wrench = np.zeros(6)
        mujoco.mj_contactForce(m, d, k, wrench)
        forces[meshes.index(m.geom_dataid[geom])] += wrench[0]
    polygon = ConvexHull(d.contact.pos[:, :2])
    com = d.subtree_com[m.body("palm_link").id]
    margin = -np.max(polygon.equations @ np.r_[com[:2], 1])
    if min(forces) < 0.15 or margin <= 0 or np.linalg.norm(d.qvel) > 1e-3:
        raise ValueError((forces, margin, d.qvel))
    return {
        "settle_seconds": 4,
        "payload_kg": 0.08,
        "total_kg": m.body_mass.sum(),
        "joint_positions_rad": target.tolist(),
        "settled_joint_positions_rad": d.qpos[7:].tolist(),
        "settled_root_pos_m": d.qpos[:3].tolist(),
        "settled_root_quat_wxyz": d.qpos[3:7].tolist(),
        "control_frame_offset_wxyz": offset.tolist(),
        "control_frame_forward_yaw_rad": yaw,
        "nominal_tip_positions_v_m": [
            quat_rotate_inverse(level, p - d.qpos[:3]).tolist() for p in sites
        ],
        "origin_site_distance_m": np.linalg.norm(sites - origins, axis=1).tolist(),
        "support_polygon_xy_m": polygon.points[polygon.vertices].tolist(),
        "com_m": com.tolist(),
        "support_margin_m": margin,
        "settled_tip_normal_forces_n": forces.tolist(),
    }


if __name__ == "__main__":
    CALIBRATION.write_text(json.dumps(calibrate(), indent=2) + "\n")
