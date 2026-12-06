"""Settle the configured WUJI pose for four seconds and save its control frame.

The published hand has an 80 g dorsal payload and hardware-calibrated actuators.
This local calibration uses the unmodified official first-generation hand mass
and therefore produces a paper-inspired, rather than paper-identical, stance.
"""

import json
import math

import mujoco
import numpy as np

from wuji_dwm.env import MODEL, ROOT, quat_rotate_inverse


STANCE_PATH = ROOT / "configs/env/nominal_stance.json"


def main() -> dict:
    stance = json.loads(STANCE_PATH.read_text())
    model = mujoco.MjModel.from_xml_path(str(MODEL))
    data = mujoco.MjData(model)
    joint_ids = np.array([model.actuator_trnid[i, 0] for i in range(20)])
    qidx = model.jnt_qposadr[joint_ids]
    target = np.asarray(stance["joint_positions_rad"], dtype=np.float64)
    if target.shape != (20,):
        raise ValueError("stance requires twenty joint targets")
    support_fingers = set(stance.get("support_fingers", [1, 2, 3, 4, 5]))
    lifted_fingers = set(stance.get("lifted_fingers", []))
    if support_fingers | lifted_fingers != set(range(1, 6)) or support_fingers & lifted_fingers:
        raise ValueError("support and lifted fingers must partition fingers 1-5")
    mujoco.mj_resetData(model, data)
    initial = np.asarray(stance.get("settled_joint_positions_rad", target), dtype=np.float64)
    if initial.shape != (20,):
        raise ValueError("stance requires twenty settled joint positions")
    data.qpos[qidx] = initial
    data.ctrl[:] = target
    mujoco.mj_forward(model, data)
    ground = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ground")
    pad_geoms = [
        next(
            g
            for g in range(model.ngeom)
            if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
            and mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, int(model.geom_dataid[g]))
            == f"finger{i}_tip_link_collision"
        )
        for i in range(1, 6)
    ]
    for contact in data.contact:
        if ground not in (contact.geom1, contact.geom2):
            raise ValueError("initial pose has self-contact")
        geom = contact.geom2 if contact.geom1 == ground else contact.geom1
        if geom not in pad_geoms or contact.dist < -0.0002:
            raise ValueError("initial pose has non-fingertip or deep ground penetration")
    duration = 4.0
    for _ in range(round(duration / model.opt.timestep)):
        mujoco.mj_step(model, data)

    palm = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "palm_link")
    distal_ids = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"finger{i}_link4") for i in range(1, 6)
    ]
    tips = np.zeros(5, dtype=bool)
    for contact in data.contact:
        if ground not in (contact.geom1, contact.geom2):
            continue
        geom = contact.geom2 if contact.geom1 == ground else contact.geom1
        body = int(model.geom_bodyid[geom])
        if body == palm or geom not in pad_geoms:
            raise ValueError("settled stance uses a non-fingertip ground contact")
        tips[pad_geoms.index(geom)] = True
    expected = np.array([i in support_fingers for i in range(1, 6)])
    if not np.array_equal(tips, expected):
        raise ValueError(f"settled stance contacts {tips.tolist()}, expected {expected.tolist()}")

    root_quat = data.qpos[3:7].copy()
    centroid = data.xpos[distal_ids[1:]].mean(axis=0) - data.xpos[palm]
    yaw = math.atan2(centroid[1], centroid[0])
    control_quat = np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
    root_conjugate = root_quat * [1, -1, -1, -1]
    offset = np.empty(4)
    mujoco.mju_mulQuat(offset, root_conjugate, control_quat)
    tip_sites = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"finger{i}_tip") for i in range(1, 6)
    ]
    min_lifted_height = float(stance.get("min_lifted_tip_height_m", 0.0))
    for finger in lifted_fingers:
        if data.site_xpos[tip_sites[finger - 1], 2] < min_lifted_height:
            raise ValueError(f"lifted finger {finger} is too close to the ground")
    nominal_tips = [
        quat_rotate_inverse(control_quat, data.site_xpos[site] - data.xpos[palm]).tolist()
        for site in tip_sites
    ]
    stance.update(
        settle_seconds=duration,
        palm_position_m=data.qpos[:3].tolist(),
        palm_height_m=float(data.qpos[2]),
        palm_quat_wxyz=root_quat.tolist(),
        settled_root_pos_m=data.qpos[:3].tolist(),
        settled_root_quat_wxyz=root_quat.tolist(),
        settled_joint_positions_rad=data.qpos[qidx].tolist(),
        control_frame_forward_yaw_rad=yaw,
        control_frame_offset_wxyz=offset.tolist(),
        nominal_tip_positions_v_m=nominal_tips,
    )
    STANCE_PATH.write_text(json.dumps(stance, indent=2) + "\n")
    print(f"saved {len(support_fingers)}-tip stance calibration to {STANCE_PATH}")
    return stance


if __name__ == "__main__":
    main()
