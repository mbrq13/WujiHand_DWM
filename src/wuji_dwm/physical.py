"""Physical diagnostics: endpoint contact forces, contact point slip and COM.

These quantities diagnose support and dynamic recovery without prescribing a
support polygon or a minimum number of loaded fingers.
"""

import mujoco
import numpy as np
import torch


def contact_posture_summary(tilt_sum, non_nail, loaded, touchdowns, steps):
    """Paper contact statistics from supplied distal-link pad axes."""
    contact = loaded > 0
    tilt = np.divide(tilt_sum, loaded, out=np.zeros(5, dtype=float), where=contact)
    planted = np.divide(non_nail, loaded, out=np.zeros(5, dtype=float), where=contact)
    return dict(
        pad_tilt_mean_deg=[float(value) if present else None for value, present in zip(tilt, contact)],
        mean_contact_tilt_deg=float(tilt[contact].mean()) if contact.any() else None,
        worst_contact_tilt_deg=float(tilt[contact].max()) if contact.any() else None,
        worst_tip_planting_fraction=float(planted[contact].min()) if contact.any() else None,
        non_nail_five_finger_participation=bool(
            np.all((touchdowns >= 3) & (non_nail >= 0.05 * steps))
        ),
    )


def cpu_diagnostics(env):
    model, data = env.model, env.data
    force = np.zeros((model.ngeom, 3))
    normal = np.zeros(model.ngeom)
    slip = np.zeros(model.ngeom)
    contact_count = np.zeros(model.ngeom, dtype=np.int32)
    moment = np.zeros(3)
    com = data.subtree_com[env.palm_body].copy()
    for k in range(data.ncon):
        contact = data.contact[k]
        if env.ground_id not in (contact.geom1, contact.geom2):
            continue
        geom = contact.geom2 if contact.geom1 == env.ground_id else contact.geom1
        wrench = np.zeros(6)
        mujoco.mj_contactForce(model, data, k, wrench)
        # MuJoCo contact normal points from geom1 towards geom2.
        sign = 1 if contact.geom1 == env.ground_id else -1
        world_force = sign * contact.frame.reshape(3, 3).T @ wrench[:3]
        body = int(model.geom_bodyid[geom])
        jac = np.zeros((3, model.nv))
        mujoco.mj_jac(model, data, jac, None, contact.pos, body)
        velocity = jac @ data.qvel
        load = max(0.0, wrench[0])
        normal[geom] += load
        slip[geom] += load * np.linalg.norm(velocity[:2])
        force[geom] += world_force
        moment += np.cross(contact.pos - com, world_force)
        contact_count[geom] += 1
    slip /= np.maximum(normal, 1e-12)
    com_jac = np.zeros((3, model.nv))
    mujoco.mj_jacSubtreeCom(model, data, com_jac, env.palm_body)
    return dict(
        geom_force_world=force,
        geom_normal_force=normal,
        geom_slip_m_s=slip,
        geom_contact_count=contact_count,
        com_world=com,
        com_velocity_world=com_jac @ data.qvel,
        contact_moment_com=moment,
    )


def warp_diagnostics(env):
    """Decode the fixed WUJI pyramidal condim=3 contacts, batched on device."""
    if env.model.opt.cone != mujoco.mjtCone.mjCONE_PYRAMIDAL:
        raise ValueError("WUJI diagnostic decoder requires pyramidal contacts")
    c = env.sim.data.contact
    world = c.worldid.long()
    pair = c.geom.long()
    valid = (
        (c.dim == 3)
        & (c.dist <= 0)
        & (world >= 0)
        & (world < env.n)
        & ((pair[:, 0] == env.ground_id) | (pair[:, 1] == env.ground_id))
        & (c.efc_address[:, 0] >= 0)
    )
    valid &= torch.arange(c.dim.shape[0], device=env.device) < env.sim.data.nacon[0]
    lane = world.clamp(0, env.n - 1)
    geom = torch.where(pair[:, 0] == env.ground_id, pair[:, 1], pair[:, 0]).clamp(
        0, env.model.ngeom - 1
    )
    address = c.efc_address.long().clamp(0, env.sim.data.efc.force.shape[1] - 1)
    rows = env.sim.data.efc.force[lane[:, None], address]
    normal = rows.sum(-1).clamp(min=0) * valid
    f1 = (rows[:, 0] - rows[:, 1]) * c.friction[:, 0]
    f2 = (rows[:, 2] - rows[:, 3]) * c.friction[:, 1]
    contact_force = torch.stack((normal, f1 * valid, f2 * valid), -1)
    sign = torch.where(pair[:, 0] == env.ground_id, 1.0, -1.0)
    force = sign[:, None] * torch.einsum("ci,cij->cj", contact_force, c.frame)
    # Contact-point velocity from body spatial velocity at its inertial origin.
    # MuJoCo cvel is expressed at subtree COM, in world orientation.
    body = env.geom_body[geom].long()
    spatial = env.sim.data.cvel[lane, body]
    center = env.sim.data.subtree_com[lane, env.palm_body]
    velocity = spatial[:, 3:] + torch.cross(spatial[:, :3], c.pos - center, dim=-1)
    flat = lane * env.model.ngeom + geom
    shape = (env.n * env.model.ngeom,)
    normal_out = torch.zeros(shape, device=env.device).scatter_add_(0, flat, normal)
    slip = torch.zeros_like(normal_out).scatter_add_(0, flat, normal * velocity[:, :2].norm(dim=-1))
    slip /= normal_out.clamp(min=1e-12)
    forces = torch.zeros(*shape, 3, device=env.device).scatter_add_(
        0, flat[:, None].expand(-1, 3), force
    )
    count = torch.zeros(shape, device=env.device, dtype=torch.int32).scatter_add_(
        0, flat, valid.int()
    )
    com = env.sim.data.subtree_com[:, env.palm_body].clone()
    # Compute system COM velocity from all body inertial point velocities.
    mass = torch.as_tensor(env.model.body_mass.copy(), dtype=torch.float32, device=env.device)
    cv = env.sim.data.cvel
    point_velocity = cv[..., 3:] + torch.cross(
        cv[..., :3], env.sim.data.xipos - com[:, None], dim=-1
    )
    com_v = (point_velocity * mass[None, :, None]).sum(1) / mass.sum()
    moment = torch.zeros(env.n, 3, device=env.device).scatter_add_(
        0, lane[:, None].expand(-1, 3), torch.cross(c.pos - com[lane], force, dim=-1)
    )
    return dict(
        geom_force_world=forces.reshape(env.n, env.model.ngeom, 3),
        geom_normal_force=normal_out.reshape(env.n, -1),
        geom_slip_m_s=slip.reshape(env.n, -1),
        geom_contact_count=count.reshape(env.n, -1),
        com_world=com,
        com_velocity_world=com_v,
        contact_moment_com=moment,
    )


def diagnostics(env):
    if hasattr(env, "sim"):
        return warp_diagnostics(env)
    values = [cpu_diagnostics(e) for e in env.envs]
    return {key: torch.from_numpy(np.stack([v[key] for v in values])) for key in values[0]}
