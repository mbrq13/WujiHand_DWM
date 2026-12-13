"""Distal-link geometry and contact classification for the WUJI scene."""

import mujoco
import numpy as np

FINGERS = ("thumb", "index", "middle", "ring", "little")
SURFACES = ("pad", "distal", "lateral", "dorsal", "proximal")
DISTAL = np.array([0.0, 0.0, 1.0])


def mesh_triangles(model, geom, *, hull):
    """Return mesh vertices/triangles in the parent body frame."""
    mesh = model.geom_dataid[geom]
    start = model.mesh_vertadr[mesh]
    vertices = model.mesh_vert[start : start + model.mesh_vertnum[mesh]].astype(float)
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, model.geom_quat[geom])
    vertices = vertices @ rotation.reshape(3, 3).T + model.geom_pos[geom]
    if hull:
        graph = model.mesh_graph[model.mesh_graphadr[mesh] :]
        if model.mesh_graphadr[mesh] < 0:
            raise ValueError(f"missing collision hull for mesh {mesh}")
        nv, nf = graph[:2]
        start = 2 + 3 * nv + 3 * nf
        faces = graph[start : start + 3 * nf].reshape(-1, 3)
        vertices_on_surface = vertices[np.unique(faces)]
    else:
        start = model.mesh_faceadr[mesh]
        faces = model.mesh_face[start : start + model.mesh_facenum[mesh]]
        vertices_on_surface = vertices
    return vertices_on_surface, vertices[faces]


def face_planes(vertices, triangles):
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    area2 = np.linalg.norm(normals, axis=-1)
    keep = area2 > 1e-12
    normals, area2, triangles = normals[keep], area2[keep], triangles[keep]
    normals /= area2[:, None]
    offsets = np.einsum("ij,ij->i", normals, triangles[:, 0])
    sign = np.where(normals @ vertices.mean(0) > offsets, -1.0, 1.0)
    return normals * sign[:, None], offsets * sign, area2 / 2


class DistalGeometry:
    def __init__(self, env, pad_axes_local=None):
        model = env.model
        self.bodies = env.distal_bodies.copy()
        self.tip_geoms = env.tip_geoms.copy()
        self.finger_by_geom = {}
        self.collision_planes = {}
        fitted_axes = []
        self.identities = []
        for index, (body, tip_geom) in enumerate(zip(self.bodies, self.tip_geoms), 1):
            joint = model.joint(f"finger{index}_joint4")
            # Each independently checked DIP flexes +Z toward the palmar side.
            # Compute the sign from the joint and fit the direction to its pad cap.
            inward = np.cross(joint.axis, DISTAL)
            inward /= np.linalg.norm(inward)
            vertices, triangles = mesh_triangles(model, tip_geom, hull=True)
            normals, _, area = face_planes(vertices, triangles)
            palmar_faces = normals @ inward >= 0.8
            axis = area[palmar_faces] @ normals[palmar_faces]
            fitted_axes.append(axis / np.linalg.norm(axis))
            collision_meshes = {}
            visual_meshes = {}
            for geom in np.flatnonzero(model.geom_bodyid == body):
                name = model.mesh(model.geom_dataid[geom]).name
                if model.geom_contype[geom] or model.geom_conaffinity[geom]:
                    self.finger_by_geom[int(geom)] = index - 1
                    verts, tri = mesh_triangles(model, geom, hull=True)
                    self.collision_planes[int(geom)] = face_planes(verts, tri)[:2]
                    collision_meshes[int(geom)] = name
                else:
                    visual_meshes[int(geom)] = name
            self.identities.append(
                dict(
                    finger=FINGERS[index - 1],
                    body=model.body(body).name,
                    joints=[model.joint(f"finger{index}_joint{j}").name for j in range(1, 5)],
                    dip_axis_local=joint.axis.tolist(),
                    site=model.site(env.tip_sites[index - 1]).name,
                    site_local_m=model.site_pos[env.tip_sites[index - 1]].tolist(),
                    tip_geom_id=int(tip_geom),
                    collision_meshes=collision_meshes,
                    visual_meshes=visual_meshes,
                )
            )
        self.surface_axes = np.asarray(fitted_axes)
        self.axes = np.asarray(self.surface_axes if pad_axes_local is None else pad_axes_local)
        self.axes = self.axes / np.linalg.norm(self.axes, axis=-1, keepdims=True)

    def surface_normals(self, geoms, local_points, toward_ground):
        result = np.zeros_like(local_points)
        for geom in np.unique(geoms):
            selected = geoms == geom
            normals, offsets = self.collision_planes[int(geom)]
            gaps = offsets - local_points[selected] @ normals.T
            # A contact at an edge can have several incident faces. Choose the
            # exposed face facing the ground among planes within 0.08 mm.
            near = gaps <= gaps.min(axis=1, keepdims=True) + 8e-5
            alignment = np.where(near, toward_ground[selected] @ normals.T, -np.inf)
            result[selected] = normals[alignment.argmax(axis=1)]
        return result

    def classify(self, fingers, normals):
        palmar = self.surface_axes[fingers].copy()
        palmar[:, 2] = 0
        palmar /= np.linalg.norm(palmar, axis=-1, keepdims=True)
        inward = np.sum(normals * palmar, axis=-1)
        across = np.abs(np.sum(normals * np.cross(DISTAL, palmar), axis=-1))
        distal = normals[:, 2]
        return np.stack((inward, distal, across, -inward, -distal), axis=-1).argmax(-1)


def pad_tilt_deg(rotations, axes):
    """Signed elevation of the palmar axis, positive as it tilts toward the nail."""
    return np.degrees(np.arcsin(np.clip(np.sum(rotations[..., 2, :] * axes, axis=-1), -1, 1)))
