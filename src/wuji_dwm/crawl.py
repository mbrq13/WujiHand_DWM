"""Opt-in v1.0.2 physics and policy interface for the crawl experiments."""

from xml.etree import ElementTree as ET

import mujoco
import numpy as np

from .env import MODEL, STANCE

CALIBRATION = STANCE.with_name("crawl_stance.json")
URDF = MODEL.parent.parent / "repositories/mujoco-sim/wuji_hand_description/urdf/right.urdf"
WIDTHS = (20, 3, 3, 20, 3)


def build_model(payload, path=MODEL):
    root = ET.parse(path).getroot()
    compiler = root.find("compiler")
    compiler.set("meshdir", str((path.parent / compiler.get("meshdir")).resolve()))
    palm = root.find(".//body[@name='palm_link']")
    # The fixed-base source MJCF omitted the root inertial. Use its paired URDF.
    robot = ET.parse(URDF).getroot()
    source = robot.find(".//link[@name='palm_link']/inertial")
    pos = source.find("origin").get("xyz")
    tensor = source.find("inertia")
    ET.SubElement(
        palm,
        "inertial",
        pos=pos,
        mass=source.find("mass").get("value"),
        fullinertia=" ".join(tensor.get(k) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")),
    )
    # Fuse the fixed 4 g tips in their URDF frames. Compiling inertials alone
    # avoids loading a second set of meshes or changing the MJCF collisions.
    for link in robot.findall("link"):
        for geom in link.findall("visual") + link.findall("collision"):
            link.remove(geom)
    fused = mujoco.MjModel.from_xml_string(ET.tostring(robot, encoding="unicode"))
    for i in range(1, 6):
        name = f"finger{i}_link4"
        body = fused.body(name)
        inertial = palm.find(f".//body[@name='{name}']/inertial")
        for attr, value in (
            ("pos", body.ipos),
            ("quat", body.iquat),
            ("diaginertia", body.inertia),
        ):
            inertial.set(attr, " ".join(map(str, value)))
    if payload:
        # Point-mass approximation at palm COM, with a small positive inertia.
        module = ET.SubElement(palm, "body", name="payload")
        ET.SubElement(module, "inertial", mass=".08", pos=pos, diaginertia="1e-8 1e-8 1e-8")
    for i in range(1, 6):
        geom = root.find(f".//geom[@mesh='finger{i}_tip_link_collision']")
        geom.set("priority", "1")
        geom.set("friction", ".88 .005 .0001")
    for actuator in root.findall("./actuator/position"):
        actuator.set("kp", str(float(actuator.get("kp")) * 18.7))
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def history_order(length):
    frames = np.arange(length * sum(WIDTHS)).reshape(length, -1)
    return np.concatenate(
        [term.ravel() for term in np.split(frames, np.cumsum(WIDTHS)[:-1], axis=1)]
    )


def domain_bounds(cfg):
    """Effort, payload displacement in V, palm mass factor, palm COM in B, gyro bias."""
    radius = [0.01, 0.01, 0.015] if cfg.crawl_phase == "adapt" else [0.0] * 3
    radius += [0.0, *([cfg.palm_com_radius_m] * 3), *([cfg.gyro_bias_radius] * 3)]
    low, high = np.array([-np.array(radius), radius])
    low[3], high[3] = cfg.palm_mass_range
    return np.r_[1.0, low], np.r_[1.5, high]


def apply_domain(model, base, params, rotation, payload):
    """Same assignments for NumPy and per-world Torch arrays."""
    model["jnt_actfrcrange"][..., 1:, :] = base["jnt_actfrcrange"][1:] * params[..., 0, None, None]
    model["body_mass"][..., 1] = base["body_mass"][1] * params[..., 4]
    model["body_inertia"][..., 1, :] = base["body_inertia"][1] * params[..., 4, None]
    model["body_ipos"][..., 1, :] = base["body_ipos"][1] + params[..., 5:8]
    if payload:
        model["body_ipos"][..., -1, :] = base["body_ipos"][-1] + params[..., 1:4] @ rotation.T


DOMAIN_FIELDS = ("jnt_actfrcrange", "body_mass", "body_inertia", "body_ipos")


def continue_base(cfg, seed, actor, critic, ppo, fingerprints):
    """Transfer only the matching completed 8000-update crawl baseline."""
    import torch

    source = torch.load(cfg["crawl_checkpoint"], map_location="cpu", weights_only=False)
    original = source["config"]
    env = original["env"]
    if (
        source["seed"] != seed
        or source["actor_updates"] != 8000
        or original.get("ppo_action_distribution") != "clipped_normal"
        or env.get("crawl_phase") != "base"
        or original["num_envs"] != 4096
        or env != (cfg["env"] | {"crawl_phase": "base", "lift_weight": 6.25})
        or original.get("lift_weight_final") != 0.625
        or any(
            source["artifact_hashes"][key] != fingerprints[key]
            for key in ("stance_sha256", "urdf_sha256", "mjcf_sha256")
        )
    ):
        raise ValueError("adaptation requires a matching 8000-update crawl_base checkpoint")
    actor.load_state_dict(source["actor"])
    critic.load_state_dict(source["critic"])
    ppo.optimizer.load_state_dict(source["ppo_optimizer"])
    with torch.no_grad():
        ppo.log_std.copy_(source["ppo_log_std"])
