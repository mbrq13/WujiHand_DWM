"""Generate an independent floating-base scene from the pinned first-generation MJCF."""

from pathlib import Path
from xml.etree import ElementTree as ET
import json

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/repositories/mujoco-sim/wuji_hand_description/mjcf/right.xml"
TARGET = ROOT / "outputs/assets/wuji_right_locomotion.xml"


def main() -> Path:
    if not SOURCE.exists():
        raise FileNotFoundError(f"{SOURCE}; run scripts/download_dependencies.py")
    root = ET.parse(SOURCE).getroot()
    compiler = root.find("compiler")
    compiler.set("meshdir", "../repositories/mujoco-sim/wuji_hand_description/meshes/right")
    option = root.find("option")
    option.set("timestep", "0.005")
    # MuJoCo Warp does not support the source scene's RK4 integrator.
    # Use Euler for both the CPU and batched physical backends.
    option.set("integrator", "Euler")
    asset = root.find("asset")
    ET.SubElement(
        asset,
        "texture",
        name="stance_floor_checker",
        type="2d",
        builtin="checker",
        rgb1="0.42 0.52 0.40",
        rgb2="0.68 0.76 0.64",
        width="256",
        height="256",
    )
    ET.SubElement(
        asset,
        "material",
        name="stance_floor_material",
        texture="stance_floor_checker",
        texrepeat="25 25",
        texuniform="true",
        reflectance="0",
    )
    world = root.find("worldbody")
    ET.SubElement(
        world,
        "geom",
        name="ground",
        type="plane",
        size="10 10 0.05",
        pos="0 0 0",
        material="stance_floor_material",
        friction="0.88 0.005 0.0001",
    )
    palm = world.find("body")
    stance = json.loads((ROOT / "configs/env/nominal_stance.json").read_text())
    palm_pos = stance.get("palm_position_m", [0.0, 0.0, stance["palm_height_m"]])
    palm.set("pos", " ".join(str(x) for x in palm_pos))
    palm.set("quat", " ".join(str(x) for x in stance["palm_quat_wxyz"]))
    palm.insert(0, ET.Element("freejoint", name="palm_free"))
    ET.SubElement(palm, "site", name="palm_frame", pos="0 0 0", size="0.003")
    for finger in range(1, 6):
        link = next(b for b in palm.iter("body") if b.get("name") == f"finger{finger}_link4")
        geom = next(
            g for g in link.findall("geom") if g.get("mesh") == f"finger{finger}_tip_link_collision"
        )
        ET.SubElement(
            link,
            "site",
            name=f"finger{finger}_tip",
            pos=geom.get("pos"),
            size="0.004",
            rgba="1 0 0 1",
        )
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(root)
    ET.ElementTree(root).write(TARGET, encoding="unicode", xml_declaration=True)
    print(TARGET)
    return TARGET


if __name__ == "__main__":
    main()
