import hashlib
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

from overcooked_physics.recording import file_sha256


def scene_dependencies(scene_file):
    scene_file = Path(scene_file).resolve()
    scene_root = scene_file.parent
    visited = set()
    active = set()

    def visit(current):
        if current in active:
            raise ValueError(f"Cyclic MJCF include: {current}")
        if current in visited:
            return
        if not current.is_file():
            raise FileNotFoundError(f"MJCF include not found: {current}")
        active.add(current)
        if current.suffix.lower() not in (".xml", ".mjcf"):
            active.remove(current)
            visited.add(current)
            return
        root = ET.parse(current).getroot()
        for element in root.iter():
            if element.tag not in ("include", "texture", "mesh", "skin", "hfield", "model"):
                continue
            filename = element.get("file")
            if not filename:
                if element.tag == "include":
                    raise ValueError(f"MJCF include without a file attribute in {current}")
                continue
            base = current.parent if element.tag == "include" else scene_root
            dependency = (base / filename).resolve()
            if not dependency.is_relative_to(scene_root):
                raise ValueError(f"Scene dependency escapes its scene directory: {dependency}")
            visit(dependency)
        active.remove(current)
        visited.add(current)

    visit(scene_file)
    return sorted(
        (path for path in visited if path != scene_file),
        key=lambda path: path.relative_to(scene_root).as_posix(),
    )


def scene_asset_manifest(scene_file):
    scene_file = Path(scene_file).resolve()
    return [
        {
            "path": path.relative_to(scene_file.parent).as_posix(),
            "sha256": file_sha256(path),
        }
        for path in scene_dependencies(scene_file)
    ]


def scene_bundle_sha256(scene_file):
    scene_file = Path(scene_file).resolve()
    digest = hashlib.sha256()
    entries = [("scene.xml", scene_file)]
    entries.extend((path.relative_to(scene_file.parent).as_posix(), path) for path in scene_dependencies(scene_file))
    for logical_path, path in entries:
        digest.update(logical_path.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def scene_metadata(scene_file):
    scene_file = Path(scene_file).resolve()
    return {
        "scene_sha256": file_sha256(scene_file),
        "scene_bundle_sha256": scene_bundle_sha256(scene_file),
        "scene_assets": scene_asset_manifest(scene_file),
    }


def copy_scene_bundle(scene_file, output_dir, scene_name="scene.xml"):
    scene_file = Path(scene_file).resolve()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dependencies = scene_dependencies(scene_file)
    shutil.copyfile(scene_file, output_dir / scene_name)
    for dependency in dependencies:
        relative = dependency.relative_to(scene_file.parent)
        destination = output_dir / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(dependency, destination)
    return output_dir / scene_name


def validate_scene_bundle(scene_file, expected):
    scene_file = Path(scene_file).resolve()
    if file_sha256(scene_file) != expected["scene_sha256"]:
        raise ValueError("The replay scene hash differs from the recorded scene")
    for asset in expected.get("scene_assets", []):
        asset_path = scene_file.parent / asset["path"]
        if not asset_path.is_file():
            raise ValueError(f"Recorded scene asset is missing: {asset_path}")
        if file_sha256(asset_path) != asset["sha256"]:
            raise ValueError(f"Recorded scene asset hash differs: {asset_path}")
    if "scene_bundle_sha256" in expected:
        if scene_bundle_sha256(scene_file) != expected["scene_bundle_sha256"]:
            raise ValueError("The replay scene bundle differs from the recorded scene")


def flatten_scene(scene_file):
    scene_file = Path(scene_file).resolve()
    scene_dependencies(scene_file)

    def expand(element, base, active):
        children = []
        for child in list(element):
            if child.tag == "include":
                include_path = (base / child.get("file")).resolve()
                if include_path in active:
                    raise ValueError(f"Cyclic MJCF include: {include_path}")
                included_root = ET.parse(include_path).getroot()
                expand(included_root, include_path.parent, active | {include_path})
                children.extend(list(included_root))
            else:
                expand(child, base, active)
                children.append(child)
        element[:] = children

    root = ET.parse(scene_file).getroot()
    expand(root, scene_file.parent, {scene_file})
    ET.indent(root, space="  ")
    return root


def flatten_scene_xml(scene_file):
    return ET.tostring(flatten_scene(scene_file), encoding="unicode")


def load_mujoco_model(scene_file):
    import mujoco

    scene_file = Path(scene_file).resolve()
    root = flatten_scene(scene_file)
    assets = {}
    for element in root.iter():
        if element.tag not in ("texture", "mesh", "skin", "hfield"):
            continue
        filename = element.get("file")
        if filename:
            path = (scene_file.parent / filename).resolve()
            if not path.is_relative_to(scene_file.parent):
                raise ValueError(f"Scene asset escapes its scene directory: {path}")
            assets[filename] = path.read_bytes()
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"), assets=assets)
