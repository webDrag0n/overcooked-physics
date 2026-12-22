"""Export a static official scene with instanced meshes. Requires trimesh 4.6 and scipy."""

from argparse import ArgumentParser
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image
import trimesh as tm
from overcooked_ai_py.mdp.overcooked_mdp import SoupState

from overcooked_physics import OvercookedPhysicsEnv
from overcooked_physics.items import ItemSpec

SCENES = Path(__file__).resolve().parents[1] / "src/overcooked_physics/scenes"

# Approximate the finishes for a metallic/roughness renderer. The MuJoCo
# preview uses a specular highlight model and does not require PBR inputs.
METALS = {"steel_brushed": 0.84, "station_brass": 0.82, "copper": 0.90, "bot_frame": 0.35}
ROUGHNESS = {
    "bot_glass": 0.15,
    "bot_lens": 0.09,
    "steel_brushed": 0.31,
    "rubber_black": 0.8,
    "station_glass": 0.17,
    "food_dish": 0.23,
    "food_tomato": 0.32,
    "food_broth": 0.18,
}


def _material(model, i):
    j = model.geom_matid[i]
    name = model.mat(j).name if j >= 0 else f"indicator_{i}"
    rgba = model.geom_rgba[i]
    if j >= 0 and np.array_equal(rgba, [0.5, 0.5, 0.5, 1.0]):
        rgba = model.mat_rgba[j]
    # MJCF tints are specified for display. glTF base colour factors are linear.
    linear = np.where(rgba <= 0.04045, rgba / 12.92, ((rgba + 0.055) / 1.055) ** 2.4)
    image = None
    if j >= 0:
        for t in np.atleast_1d(model.mat_texid[j]):
            if t >= 0:
                shape = (model.tex_height[t], model.tex_width[t], model.tex_nchannel[t])
                start = model.tex_adr[t]
                image = Image.fromarray(model.tex_data[start : start + np.prod(shape)].reshape(shape))
                break
    emission = float(model.mat_emission[j]) if j >= 0 else 0.1
    gloss = float(model.mat_specular[j]) if j >= 0 else 0.25
    return tm.visual.material.PBRMaterial(
        name=name,
        baseColorFactor=linear,
        baseColorTexture=image,
        metallicFactor=METALS.get(name, 0.0),
        roughnessFactor=ROUGHNESS.get(name, 0.68 - 0.55 * gloss),
        emissiveFactor=linear[:3] * emission,
        emissiveTexture=image if emission else None,
    )


def _compiled_mesh(model, index):
    # Compiled coordinates already include the scale and mesh centring.
    # Split at texture/normal seams since glTF uses a single vertex index.
    s = slice(model.mesh_faceadr[index], model.mesh_faceadr[index] + model.mesh_facenum[index])
    indices = (model.mesh_face[s], model.mesh_facenormal[s], model.mesh_facetexcoord[s])
    unique, faces = np.unique(np.stack(indices, axis=-1).reshape(-1, 3), axis=0, return_inverse=True)
    v, n, t = unique.T
    vertices = model.mesh_vert[model.mesh_vertadr[index] + v]
    normals = model.mesh_normal[model.mesh_normaladr[index] + n]
    mesh = tm.Trimesh(vertices, faces.reshape(-1, 3), vertex_normals=normals, process=False)
    uv = None
    if model.mesh_texcoordadr[index] >= 0:
        uv = model.mesh_texcoord[model.mesh_texcoordadr[index] + t].copy()
        uv[:, 1] = 1 - uv[:, 1]
    # At sharp corners MuJoCo may share a smooth normal with an opposing
    # face. Give those triangles their own normals before exporting to glTF.
    sharp = np.any(np.einsum("ijk,ik->ij", normals[mesh.faces], mesh.face_normals) < 0.10, axis=1)
    if np.any(sharp):
        faces = mesh.faces.copy()
        split = faces[sharp].ravel()
        faces[sharp] = np.arange(len(split)).reshape(-1, 3) + len(vertices)
        vertices = np.vstack([vertices, vertices[split]])
        normals = np.vstack([normals, np.repeat(mesh.face_normals[sharp], 3, axis=0)])
        if uv is not None:
            uv = np.vstack([uv, uv[split]])
        keep, indices = np.unique(faces, return_inverse=True)
        mesh = tm.Trimesh(vertices[keep], indices.reshape(-1, 3), vertex_normals=normals[keep], process=False)
        if uv is not None:
            uv = uv[keep]
    return mesh, uv


def _geometry(model, i, material):
    kind = mujoco.mjtGeom
    shape = mujoco.mjtGeom(model.geom_type[i])
    size = model.geom_size[i]
    x, y, z = size
    uv = None
    if shape == kind.mjGEOM_MESH:
        mesh, uv = _compiled_mesh(model, model.geom_dataid[i])
    elif shape == kind.mjGEOM_PLANE:
        mesh = tm.Trimesh([[-x, -y, 0], [x, -y, 0], [x, y, 0], [-x, y, 0]], [[0, 1, 2], [0, 2, 3]])
    elif shape == kind.mjGEOM_BOX:
        mesh = tm.creation.box(2 * size).smooth_shaded
    elif shape == kind.mjGEOM_CYLINDER:
        mesh = tm.creation.cylinder(radius=x, height=2 * y, sections=48).smooth_shaded
    elif shape == kind.mjGEOM_CAPSULE:
        mesh = tm.creation.capsule(radius=x, height=2 * y, count=(16, 24))
    elif shape in (kind.mjGEOM_SPHERE, kind.mjGEOM_ELLIPSOID):
        mesh = tm.creation.uv_sphere(count=(16, 12))
        mesh.apply_scale(x if shape == kind.mjGEOM_SPHERE else size)
    else:
        raise ValueError(f"Unsupported MuJoCo shape {shape}")
    if uv is None and material.baseColorTexture is not None:
        j = model.geom_matid[i]
        # Local XY projection for planar decals and floors. Wrap timber and
        # tile around the edges of a box using the other two coordinates.
        p = mesh.vertices + mesh.extents * 0.5
        # MuJoCo generates primitive coordinates from the top-left of a
        # [-1, 1] unit shape. Uniform mapping keeps this two-metre period.
        p = p / (2 if model.mat_texuniform[j] else np.maximum(mesh.extents, 1e-9))
        uv = p[:, :2].copy()
        if shape == kind.mjGEOM_BOX:
            axis = np.abs(mesh.vertex_normals).argmax(axis=1)
            uv[axis == 0] = p[axis == 0, 1:]
            uv[axis == 1] = p[axis == 1, ::2]
        uv[:, 0] *= model.mat_texrepeat[j, 0]
        uv[:, 1] = 1 - (np.max(uv[:, 1]) - uv[:, 1]) * model.mat_texrepeat[j, 1]
    mesh.visual = tm.visual.TextureVisuals(uv=uv, material=material)
    return mesh


def _transform(pos, mat):
    result = np.eye(4)
    result[:3, :3] = mat.reshape(3, 3)
    result[:3, 3] = pos
    return result


def make_scene(env, body=None):
    """Snapshot current visible geoms in world coordinates, metres, Z up."""
    kitchen = env._physics
    m, d = kitchen.model, kitchen.data
    if body is not None:
        m.body(body)  # Fail early on a misspelled body name.
    scene = tm.Scene()
    materials, instances = {}, {}
    bodies = {0: scene.graph.base_frame}

    def add_body(b):
        if b not in bodies:
            p = m.body_parentid[b]
            if body and m.body(b).name == f"{body}_ladle":
                # The independent mocap tool travels with its holder when
                # centring a standalone robot for export.
                p = m.body(body).id
            base = _transform(d.xpos[p], d.xmat[p])
            pose = _transform(d.xpos[b], d.xmat[b])
            bodies[b] = m.body(b).name
            scene.graph.update(frame_from=add_body(p), frame_to=bodies[b], matrix=np.linalg.solve(base, pose))
        return bodies[b]

    for i in range(m.ngeom):
        b = m.geom_bodyid[i]
        parent = m.body(b).name
        if m.geom_rgba[i, 3] == 0 or m.geom_group[i] >= 3:
            continue
        if body and parent != body and not parent.startswith(body + "_"):
            continue
        add_body(b)
        key = (m.geom_matid[i], tuple(m.geom_rgba[i]))
        if key not in materials:
            materials[key] = _material(m, i)
        mat = materials[key]
        signature = (key, m.geom_type[i], m.geom_dataid[i], tuple(m.geom_size[i]))
        if signature not in instances:
            mesh_id = m.geom_dataid[i]
            kind = m.mesh(mesh_id).name if mesh_id >= 0 else mujoco.mjtGeom(m.geom_type[i]).name[7:].lower()
            name = f"{kind}_{mat.name}_{len(instances)}"
            instances[signature] = name
            scene.geometry[name] = _geometry(m, i, mat)
        local = np.linalg.solve(_transform(d.xpos[b], d.xmat[b]), _transform(d.geom_xpos[i], d.geom_xmat[i]))
        node = m.geom(i).name or f"{parent}_{mat.name}_{i}"
        scene.graph.update(frame_from=bodies[b], frame_to=node, matrix=local, geometry=instances[signature])
    if body is None:
        cam = m.cam("side").id
        fovy = m.cam_fovy[cam]
        fovx = np.degrees(2 * np.arctan(4 / 3 * np.tan(np.radians(fovy) / 2)))
        scene.camera = tm.scene.Camera(name="side", resolution=(960, 720), fov=(fovx, fovy))
        scene.camera_transform = _transform(d.cam_xpos[cam], d.cam_xmat[cam])
    return scene


def save_glb(scene, path):
    """Convert the coordinate system on a copy, retaining all body hierarchies."""
    output = scene.copy()
    for name, mesh in output.geometry.items():
        mesh.vertex_normals = scene.geometry[name].vertex_normals.copy()
    output.apply_transform(tm.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))

    def set_aspect(tree):
        # trimesh 4.6 derives aspect from the ratio of the FOV angles.
        for camera in tree.get("cameras", []):
            w, h = output.camera.resolution
            camera["perspective"]["aspectRatio"] = float(w / h)

    Path(path).write_bytes(
        tm.exchange.gltf.export_glb(output, include_normals=True, tree_postprocessor=set_aspect)
    )


def make_showcase(env):
    """Stage the food models on the cramped-room counters for a still image."""
    env.reset()
    position = env.mdp.get_pot_locations()[0]
    soup = SoupState.get_soup(position, num_onions=3)
    soup.auto_finish()
    env.state.add_object(soup)
    env._physics.sync_state(env.state)
    for index, (name, x, y, z) in enumerate(
        (
            ("soup", -0.88, 1.14, 0.618),
            ("tomato", -1.18, 1.19, 0.67),
            ("tomato", -1.32, 1.04, 0.67),
            ("tomato", -1.13, 0.992, 0.67),
            ("dish", 1.16, 1.07, 0.612),
            ("dish", 1.41, 1.105, 0.612),
        )
    ):
        env._physics.items.spawn(("preview", index), ItemSpec(name, (0, 0), True), position=(x, y, z))
    return make_scene(env)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--layout", default="cramped_room", help="Layout name, or all for the full set")
    parser.add_argument("--showcase", action="store_true", help="Also stage the cramped-room food display")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    layouts = [args.layout]
    if args.layout == "all":
        layouts = [p.stem.removeprefix("official_") for p in sorted(SCENES.glob("official_*.xml"))]
    for layout in layouts:
        env = OvercookedPhysicsEnv(layout_name=layout)
        try:
            save_glb(make_scene(env), args.output_dir / f"{layout}.glb")
        finally:
            env.close()
    env = OvercookedPhysicsEnv()
    try:
        if args.showcase:
            save_glb(make_showcase(env), args.output_dir / "showcase.glb")
            env.reset()
        for robot in ("robot_A", "robot_B"):
            scene = make_scene(env, robot)
            root = scene.graph[robot][0]
            scene.graph.update(
                frame_to=robot, matrix=tm.transformations.translation_matrix([0, 0, root[2, 3]])
            )
            save_glb(scene, args.output_dir / f"{robot}.glb")
        tool = "robot_A_ladle"
        scene = make_scene(env, tool)
        scene.graph.update(frame_to=tool, matrix=np.eye(4))
        scene.graph.update(
            frame_to=tool, matrix=tm.transformations.translation_matrix([0, 0, -scene.bounds[0, 2]])
        )
        save_glb(scene, args.output_dir / "ladle.glb")
        items = env._physics.items
        for name in ("onion", "tomato", "dish", "soup"):
            index = items.spawn(("preview", name), ItemSpec(name, (0, 0), True), position=(0, 0, 0))
            root = f"item_{index}"
            scene = make_scene(env, root)
            scene.graph.update(
                frame_to=root, matrix=tm.transformations.translation_matrix([0, 0, -scene.bounds[0, 2]])
            )
            save_glb(scene, args.output_dir / f"{name}.glb")
    finally:
        env.close()
