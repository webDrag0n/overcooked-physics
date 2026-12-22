"""Build the cabinet, induction hob and serving tray for the official layouts."""

import math
from pathlib import Path
from xml.etree.ElementTree import Element

import numpy as np

from overcooked_physics.geometry import CELL_SIZE, STOVE_DISPLAY_Y, STOVE_KEY_HEIGHT, STOVE_KEY_RADIUS


ASSETS = Path(__file__).resolve().parents[1] / "src/overcooked_physics/scenes/assets/stations"


def _numbers(values):
    return " ".join(f"{value:.7g}" if abs(value) > 1e-10 else "0" for value in values)


class Mesh:
    """Loft circular or rounded-rectangular profiles, batching pieces with the same finish."""

    def __init__(self):
        self.vertices = []
        self.faces = []

    def loft(self, profile, *, offset=(0, 0, 0), copies=1, upright=False, loop=False, steps=3):
        # A profile travels from the underside up the outside and back down the inside.
        # Each row gives (radius, z) or (half width, half depth, corner radius, z).
        rings = []
        for row in profile:
            if len(row) == 2:
                r, z = row
                angles = np.arange(64) * math.tau / 64
                rings.append([(r * math.cos(a), r * math.sin(a), z) for a in angles])
            else:
                x, y, r, z = row
                ring = []
                for i, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
                    for a in np.linspace(i, i + 1, steps + 1) * math.pi / 2:
                        ring.append((sx * (x - r) + r * math.cos(a), sy * (y - r) + r * math.sin(a), z))
                rings.append(ring)
        n = len(rings[0])
        vertices = np.reshape(rings, (-1, 3))
        if upright:
            vertices = vertices[:, [0, 2, 1]] * [1, -1, 1]
        vertices += offset
        for turn in range(copies):
            start = len(self.vertices) + 1
            angle = turn * math.tau / copies
            c, s = math.cos(angle), math.sin(angle)
            self.vertices.extend(vertices @ [[c, s, 0], [-s, c, 0], [0, 0, 1]])
            for i in range(len(rings) if loop else len(rings) - 1):
                a = start + i * n
                b = start + (i + 1) % len(rings) * n
                for j in range(n):
                    k = (j + 1) % n
                    self.faces.extend(((a + j, a + k, b + k), (a + j, b + k, b + j)))
            if not loop:
                end = start + len(vertices) - n
                for j in range(1, n - 1):
                    self.faces.extend(((start, start + j + 1, start + j), (end, end + j, end + j + 1)))

    def panel(self, x, y, radius, z0, z1, bevel, **kwargs):
        self.loft(
            [
                (x - d, y - d, radius - d, z)
                for d, z in ((bevel, z0), (0, z0 + bevel), (0, z1 - bevel), (bevel, z1))
            ],
            **kwargs,
        )

    def save(self, name):
        ASSETS.mkdir(parents=True, exist_ok=True)
        path = ASSETS / f"{name}.obj"
        with path.open("w", encoding="ascii") as stream:
            for xyz in self.vertices:
                stream.write(f"v {_numbers(xyz)}\n")
            # Project across the worktop, with a slight slant for the vertical edges.
            for x, y, z in self.vertices:
                stream.write(f"vt {_numbers((x + 0.5 + z, y + 0.5 + z))}\n")
            for face in self.faces:
                stream.write("f " + " ".join(f"{v}/{v}" for v in face) + "\n")
        return Element("mesh", name=f"station_{name}", file=f"assets/stations/{path.name}")


def _cabinet_meshes():
    top, drawers, pulls, panel = Mesh(), Mesh(), Mesh(), Mesh()
    edge = CELL_SIZE / 2 - 0.001
    top.panel(edge, edge, 0.013, 0.551, 0.600, 0.005)
    stiles = Mesh()
    stiles.panel(0.011, 0.011, 0.004, 0.078, 0.551, 0.002, offset=(0.386, 0.386, 0), copies=4)
    # One face at a time. The layout builder turns these to face the actual aisle.
    panel.loft(
        [
            (0.374, 0.233, 0.009, 0.369),
            (0.374, 0.233, 0.009, 0.385),
            (0.369, 0.228, 0.007, 0.390),
            (0.333, 0.192, 0.006, 0.390),
            (0.327, 0.186, 0.004, 0.382),
        ],
        offset=(0, 0, 0.315),
        upright=True,
    )
    # Beaded panels finish the exposed ends and backs of freestanding runs.
    for x in np.linspace(-0.28, 0.28, 9):
        panel.panel(0.004, 0.183, 0.003, 0.379, 0.386, 0.002, upright=True, offset=(x, 0, 0.315), steps=1)
    for z, h in ((0.218, 0.135), (0.455, 0.094)):
        drawers.loft(
            [
                (0.373, h, 0.009, 0.348),
                (0.373, h, 0.009, 0.362),
                (0.369, h - 0.004, 0.007, 0.366),
                (0.345, h - 0.028, 0.005, 0.366),
                (0.339, h - 0.034, 0.004, 0.359),
            ],
            offset=(0, -0.018, z),
            upright=True,
            steps=2,
        )
        pulls.loft(
            [
                (0.111, 0.025, 0.012, -0.005),
                (0.114, 0.028, 0.015, -0.002),
                (0.114, 0.028, 0.015, 0.002),
                (0.111, 0.025, 0.012, 0.005),
                (0.100, 0.014, 0.006, 0.005),
                (0.100, 0.014, 0.006, -0.005),
            ],
            offset=(0, -0.386, z),
            loop=True,
            steps=2,
        )
    return {"slab": top, "drawers": drawers, "pulls": pulls, "end_panel": panel, "stiles": stiles}


def _hob_meshes():
    steel, glass, enamel, lining, controls, keys = (Mesh() for _ in range(6))
    steel.panel(0.375, 0.375, 0.043, 0.598, 0.617, 0.004)
    glass.panel(0.366, 0.366, 0.037, 0.613, 0.627, 0.003)
    steel.loft([(0.260, 0.626), (0.260, 0.628), (0.256, 0.628), (0.256, 0.626)], loop=True)
    # The pot's physical floor is at 0.77 and the top of its rim is at 0.95.
    enamel.loft(
        [
            (0.166, 0.627),
            (0.187, 0.630),
            (0.204, 0.641),
            (0.217, 0.662),
            (0.222, 0.685),
            (0.236, 0.897),
            (0.240, 0.931),
            (0.244, 0.936),
            (0.244, 0.945),
            (0.239, 0.949),
            (0.223, 0.949),
            (0.219, 0.935),
            (0.204, 0.769),
            (0.190, 0.750),
        ]
    )
    enamel.loft(
        [
            (0.059, 0.092, 0.034, -0.012),
            (0.064, 0.097, 0.039, -0.006),
            (0.064, 0.097, 0.039, 0.006),
            (0.059, 0.092, 0.034, 0.012),
            (0.039, 0.070, 0.023, 0.012),
            (0.034, 0.065, 0.018, 0.006),
            (0.034, 0.065, 0.018, -0.006),
            (0.039, 0.070, 0.023, -0.012),
        ],
        offset=(0.283, 0, 0.865),
        copies=2,
        steps=5,
        loop=True,
    )
    lining.loft(
        [
            (0.190, 0.749),
            (0.207, 0.767),
            (0.224, 0.943),
            (0.222, 0.948),
            (0.217, 0.943),
            (0.204, 0.798),
            (0.199, 0.783),
            (0.189, 0.773),
            (0.177, 0.770),
        ]
    )
    steel.loft([(0.239, 0.948), (0.237, 0.951), (0.222, 0.951), (0.221, 0.948)], loop=True)
    # Mount the controls within the worktop, clear of elbows in the aisle.
    key = (0, -STOVE_KEY_RADIUS, STOVE_KEY_HEIGHT)
    steel.panel(0.055, 0.032, 0.020, -0.081, -0.052, 0.005, offset=key, copies=4)
    controls.panel(0.060, 0.035, 0.021, -0.057, -0.017, 0.005, offset=key, copies=4)
    steel.panel(0.052, 0.030, 0.020, -0.018, -0.012, 0.002, offset=key, copies=4)
    keys.panel(0.046, 0.026, 0.018, -0.014, 0, 0.004, offset=key, copies=4)
    # Small silver bars distinguish the four switches from the progress display.
    for x in (-0.012, 0, 0.012):
        steel.panel(0.003, 0.012, 0.002, -0.001, 0.002, 0.001, offset=(x, *key[1:]), copies=4, steps=1)
    controls.panel(0.217, 0.026, 0.020, 0.625, 0.713, 0.006, offset=(0, STOVE_DISPLAY_Y, 0))
    return {"hob": steel, "glass": glass, "pot": enamel, "lining": lining, "controls": controls, "keys": keys}


def _serve_meshes():
    tray, rail, bell = Mesh(), Mesh(), Mesh()
    tray.panel(0.294, 0.294, 0.036, 0.612, 0.655, 0.007)
    # The centre of the pass remains flush through the hatch, including both ends.
    for x in (-0.292, 0.292):
        rail.panel(0.012, 0.295, 0.010, 0.600, 0.666, 0.004, offset=(x, 0, 0))
    bell.loft(
        [
            (0.063, 0.680),
            (0.065, 0.683),
            (0.064, 0.687),
            (0.056, 0.689),
            (0.055, 0.703),
            (0.050, 0.716),
            (0.040, 0.728),
            (0.025, 0.735),
            (0.007, 0.738),
            (0.007, 0.748),
            (0.016, 0.749),
            (0.016, 0.755),
            (0.013, 0.758),
        ]
    )
    return {"tray": tray, "rail": rail, "bell": bell}


def station_assets():
    meshes = {**_cabinet_meshes(), **_hob_meshes(), **_serve_meshes()}
    assets = [mesh.save(name) for name, mesh in meshes.items()]
    for name, color, specular, shininess in (
        ("lacquer", "0.115 0.315 0.30", "0.22", "0.36"),
        ("recess", "0.046 0.108 0.112", "0.10", "0.12"),
        ("brass", "0.86 0.60 0.28", "0.80", "0.50"),
        ("glass", "0.046 0.072 0.088", "0.55", "0.80"),
        ("enamel", "0.79 0.17 0.075", "0.68", "0.54"),
        ("lining", "0.87 0.78 0.61", "0.42", "0.42"),
        ("switch", "0.05 0.56 0.32", "0.5", "0.45"),
    ):
        assets.append(
            Element(
                "material", name=f"station_{name}", rgba=color + " 1", specular=specular, shininess=shininess
            )
        )
    return assets


def _collision(kind, pos, size, **kwargs):
    return Element("geom", type=kind, pos=pos, size=size, rgba="0.1 0.1 0.1 0", **kwargs)


def _visual(kind, material, pos="0 0 0", **kwargs):
    return Element(
        "geom", type=kind, pos=pos, material=material, mass="0", contype="0", conaffinity="0", **kwargs
    )


def _part(mesh, material, pos="0 0 0"):
    return _visual("mesh", material, pos, mesh=f"station_{mesh}")


def _pot_contacts():
    # Physics._set_pot updates the sixth geom of each pot, including its size.
    parts = [
        _collision("cylinder", "0 0 0.69", "0.23 0.08"),
        _collision("box", "-0.27 0 0.71", "0.06 0.04 0.025"),
        _collision("box", "0.27 0 0.71", "0.06 0.04 0.025"),
        _collision("box", f"0 {STOVE_DISPLAY_Y} 0.70", "0.20 0.025 0.012"),
        Element(
            "geom",
            type="box",
            pos=f"-0.20 {STOVE_DISPLAY_Y} 0.72",
            size="0.001 0.018 0.012",
            rgba="0.95 0.55 0.10 1",
        ),
    ]
    for count, radius, z, size in (
        (12, 0.23, 0.85, "0.025 0.065 0.10"),
        (4, STOVE_KEY_RADIUS, STOVE_KEY_HEIGHT - 0.035, "0.035 0.06 0.035"),
    ):
        for index in range(count):
            angle = 2 * np.pi * index / count
            parts.append(
                _collision(
                    "box",
                    f"{radius * np.cos(angle)} {radius * np.sin(angle)} {z}",
                    size,
                    quat=f"{np.cos(angle / 2)} 0 0 {np.sin(angle / 2)}",
                )
            )
    return parts


def station_geoms(name):
    half = CELL_SIZE / 2
    parts = [_collision("box", "0 0 0.30", f"{half} {half} 0.30")]
    if name == "pot":
        parts.extend(_pot_contacts())
    elif name == "serve":
        parts.append(_collision("box", "0 0 0.63", "0.30 0.30 0.025"))
    parts.extend(
        [
            _visual("box", "rubber_black", "0 0 0.043", size="0.370 0.370 0.043"),
            _visual("box", "station_recess", "0 0 0.316", size="0.370 0.370 0.236"),
            _visual("box", "station_recess", "0 0 0.077", size="0.394 0.394 0.004"),
            _part("stiles", "station_lacquer"),
            _part("slab", "quartz"),
        ]
    )
    if name in ("onion", "tomato", "dish"):
        parts.append(Element("include", file=f"../items/{name}.xml"))
    elif name == "pot":
        parts.extend(
            [
                _part("hob", "steel_brushed"),
                _part("glass", "station_glass"),
                _part("pot", "station_enamel"),
                _part("lining", "station_lining"),
                _part("controls", "station_glass"),
                _part("keys", "station_switch"),
                _visual("mesh", "food_broth", "0 0 0.875", mesh="food_pot_broth", rgba="0 0 0 0"),
            ]
        )
    return parts


def serving_direction(mdp, x, y):
    """Return the outward world direction of a hatch, opposite the robot's aisle."""
    width, height = mdp.shape
    if x == width - 1:
        return (1, 0)
    if y == height - 1:
        return (0, -1)
    # The inland pass on asymmetric_advantages opens towards the north counter.
    return (0, 1)


def cabinet_faces(mdp, x, y):
    width, height = mdp.shape
    faces = []
    has_drawers = False
    for dx, dy in ((0, -1), (-1, 0), (1, 0), (0, 1)):
        nx, ny = x + dx, y + dy
        inside = 0 <= nx < width and 0 <= ny < height
        if inside and mdp.terrain_mtx[ny][nx] != " ":
            continue
        front = inside and not has_drawers
        angle = math.atan2(dx, dy)
        face = _part("drawers" if front else "end_panel", "station_lacquer")
        face.set("euler", _numbers((0, 0, angle)))
        faces.append(face)
        if front:
            handles = _part("pulls", "station_brass")
            handles.set("euler", face.get("euler"))
            faces.append(handles)
            has_drawers = True

    if mdp.terrain_mtx[y][x] == "S":
        dx, dy = serving_direction(mdp, x, y)
        for part, mat in (("tray", "oak"), ("rail", "steel_brushed")):
            geom = _part(part, mat)
            geom.set("euler", _numbers((0, 0, math.atan2(dx, -dy))))
            faces.append(geom)
        faces.append(
            _visual(
                "plane",
                "mat_serve",
                _numbers((0, -0.344 if dy > 0 else 0.344, 0.602)),
                size=".176 .038 .001",
                group="3",
            )
        )
        faces.append(
            Element(
                "site",
                name=f"serve_{x}_{y}_handoff",
                pos=_numbers((0.56 * dx, 0.56 * dy, 0.655)),
                size="0.001",
                rgba="0 0 0 0",
            )
        )
    return faces
