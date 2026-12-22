"""Lighting, finishes and non-contact furnishings for the cutaway kitchens."""

from math import atan2, cos, pi, sin
from xml.etree.ElementTree import Element, SubElement

from overcooked_physics.geometry import CELL_SIZE, grid_to_world
from station_visuals import Mesh, serving_direction


def numbers(values):
    return " ".join(f"{v:.7g}" for v in values)


def _kitchenware():
    # Radius and height in metres, from base to lip. Reuse each mesh across layouts.
    profiles = {
        "shade": [
            (0.096, 0),
            (0.100, 0.006),
            (0.100, 0.012),
            (0.086, 0.019),
            (0.064, 0.054),
            (0.033, 0.076),
            (0.022, 0.080),
            (0.022, 0.099),
        ],
        "pitcher": [
            (0.046, 0),
            (0.054, 0.004),
            (0.057, 0.012),
            (0.057, 0.197),
            (0.053, 0.209),
            (0.039, 0.225),
            (0.019, 0.234),
            (0.017, 0.243),
            (0.017, 0.310),
            (0.022, 0.314),
            (0.022, 0.325),
        ],
        "planter": [
            (0.071, 0),
            (0.077, 0.006),
            (0.094, 0.114),
            (0.102, 0.116),
            (0.104, 0.138),
            (0.101, 0.142),
            (0.087, 0.142),
            (0.085, 0.128),
            (0.080, 0.110),
        ],
        "bowl": [
            (0.058, 0),
            (0.069, 0.003),
            (0.072, 0.014),
            (0.095, 0.024),
            (0.118, 0.044),
            (0.134, 0.070),
            (0.140, 0.093),
            (0.138, 0.096),
            (0.133, 0.096),
            (0.122, 0.068),
            (0.102, 0.044),
            (0.071, 0.029),
            (0.046, 0.023),
        ],
        "skillet": [
            (0.088, 0),
            (0.101, 0.008),
            (0.116, 0.037),
            (0.119, 0.048),
            (0.114, 0.050),
            (0.101, 0.022),
            (0.089, 0.012),
        ],
        "canister": [
            (0.064, 0),
            (0.072, 0.004),
            (0.074, 0.014),
            (0.074, 0.177),
            (0.070, 0.189),
            (0.062, 0.193),
            (0.060, 0.201),
        ],
        "grinder": [
            (0.042, 0),
            (0.046, 0.006),
            (0.045, 0.018),
            (0.037, 0.028),
            (0.043, 0.036),
            (0.029, 0.086),
            (0.025, 0.139),
            (0.031, 0.174),
            (0.044, 0.194),
            (0.043, 0.201),
            (0.034, 0.210),
            (0.048, 0.222),
            (0.052, 0.244),
            (0.048, 0.261),
            (0.036, 0.275),
            (0.015, 0.281),
        ],
    }
    meshes = []
    for name, profile in profiles.items():
        mesh = Mesh()
        mesh.loft(profile)
        meshes.append(mesh.save(name))

    # Folded leaves grow in a spiral. Group the foliage into two draw calls per pot.
    foliage = [Mesh(), Mesh()]
    for i in range(48):
        mesh = foliage[i % 2]
        a = i * 2.39996
        length = 0.10 + 0.085 * i / 48
        height = 0.26 - 0.17 * i / 48
        start = len(mesh.vertices)
        for j in range(9):
            t = j / 8
            width = 0.003 + 0.034 * sin(t * pi) ** 1.6
            for side in (-1, 0, 1):
                r = length * t
                mesh.vertices.append(
                    (
                        r * cos(a) - side * width * sin(a),
                        r * sin(a) + side * width * cos(a),
                        0.123 + t * height + 0.09 * sin(pi * t) - abs(side) * width * 0.45,
                    )
                )
            if j:
                for k in (0, 1):
                    v = start + j * 3 - 2 + k
                    # MuJoCo culls back faces, so wind both sides of each leaf.
                    for face in ((v, v + 3, v + 1), (v + 1, v + 3, v + 4)):
                        mesh.faces.extend((face, face[::-1]))
    meshes.extend(mesh.save(f"herb_{i}") for i, mesh in enumerate(foliage))
    return meshes


def kitchen_assets():
    assets = [
        Element(
            "texture",
            name="studio",
            type="skybox",
            builtin="gradient",
            width="256",
            height="1536",
            rgb1=".23 .29 .35",
            rgb2=".095 .135 .18",
        )
    ]
    for name, filename, tint, gloss, scale in (
        ("oak", "oak", "1 1 1", 0.19, None),
        ("quartz", "Marble005", ".91 .895 .86", 0.23, None),
        ("steel_brushed", "steel", "1 1 1", 0.72, None),
        ("rubber_black", "rubber_tiles", ".85 .93 1", 0.11, None),
        ("official_floor", "interior_tiles", ".97 .98 1", 0.10, 0.91),
        ("backsplash", "Tiles136A", ".85 .98 .97", 0.15, 0.97),
    ):
        texture = f"{name}_map"
        assets.append(Element("texture", name=texture, type="2d", file=f"assets/finishes/{filename}.png"))
        material = Element(
            "material", name=name, texture=texture, rgba=tint + " 1", specular=str(gloss), shininess=".39"
        )
        if scale:
            material.attrib.update(texrepeat=f"{scale} {scale}", texuniform="true")
        assets.append(material)
    for name, color, gloss in (
        ("trim", ".10 .19 .21", 0.20),
        ("ivory", ".94 .88 .73", 0.37),
        ("copper", ".74 .34 .14", 0.66),
        ("olive", ".19 .27 .06", 0.69),
        ("amber", ".58 .25 .03", 0.65),
        ("terracotta", ".73 .33 .20", 0.12),
        ("glaze", ".07 .37 .36", 0.37),
        ("basil", ".21 .49 .11", 0.14),
        ("mint", ".38 .61 .14", 0.15),
    ):
        assets.append(Element("material", name=name, rgba=color + " 1", specular=str(gloss), shininess=".42"))
    assets.append(Element("material", name="frosted_glass", rgba=".78 .91 .98 1", emission=".42"))
    assets.append(Element("material", name="warm_glass", rgba="1 .75 .42 1", emission=".78"))
    assets.append(Element("material", name="apricot", rgba=".91 .69 .43 1", emission=".35"))
    return assets + _kitchenware()


def visual(shape, material, pos, size=None, **kwargs):
    if size is not None:
        kwargs["size"] = numbers(size)
    if shape not in ("plane", "box", "cylinder", "capsule", "sphere"):
        kwargs["mesh"] = "station_" + shape
        shape = "mesh"
    return Element(
        "geom",
        type=shape,
        material=material,
        pos=numbers(pos),
        mass="0",
        conaffinity="0",
        contype="0",
        **kwargs,
    )


def _frame(world, centre, angle=0.0):
    """Place fixtures in metres along the wall, towards the kitchen, and up."""
    c, s = cos(angle), sin(angle)

    def rotate(x, y, z):
        return (x * c - y * s, x * s + y * c, z)

    def put(shape, material, pos, size=None, *, axis=None, wall=False):
        x, y, z = rotate(*pos)
        if wall:
            axes = {"xyaxes": numbers((c, s, 0, 0, 0, 1))}
        elif axis:
            axes = {"zaxis": numbers(rotate(*axis))}
        else:
            axes = {"euler": numbers((0, 0, angle))}
        world.append(visual(shape, material, (centre[0] + x, centre[1] + y, z), size, **axes))

    return put


def _plant(put, u, v, z):
    put("planter", "terracotta", (u, v, z))
    put("cylinder", "rubber_black", (u, v, z + 0.123), (0.085, 0.005))
    for k, mat in enumerate(("basil", "mint")):
        put(f"herb_{k}", mat, (u, v, z))


def _hatch(put, inland=False):
    # The oak counter continues the .655 m serving tray without a raised lip.
    # For the interior pass, leave access from the other side and the overhead camera.
    end = -0.30 if inland else -0.40
    put("box", "oak", (0, (end + 0.113) / 2, 0.6275), (0.530, (0.113 - end) / 2, 0.0275))
    put("box", "steel_brushed", (0, 0.114, 0.635), (0.530, 0.006, 0.019))
    for x in (-0.554, 0.554):
        put("box", "oak", (x, -0.046, 1.088), (0.038, 0.082, 0.487))
        put("box", "station_brass", (x, 0.039, 1.098), (0.012, 0.004, 0.44))
    put("box", "oak", (0, -0.044, 1.555), (0.620, 0.093, 0.051))
    put("box", "station_brass", (0, 0.048, 1.528), (0.602, 0.005, 0.007))
    put("box", "warm_glass", (0, -0.046, 1.499), (0.489, 0.021, 0.007))
    # Order slips on the brass rail, outside the reach and delivery volumes.
    for x, height in ((-0.441, 0.057), (-0.015, 0.050), (0.086, 0.065)):
        put("box", "ivory", (x, 0.049, 1.528 - height), (0.036, 0.003, height))
        put("box", "trim", (x, 0.054, 1.512), (0.022, 0.002, 0.006))
        for i in range(3):
            put("box", "trim", (x, 0.052, 1.492 - i * 0.014), (0.024 - i * 0.004, 0.001, 0.0015))
    # Ring the bell from the side without reaching across the dish path.
    put("cylinder", "rubber_black", (-0.409, 0.020, 0.668), (0.074, 0.013))
    put("bell", "station_brass", (-0.409, 0.020, 0))
    for x in (-0.243, 0.243):
        put("cylinder", "trim", (x, -0.065, 1.437), (0.008, 0.068))
        put("shade", "copper", (x, -0.065, 1.302))
        put("cylinder", "warm_glass", (x, -0.065, 1.301), (0.091, 0.006))
        put("sphere", "warm_glass", (x, -0.065, 1.292), (0.035,))
    if inland:
        return

    # A shallow slice of the dining room, set back behind the open hatch.
    put("box", "station_lacquer", (0, -0.236, 0.299), (0.538, 0.155, 0.301))
    put("box", "oak", (0, -0.246, 0.041), (0.564, 0.169, 0.042))
    put("box", "apricot", (0, -0.393, 1.101), (0.548, 0.017, 0.458))
    put("box", "oak", (0, -0.394, 1.564), (0.565, 0.026, 0.014))
    for x in (-0.533, 0.533):
        put("box", "oak", (x, -0.248, 1.109), (0.015, 0.137, 0.455))
    for x in (-0.46, -0.23, 0, 0.23, 0.46):
        put("box", "terracotta", (x, -0.371, 0.811), (0.110, 0.008, 0.156))
    put("box", "oak", (0, -0.360, 0.971), (0.512, 0.018, 0.016))
    for i in range(3):
        put("bowl", ("ivory", "glaze", "ivory")[i], (-0.35, -0.225, 0.655 + 0.032 * i))
    _plant(put, 0.337, -0.202, 0.655)


def _wall(put, half, hatch):
    def tile(a, b, z0, z1):
        put(
            "box",
            "backsplash",
            ((a + b) / 2, -0.05, (z0 + z1) / 2),
            ((b - a) / 2, (z1 - z0) / 2, 0.05),
            wall=True,
        )

    # Cut a real opening in both the tile wall and the stainless backsplash trim.
    runs = [(-half, half)]
    if hatch is not None:
        a, b = hatch - 0.55, hatch + 0.55
        runs = [(-half, a), (b, half)]
        tile(a, b, 0, 0.60)
        tile(a, b, 1.56, 1.80)
    for lo, hi in runs:
        tile(lo, hi, 0, 1.8)
        put("box", "steel_brushed", ((hi + lo) / 2, -0.047, 0.61), ((hi - lo) / 2, 0.064, 0.014))
    put("box", "oak", (0, -0.047, 1.8), (half + 0.01, 0.064, 0.025))
    return runs


def _window(put, centre, radius):
    put("box", "frosted_glass", (centre, 0.010, 1.268), (radius, 0.012, 0.372))
    for x in (-radius, -radius / 3, radius / 3, radius):
        put("box", "ivory", (centre + x, 0.037, 1.268), (0.019, 0.022, 0.39))
    for z in (0.896, 1.365, 1.64):
        put("box", "ivory", (centre, 0.037, z), (radius + 0.02, 0.025, 0.018))
    put("box", "oak", (centre, 0.069, 0.873), (radius + 0.06, 0.073, 0.024))
    for dx in (-radius + 0.12, radius - 0.12):
        _plant(put, centre + dx, 0.104, 0.897)


def _pan_rack(put, centre):
    for dx in (-0.49, 0.49):
        put("cylinder", "trim", (centre + dx, 0.047, 1.49), (0.022, 0.047), axis=(0, 1, 0))
    put("capsule", "station_brass", (centre, 0.094, 1.49), (0.014, 0.54), axis=(1, 0, 0))
    for dx, mat in ((-0.20, "copper"), (0.084, "trim"), (0.368, "copper")):
        x = centre + dx
        put("skillet", mat, (x, 0.090, 1.154), axis=(0, -1, 0))
        put("cylinder", "steel_brushed", (x, 0.094, 1.154), (0.077, 0.005), axis=(0, 1, 0))
        put("capsule", "trim", (x, 0.112, 1.36), (0.019, 0.108))
        put("capsule", "station_brass", (x, 0.112, 1.466), (0.008, 0.036))
    for dx in (-0.472, -0.364):
        put("capsule", "oak", (centre + dx, 0.119, 1.341), (0.013, 0.155))
        put("box", "oak", (centre + dx, 0.119, 1.157), (0.037, 0.011, 0.055))


def _shelf(put, centre, radius):
    put("box", "oak", (centre, 0.115, 1.32), (radius, 0.115, 0.024))
    for dx in (-radius * 0.80, radius * 0.80):
        put("box", "station_brass", (centre + dx, 0.028, 1.202), (0.014, 0.022, 0.096))
        put("box", "station_brass", (centre + dx, 0.115, 1.284), (0.014, 0.103, 0.014))
    for i, mat in enumerate(("ivory", "glaze", "ivory")):
        x = centre - radius + 0.128 + 0.179 * i
        if x + 0.09 >= centre + radius:
            break
        put("canister", mat, (x, 0.115, 1.344))
        put("cylinder", "oak", (x, 0.115, 1.550), (0.066, 0.012))
        put("sphere", "station_brass", (x, 0.115, 1.568), (0.015,))
        put("box", "station_brass", (x, 0.188, 1.454), (0.031, 0.003, 0.014))
    if radius >= 0.47:
        for dx, mat in ((0.108, "olive"), (0.242, "amber")):
            x = centre + radius - dx
            put("pitcher", mat, (x, 0.115, 1.344))
            put("cylinder", "station_brass", (x, 0.115, 1.671), (0.022, 0.011))
            put("cylinder", "ivory", (x, 0.115, 1.450), (0.0575, 0.043))
    if radius >= 0.61:
        for i, mat in enumerate(("glaze", "ivory", "glaze")):
            put("bowl", mat, (centre + 0.104, 0.136, 1.344 + 0.04 * i))


def _interior(world, mdp, w, h):
    south = _frame(world, (0, -h))
    east = _frame(world, (w, 0), pi / 2)
    south_hatch = east_hatch = None
    for x, y in mdp.get_serving_locations():
        wx, wy = grid_to_world((x, y), mdp.shape)
        dx, dy = serving_direction(mdp, x, y)
        if dx:
            east_hatch = wy
        elif dy < 0:
            south_hatch = wx
        edge = (wx + CELL_SIZE / 2 * dx, wy + CELL_SIZE / 2 * dy)
        _hatch(_frame(world, edge, atan2(dx, -dy)), inland=dy > 0)
        SubElement(
            world,
            "light",
            pos=numbers((*edge, 1.26)),
            dir="0 0 -1",
            diffuse=".44 .29 .13",
            specular=".18 .12 .07",
            attenuation="1 0 1.8",
            cutoff="48",
            exponent="2",
            castshadow="false",
        )
    runs = _wall(south, w + 0.10, south_hatch)
    side_runs = _wall(east, h, east_hatch)
    south("box", "oak", (-w + 0.014, -0.05, 0.9), (0.03, 0.057, 0.9))
    east("box", "oak", (h, -0.05, 0.9), (0.03, 0.057, 0.9))
    lo, hi = max(side_runs, key=lambda run: run[1] - run[0])
    _window(east, (lo + hi) / 2, min(0.83, (hi - lo) / 2 - 0.22))

    # Keep shelves off the opening and limit worktop props to the unused corner.
    lo, hi = runs[0]
    _pan_rack(south, lo + 0.78)
    for dx, mat in ((0.42, "oak"), (0.54, "trim")):
        south("grinder", mat, (-w + dx, 0.136, 0.60))
        south("sphere", "station_brass", (-w + dx, 0.136, 0.884), (0.012,))
    _plant(south, -w + 0.205, 0.198, 0.60)
    lo, hi = runs[-1]
    radius = min(0.70, (hi - lo - 0.28) / 2)
    _shelf(south, hi - radius - 0.155, radius)
    if w > 3:
        for x, radius in ((1.230, 0.156), (1.622, 0.188)):
            south("cylinder", "oak", (x, 0.059, 1.429 - radius), (radius, 0.014), axis=(0, 1, 0))
            south("box", "oak", (x, 0.059, 1.466), (0.030, 0.014, 0.073))
            south("cylinder", "station_brass", (x, 0.046, 1.510), (0.013, 0.046), axis=(0, 1, 0))
        centre = 0 if south_hatch is None else -1.52
        south("box", "oak", (centre, 0.115, 1.32), (0.623, 0.115, 0.024))
        for dx in (-0.44, 0.44):
            south("box", "station_brass", (centre + dx, 0.032, 1.227), (0.014, 0.028, 0.082))
        _plant(south, centre, 0.125, 1.344)
        for dx in (-0.381, 0.381):
            for i, mat in enumerate(("glaze", "ivory", "glaze")):
                south("bowl", mat, (centre + dx, 0.136, 1.344 + 0.04 * i))


def build_room(world, mdp):
    width, height = mdp.shape
    w, h = width * CELL_SIZE / 2, height * CELL_SIZE / 2
    # A shadow-casting key, broad fill, and a rim highlight from the window.
    SubElement(
        world,
        "light",
        directional="true",
        pos="-2 2 5",
        dir=".56 -.54 -1",
        diffuse=".52 .48 .42",
        specular=".7 .66 .57",
    )
    SubElement(
        world,
        "light",
        directional="true",
        pos="3 -1 4",
        dir="-.9 .35 -.72",
        diffuse=".22 .26 .31",
        specular=".45 .5 .6",
        castshadow="false",
    )
    # The original six colliders are kept independent of the cutaway walls and base.
    SubElement(
        world,
        "geom",
        name="floor",
        type="plane",
        pos="0 0 0",
        size=f"{w + .6} {h + 1} 0.1",
        rgba=".1 .1 .1 0",
    )
    world.append(visual("plane", "official_floor", (0, 0, 0), (w, h, 0.1)))
    SubElement(world, "geom", type="plane", pos="0 0 -0.03", size="30 30 .1", rgba=".1 .1 .1 0")
    for x, y, a, b in (
        (0, h + 0.05, w + 0.12, 0.05),
        (0, -h - 0.05, w + 0.12, 0.05),
        (w + 0.05, 0, 0.05, h + 0.12),
        (-w - 0.05, 0, 0.05, h + 0.12),
    ):
        SubElement(world, "geom", type="box", pos=f"{x} {y} 0.55", size=f"{a} {b} 0.55", rgba=".1 .1 .1 0")
    world.append(visual("box", "trim", (0.045, -0.045, -0.082), (w + 0.075, h + 0.075, 0.06)))
    world.append(visual("box", "oak", (0.045, -0.045, -0.014), (w + 0.07, h + 0.07, 0.013)))
    _interior(world, mdp, w, h)
