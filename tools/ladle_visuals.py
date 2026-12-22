"""Mesh profiles for the serving ladle and the floating garnishes."""

from math import atan2, cos, sin
from xml.etree.ElementTree import Element

import numpy as np

from overcooked_physics.soup import GRIP, STREAM_PARTS
from station_visuals import Mesh


def _cup():
    # Trace both sides of a spun steel half-ellipsoid, then form a small
    # pouring lip on the +Y edge. The origin is centred at the mouth.
    cup = Mesh()
    outer = [(0.064 * sin(a), -0.050 * cos(a)) for a in np.linspace(0.11, 1.51, 12)]
    inner = [(0.061 * sin(a), -0.047 * cos(a)) for a in np.linspace(1.51, 0.11, 12)]
    cup.loft(outer + [(0.065, -0.002), (0.065, 0.0), (0.063, 0.001), (0.061, 0.0)] + inner)
    for xyz in cup.vertices:
        flare = max(0, xyz[1] / 0.064) ** 28
        xyz[1] += 0.005 * flare
        xyz[2] -= 0.003 * flare
    return cup


def _handle():
    # All handle profiles share a local z axis through the grip centre.
    shank, wood, ferrules = Mesh(), Mesh(), Mesh()
    shank.loft(
        [
            (0.004, 0.014, 0.003, -0.209),
            (0.005, 0.015, 0.004, -0.205),
            (0.005, 0.013, 0.004, -0.193),
            (0.004, 0.011, 0.003, -0.131),
            (0.006, 0.012, 0.005, -0.071),
            (0.009, 0.012, 0.006, -0.062),
        ],
        steps=5,
    )
    wood.loft(
        [
            (0.014, -0.070),
            (0.017, -0.060),
            (0.018, -0.052),
            (0.017, -0.021),
            (0.017, 0.015),
            (0.019, 0.049),
            (0.019, 0.059),
            (0.018, 0.065),
            (0.014, 0.068),
        ]
    )
    ferrules.loft(
        [(0.011, -0.080), (0.015, -0.078), (0.017, -0.070), (0.018, -0.060), (0.018, -0.057), (0.017, -0.056)]
    )
    ferrules.loft([(0.0192, 0.055), (0.0196, 0.056), (0.0196, 0.060), (0.019, 0.061)])
    return shank, wood, ferrules


def ladle_assets():
    shank, wood, ferrules = _handle()
    scallion = Mesh()
    scallion.loft([(0.013, -0.002), (0.013, 0.002), (0.009, 0.002), (0.009, -0.002)], loop=True)
    return [
        _cup().save("ladle_cup"),
        shank.save("ladle_shank"),
        wood.save("ladle_grip"),
        ferrules.save("ladle_ferrules"),
        scallion.save("scallion"),
        Element(
            "material",
            name="ladle_wood",
            texture="oak_map",
            texrepeat="4 2",
            rgba=".70 .52 .38 1",
            specular=".24",
            shininess=".3",
        ),
        Element("material", name="ladle_steel", rgba=".68 .74 .78 1", specular=".98", shininess=".32"),
        Element(
            "material",
            name="ladle_liquid",
            texture="food_broth",
            texrepeat=".84 .84",
            specular=".49",
            shininess=".62",
        ),
        Element("material", name="ladle_stream", specular=".54", shininess=".49"),
        Element("material", name="soup_stock", specular=".45", shininess=".48"),
        Element("material", name="soup_scallion", specular=".24"),
        Element("material", name="soup_bubble", specular=".75", shininess=".59"),
    ]


def _part(kind, material, **kwargs):
    return Element("geom", type=kind, material=material, contype="0", conaffinity="0", mass="0", **kwargs)


def pot_garnish():
    return (
        [
            _part("cylinder", "soup_stock", size=".210 .003", rgba="0 0 0 0"),
        ]
        + [_part("mesh", "soup_scallion", mesh="station_scallion", rgba="0 0 0 0") for _ in range(5)]
        + [_part("ellipsoid", "soup_bubble", size=".007 .007 .004", rgba="0 0 0 0") for _ in range(8)]
    )


def ladle_bodies():
    angle = -atan2(0.165, 0.130)
    grip = " ".join(map(str, GRIP))
    bodies = []
    for label in "AB":
        name = f"robot_{label}_ladle"
        body = Element("body", name=name, mocap="true", pos="0 0 -1")
        body.append(_part("mesh", "ladle_steel", mesh="station_ladle_cup"))
        for mesh, mat in (("shank", "steel"), ("grip", "wood"), ("ferrules", "steel")):
            body.append(
                _part("mesh", f"ladle_{mat}", mesh=f"station_ladle_{mesh}", pos=grip, euler=f"0 {angle} 0")
            )
        body.append(
            _part("ellipsoid", "ladle_liquid", name=f"{name}_liquid", size=".061 .061 .002", rgba="0 0 0 0")
        )
        for i in range(3):
            body.append(
                _part(
                    "ellipsoid",
                    "soup_scallion",
                    name=f"{name}_herb_{i}",
                    size=".006 .003 .002",
                    rgba="0 0 0 0",
                )
            )
            body.append(_part("sphere", "ladle_stream", name=f"{name}_drop_{i}", size=".003", rgba="0 0 0 0"))
        for i in range(STREAM_PARTS):
            body.append(
                _part("capsule", "ladle_stream", name=f"{name}_jet_{i}", size=".007 .01", rgba="0 0 0 0")
            )
        bodies.append(body)
    return bodies
