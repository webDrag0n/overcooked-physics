# Kitchen models and textures

![Kitchen cutaway with a serving hatch, two robots and a pot of soup](images/kitchen_cutaway.png)

The cutaway above is an offline Mitsuba render of the staged `showcase.glb` arrangement. The README close-up renders the same food arrangement from the current MuJoCo scene with the robots' animated face screens showing a content expression. The five simulation layouts retain their original starting states. The image below shows both robots with their arms folded after reset, as seen through MuJoCo's `side` camera. The [pickup clip](images/controlled_pickup.webp) shows robot B turning, reaching and lifting an onion.

![Real-time MuJoCo view of the cramped room](images/kitchen_mujoco.png)

## Using the models

The simulation loads all meshes and textures locally from `src/overcooked_physics/scenes/assets/`. Its XML files describe the articulated machines, contacts and actuators. The two front walls are cut away visually. Their physical boundaries remain. The stock in each dispenser, the plants and the hanging cookware are scenery. Each exposed cabinet has at most one bank of pulls, facing a work aisle. The serving hatch has a clear path to the restaurant shelf, with a bell, order tickets and warm pendant lights. The [ladling and delivery clip](images/ladle_service.webp) shows the bowl crossing the hatch. The free items appear in the open pickup space and move with their rigid bodies.

- `env.render("overview")` shows the north-up task view with the station labels in visualization group 3.
- `env.render("side")` frames the full cutaway from the opposite side.
- `env.render("workbench")` moves closer to the robots and cooktop.

To export static, editable models in metres, use the following commands from the project root. The exporter was tested with MuJoCo 3.17.0 and Python 3.10. Its extra dependencies are optional for simulation.

```bash
.venv/bin/python -m pip install "trimesh==4.6.13" "scipy==1.15.3"
.venv/bin/python tools/export_glb.py results/kitchen_models --layout all --showcase
```

Each GLB embeds its textures. The five layout files depict the initial state. The separate `robot_A`, `robot_B`, `ladle`, `dish`, `onion`, `tomato` and `soup` models can be reused individually. The optional `showcase` adds food for presentation. Import the GLB files as glTF 2.0 scenes. The export retains the body hierarchy and approximates metallic and roughness values. For joint controls, grasping, cooking and replay, use the MuJoCo environment.

The editable robot profiles, cabinet geometry and room furnishings are in `tools/robot_visuals.py`, `tools/station_visuals.py` and `tools/kitchen_visuals.py`. The finger kinematics are in `src/overcooked_physics/models/hand_model.py`. The ladle, cookware and food are built by `tools/ladle_visuals.py`, `tools/station_visuals.py` and `tools/food_visuals.py` using local meshes and surface maps. Rebuilding the scenes regenerates the other OBJ meshes and MJCF files offline.

```bash
.venv/bin/python tools/build_official_scenes.py
.venv/bin/python -m unittest discover -s tests
```

## Asset sources

The following assets are distributed under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). See the source libraries' [Poly Haven license](https://polyhaven.com/license) and [ambientCG license](https://docs.ambientcg.com/license/). Only the color maps are used for the room and robot finishes. They were converted from the 1K downloads to 8-bit PNG at 512 pixels per side, or 256 for the rubber.

| Local asset under `scenes/assets/` | Original | Use |
| --- | --- | --- |
| `finishes/oak.png` | [Oak Veneer 01](https://polyhaven.com/a/oak_veneer_01) by Jenelle van Heerden | Shelves, produce slats, serving tray and trim |
| `finishes/interior_tiles.png` | [Interior Tiles](https://polyhaven.com/a/interior_tiles) by Charlotte Baglioni | Diagonal floor tiles |
| `finishes/rubber_tiles.png` | [Rubber Tiles](https://polyhaven.com/a/rubber_tiles) by Amal Kumar | Rollers, bumper, finger pads and plinths |
| `finishes/steel.png` | [Metal 010](https://ambientcg.com/view?id=Metal010) from ambientCG | Brushed metal joints, hubs and kitchen fittings |
| `finishes/Marble005.png` | [Marble 005](https://ambientcg.com/view?id=Marble005) from ambientCG | Worktops |
| `finishes/Tiles136A.png` | [Tiles 136 A](https://ambientcg.com/view?id=Tiles136A) from ambientCG | Glazed backsplash |
| `food/onion.obj` and `food/food_onion.png` | [Yellow Onion](https://polyhaven.com/a/yellow_onion) by Kuutti Siitonen | Converted from glTF to a Z-up OBJ, centred and scaled to fit the hand, with its diffuse map |

The tomato, dish and soup use original meshes and textures. The robots, cabinets and kitchen accessories were modelled for this project. [Sunday’s Memo](https://www.sunday.ai/) inspired the rounded white shell, single face screen and low wheel deck. The shoulder rings and waist band carry each player's colour. The face screen animates neutral, curious, focused, content, happy and sad expressions from the active skill and its result. The seven-axis arms draw on the mobile dual-arm layouts of [Reachy 2](https://docs.pollen-robotics.com/hardware-guide/specifications/general/) and [RB-Y1](https://www.rainbow-robotics.com/en_pr/20240405). All dimensions, joint limits and actuator settings are specific to this simulation.

Kitchen references include [deVOL's Shaker kitchen](https://www.devolkitchens.co.uk/pages/la-showroom-shaker-kitchen) and [Le Creuset's enamel cookware](https://www.lecreuset.com/signature-round-dutch-oven-sea-salt-9-qt/21177030717511.html). Each produce tray opens into the aisle. Extra produce and stacks of dishes sit behind the pickup point to leave room for the palm and thumb. The package contains no manufacturer imagery or CAD files.

## Validation and replay

The scene tests load all five layouts, check cabinet fronts and the orientation of all 15 dispensers, and trace a clear path from the serving tray through the wall opening. The [motion measurements](motion_control.md) cover the seven-axis arms and five-finger hands. Replay needs the recording's scene bundle and matching controller. Schema 4.0 includes the neck and arm joints and checks both ladles’ positions and orientations.
