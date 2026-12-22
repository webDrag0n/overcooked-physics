# Overcooked-Physics

[![Version](https://img.shields.io/badge/version-1.2.0-blue.svg)](https://github.com/webDrag0n/overcooked-physics)
[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/)
[![Official MDP](https://img.shields.io/badge/official%20MDP-pinned-success.svg)](https://github.com/HumanCompatibleAI/overcooked_ai/tree/739950a079cdaed5a44fcc662efc40244c205d06)
[![MuJoCo 3.x](https://img.shields.io/badge/MuJoCo-3.1%2B-orange.svg)](https://mujoco.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**The official Overcooked MDP, executed by two wheeled humanoid robots with physically actuated dual arms in MuJoCo kitchens.**

The benchmark delegates game rules, recipes, rewards, cooking and termination to a pinned [`overcooked_ai`](https://github.com/HumanCompatibleAI/overcooked_ai) implementation. MuJoCo simulates mecanum wheels, dual arms, five-finger hands and free objects. The benchmark focuses on planning. Low-level skills use the scene’s object poses to grasp ingredients, ladle soup and pass bowls through the serving window. High-level JSON skills can be selected directly by LLM, HTN or other symbolic planners.

<p align="center">
  <img src="docs/images/kitchen_showcase.png" alt="Offline render of the two robot models in the staged kitchen" width="800">
</p>

<p align="center">
  <img src="docs/images/controlled_pickup.webp" alt="Robot B wraps its fingers around an onion and lifts it out of a crate" width="800">
</p>

<p align="center">
  <img src="docs/images/ladle_service.webp" alt="Robot A holds a dish, scoops soup with the other hand and delivers the bowl through the hatch" width="800">
</p>

The first image shows the staged kitchen rendered from the current MuJoCo scene. Both clips use MuJoCo frames at simulation speed. The robots' face screens follow the active skill, blink and celebrate successful manipulation and delivery. The serving clip starts with cooked soup and cuts from ladling to the serving window, skipping navigation. See the [motion controller and measurements](docs/motion_control.md) or the [live camera view, asset credits and GLB export guide](docs/visual_assets.md).

## Installation

The pinned official package requires **Python 3.10**. Git is required for the pinned VCS dependency.

```bash
git clone https://github.com/webDrag0n/overcooked-physics.git
cd overcooked-physics
python3.10 -m venv .venv
.venv/bin/python -m pip install -e .
```

For headless rendering on Linux:

```bash
export MUJOCO_GL=egl
```

## Quickstart

Run the symbolic skill policy, which chooses the same kind of JSON commands that an LLM or HTN planner can emit:

```bash
.venv/bin/python examples/run_kitchen.py \
  --policy symbolic --no-render \
  --output-dir results/symbolic_demo \
  --allow-overwrite
```

Run the original low-level official-action policy:

```bash
.venv/bin/python examples/run_kitchen.py \
  --policy scripted --no-render \
  --output-dir results/official_demo \
  --allow-overwrite
```

For a shorter run, impose an external cap without changing the configured environment horizon:

```bash
.venv/bin/python examples/run_kitchen.py \
  --policy symbolic --max-steps 35 --no-render \
  --output-dir results/checks/symbolic_35 \
  --allow-overwrite
```

A high-level macro is atomic at the policy-call boundary. It can consume several official decisions while it navigates and manipulates, so an external step cap is checked between macro calls.

## Planner API

### High-level skills

```python
from overcooked_physics import OvercookedPhysicsEnv

env = OvercookedPhysicsEnv(layout_name="cramped_room")
observation = env.reset()

observation, score, done, info = env.step({
    0: {"action": "pickup", "target": "onion"},
    1: {"action": "wait"},
})
print(info["skill_results"])

observation, score, done, info = env.step({
    0: {"action": "place", "target": "pot"},
    1: {"action": "wait"},
})
```

Available commands:

| Command | Target | Physical execution |
| --- | --- | --- |
| `move_to` | Station name or `[x, y]` | Official motion planning with occupancy-aware BFS fallback, followed by closed-loop chassis navigation |
| `pickup` | `onion`, `tomato`, `dish`, `counter`, or grid position | Navigate, stage arm, descend, shape fingers, attach at the measured grasp pose and verify lift |
| `place` | `counter`, `pot`, `serve`, or grid position | Navigate, approach, lower or position above a container, open the hand, release and retreat |
| `interact` | Station name or grid position | Select the context-appropriate pickup, placement, ladling, cooking or window delivery skill |
| `wait` | None | Hold for one official decision |

`pickup`, `place` and targeted `interact` automatically navigate to an adjacent cell facing the station. Joint skill commands execute as agent-index-ordered atomic macros. `env.action_spec()` returns the machine-readable action schema.

Manipulation results include `success`, `status`, `failure_reason`, `phase` and `physics_ticks`. A successful pickup sets `grasp_verified`. For ladling and delivery, `scoop`, `pour` and `handoff` report progress from 0 to 1. A failed interaction executes official `STAY`.

### Low-level official actions

The original interface remains available:

```python
from overcooked_ai_py.mdp.actions import Action, Direction
from overcooked_physics import OvercookedPhysicsEnv

env = OvercookedPhysicsEnv(layout_name="cramped_room")
observation = env.reset()
observation, score, done, info = env.step({
    0: Direction.NORTH,
    1: Action.INTERACT,
})
```

`INTERACT` now runs the physical manipulation state machine. The official successor is predicted for planning, but the interaction is committed only after its physical skill succeeds.

### Observations

`observation[i]["state"]` and `observation[i]["lossless"]` are the official representations. Additional fields include:

- `physics_position`: continuous chassis position;
- `physical_held`: object associated with the actual grasped rigid body;
- `physical_lost_items` and `physical_failure`: physical integrity status;
- `robot` includes measured head, arm and finger angles in radians, grip position, the current and last skill results and the grasp constraint state.

`env.featurize_state()` exposes the official player-centric features. `SymbolicKitchenPolicy` is a rule-planner baseline emitting high-level skills, including yielding when another robot blocks the only approach cell; `KitchenPolicy` emits official low-level actions; `StayPolicy` is the zero-delivery control.

## Official rules

Defaults are inherited from the official layout and MDP.

| Setting | Default behavior |
| --- | --- |
| Low-level actions | `NORTH`, `SOUTH`, `EAST`, `WEST`, `STAY`, `INTERACT` |
| Interaction target | Adjacent grid cell in the player's facing direction |
| Ingredients | Onion and tomato; default `cramped_room` orders three-onion soup |
| Pot capacity | Three ingredients |
| Holding | One object |
| Cooking start | Empty-hand interaction at a cookable pot in the default new dynamics |
| Cooking time | **20 official decisions** |
| Soup pickup | A dish is required |
| Delivery reward | **20 sparse reward** for the default recipe |
| Environment horizon | **400 official decisions** |
| Delivery termination | None |

The returned `score` is cumulative sparse reward. Shaping remains separate in `info["shaped_reward"]`, `info["official_info"]` and `score_breakdown`.

The exact upstream revision is [`739950a079cdaed5a44fcc662efc40244c205d06`](https://github.com/HumanCompatibleAI/overcooked_ai/tree/739950a079cdaed5a44fcc662efc40244c205d06), exported as `OFFICIAL_REVISION` and stored in every result.

## Physical execution

Each robot has a four-wheel mecanum chassis, a head that turns and tilts, two seven-axis arms and five-finger hands with 16 actuators per hand, including thumb opposition. The rounded white body, small eyes and coloured caps draw on [Sunday’s Memo](https://www.sunday.ai/). The joints, dimensions and motion limits were designed for this kitchen.

The elbows rest below and slightly behind the shoulders. During a reach, the solver keeps the elbows low and moves them outward as a hand crosses the chest. Each elbow has a fork with room for the forearm to rotate between its two sides. The elbow bends from 5° to 130°. Planned reaches keep a further 4° clear of either stop. See the [joint limits, clearance tests and motion measurements](docs/motion_control.md).

The chassis ramps translation and yaw commands, with lower speed and acceleration limits while carrying. Wheel commands work alongside chassis force and yaw assistance and active roll and pitch stabilization. The arms use quintic trajectories, analytical inverse kinematics, joint damping, bias torque compensation and command rate limits. The head turns toward the active work area.

### Grasping and pouring

1. The right hand approaches an ingredient from above or pinches the rim of a dish. The simulator provides the item pose and identity directly. No camera input is required.
2. After the fingers reach the requested posture and the grasp point is within 28 mm of its target, a MuJoCo weld preserves the current hand-to-object transform. Pickup completes after a measured lift of at least 9 cm and a stable carry pose.
3. Opening the fingers releases the constraint. Items retain mass, inertia and collision geometry. Ingredients fall into an open part of the pot under gravity. The hand retracts above the rim before the base turns away. The index finger operates the stove control.
4. With an empty dish and a ready pot, the right hand supports the dish while the left hand takes the ladle from its hip clip. The ladle dips below the surface, clears the rim and tips over the dish. The same dish body becomes a loaded bowl after the transfer and return stroke.
5. The robot sets the soup on the pass and withdraws its hand. The bowl slides through the open hatch to a collection point. The MDP awards delivery after the handoff.

`robot.hand_gestures` and `robot.finger_joint_positions` expose the command and measured angles per hand. Finger order follows [HAND_JOINTS](src/overcooked_physics/models/hand_model.py). The controller reports `grasp_mode="scene_assisted"`. Fingers and the ladle have no collision response. The wrist drives a kinematic ladle, and animated surfaces, bubbles, garnish and a pouring stream visualize the transfer. The shelf guides the released bowl through the window.

The default integration step is 0.002 s, with 30 minimum and 4000 maximum physics steps per low-level action. `physics_step` counts integration steps; `state.t` counts official decisions. Cooking time remains measured in official decisions.

A dropped object outside its valid grasp or station region is recorded with its actual position and ends the episode with `termination_reason=physical_drop`. Official Overcooked has no resumable floor-item state, so this is a fail-fast physical safety rule.

## Scene library

Five official layouts have matching 3D scenes:

- `cramped_room`
- `asymmetric_advantages`
- `coordination_ring`
- `forced_coordination`
- `counter_circuit`

Select one with `--layout NAME`. Scene modules are under `src/overcooked_physics/scenes/objects/official/`:

```text
environment/       materials and textures
stations/          counters, dispensers, pots and service windows
items/             textured dispenser stock and independent physical items
robots/            wheeled humanoid bodies, arm and finger actuators, palm and finger geometry
```

Regenerate all scenes and labels from the included assets:

```bash
.venv/bin/python tools/generate_kitchen_labels.py
.venv/bin/python tools/build_official_scenes.py
```

`scene_assets.load_mujoco_model()` recursively expands MJCF includes and loads binary assets. The scene uses official `(x, y)` grid coordinates, with north decreasing grid `y`.

## Recording and replay

```bash
.venv/bin/python examples/run_benchmark.py \
  --seeds 0 --output-dir results/benchmark/symbolic --allow-overwrite
```

Every physics transition records:

- `policy_actions`: planner-level official or high-level JSON commands;
- `actions`: actual low-level joint action executed by the physics bridge;
- official and physical observations, skill state, rewards and failures;
- robot and item `qpos`, `qvel`, `ctrl`, `eq_active` and `eq_data`, plus ladle `mocap_pos` and `mocap_quat`.

Recording schema 4.0 includes the seven-axis arms and two neck joints. `robot.head_joint_positions` reports yaw and pitch in radians. Replay checks both ladles’ positions and orientations as well as the joint state. Older recordings require their matching controller, schema and scene.

Replay reconstructs the official MDP and recorded scene, then validates transitions and physical state:

```bash
MUJOCO_GL=egl .venv/bin/python examples/replay_trajectory.py \
  results/benchmark/symbolic/episodes/seed_0/trajectory.jsonl.gz \
  --output-dir results/replay/seed_0
```

## Validation

Run `.venv/bin/python -m unittest discover -s tests -v` to check all five scenes, cabinet and window placement, arm and finger limits, simultaneous pickups, release and regrasp, soup transfer and delivery. The tests sweep both elbows in 1° increments and measure the arm housings throughout a complete serving route. The serving tests start with a ready pot, check the scoop and handoff against measured poses, and interrupt both actions to verify recovery without double scoring.

A run of the symbolic policy from the default `cramped_room` reset completed two deliveries in 93 official decisions and 134,082 physics steps. The two ladle actions used 3,603 and 3,561 of the 4,000 steps available per interaction. The sparse score was 40, with 34 shaped reward and no dropped items. The planner retried blocked routes and interactions while waiting for soup to finish.

Across that run, the 28 arm joints stayed at least 3.91° inside their limits. MuJoCo registered no contacts on either robot’s shoulder, upper arm, elbow, forearm or wrist collision shapes. The [geometry tests](docs/motion_control.md#measured-clearance) check adjacent arm housings separately. These results describe one deterministic run.

A separate five-decision recording of the two robots picking up onions replayed all 6,337 physics steps with zero maximum error in the checked state, controls, welds, ladle poses, reward and score.

## Limitations

- Official grid navigation remains authoritative; continuous tracking error is reported separately. Physical manipulation gates the corresponding official interaction.
- Chassis control includes force/torque assistance and active attitude stabilization; it is not wheel-torque-only control.
- The benchmark uses privileged scene poses and assisted grasping. It does not evaluate visual perception, fingertip friction, fluid dynamics or spillage.
- Joint high-level macros execute sequentially in agent index order. Low-level joint actions can drive both robots simultaneously.
- Physical drops terminate the episode rather than creating a floor-item MDP.
- Exact replay is guaranteed only for the recorded software and hardware environment.

## License and acknowledgements

Overcooked-Physics is released under the [MIT License](LICENSE). The [third-party textures and onion model](docs/visual_assets.md#asset-sources) are CC0. Built with [MuJoCo](https://mujoco.org/) and the pinned [HumanCompatibleAI/overcooked_ai](https://github.com/HumanCompatibleAI/overcooked_ai) package.
