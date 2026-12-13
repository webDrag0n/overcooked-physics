# Overcooked-Physics

[![Version](https://img.shields.io/badge/version-1.1.0-blue.svg)](https://github.com/webDrag0n/overcooked-physics)
[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/)
[![Official MDP](https://img.shields.io/badge/official%20MDP-pinned-success.svg)](https://github.com/HumanCompatibleAI/overcooked_ai/tree/739950a079cdaed5a44fcc662efc40244c205d06)
[![MuJoCo 3.x](https://img.shields.io/badge/MuJoCo-3.1%2B-orange.svg)](https://mujoco.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**The official Overcooked MDP, executed by two physical mecanum robots in composable MuJoCo kitchens.**

The benchmark delegates game rules, rewards, layouts, collision resolution, cooking, and termination to a pinned [`overcooked_ai`](https://github.com/HumanCompatibleAI/overcooked_ai) implementation. MuJoCo executes the resulting joint actions with rigid-body robots and records every physics transition. It is a standalone package and does not require the DPT-Agent repository, Robosuite, or a robotic arm.

<p align="center">
  <img src="docs/images/kitchen_overview.png" alt="Two mecanum robots in the official cramped-room kitchen" width="800">
</p>

[Installation](#installation) · [Quickstart](#quickstart) · [Official rules](#official-rules) · [Physics execution](#physics-execution) · [Scene library](#scene-library) · [Trajectory format](#trajectory-format) · [Replay](#replay) · [Limitations](#limitations)

## Demonstration

The scripted policy collects three onions, places them in a pot, explicitly starts cooking, waits 20 official MDP steps, collects a dish, picks up the soup, and delivers it. Further orders continue until the 400-step horizon.

<p align="center">
  <img src="docs/images/demo.gif" alt="Official onion soup preparation and delivery" width="800">
</p>

<p align="center">
  <a href="docs/images/task_stages.png">View the ten task stages</a> ·
  <a href="docs/images/demo.gif">Open the full-resolution GIF</a>
</p>

## What is and is not reproduced

- **MDP-compatible:** the original six actions, terrain, player orientation, single held object, dispensers, counters, pots, recipes, sparse rewards, shaped-reward events, observation encodings, and time limits come directly from the official package.
- **Physically simulated:** two free rigid-body chassis, four driven wheel axles and eight passive rollers per wheel, wheel-floor contacts, and chassis force/torque assistance.
- **Not simulated:** thermodynamics, chemical cooking, contact-rich arm manipulation, or learned cooperation. Logical items map to independent rigid bodies in framed cargo boxes, on counters, and inside pots with physical rims; pickup and placement remain discrete interactions.
- **Not a second rule engine:** there are no custom burger, garbage-cleanup, assembly-score, distance-reward, or early-delivery-termination branches.

The exact upstream revision is [`739950a079cdaed5a44fcc662efc40244c205d06`](https://github.com/HumanCompatibleAI/overcooked_ai/tree/739950a079cdaed5a44fcc662efc40244c205d06), exported as `OFFICIAL_REVISION` and stored in every result.

## Installation

The pinned official package requires **Python 3.10**, so this package also requires Python 3.10 rather than newer Python versions. Git is required for the pinned VCS dependency.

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

Dependencies are declared in [`pyproject.toml`](pyproject.toml). NumPy and OpenCV are constrained to mutually compatible versions required by the official package.

## Quickstart

Run a full 400-step benchmark episode with complete trajectory recording:

```bash
.venv/bin/python examples/run_benchmark.py \
  --seeds 0 \
  --output-dir results/benchmark/scripted \
  --allow-overwrite
```

Run and render an episode:

```bash
MUJOCO_GL=egl .venv/bin/python examples/run_kitchen.py \
  --output-dir results/official_demo \
  --allow-overwrite
```

For a shorter debugging run, impose an external cap without changing the configured environment horizon:

```bash
.venv/bin/python examples/run_kitchen.py \
  --max-steps 80 --no-render \
  --output-dir results/checks/official_80 \
  --allow-overwrite
```

Generate the overview and ten-stage demonstration through the first delivery:

```bash
MUJOCO_GL=egl .venv/bin/python examples/render_kitchen.py \
  --output-dir results/official_renders \
  --allow-overwrite
```

The rendering utility stops after the first delivery only to produce figures. The benchmark itself does not stop at delivery.

## Official rules

Defaults are inherited from the official layout and MDP rather than duplicated in the physics code.

| Setting | Default behavior |
| --- | --- |
| Joint actions | `NORTH`, `SOUTH`, `EAST`, `WEST`, `STAY`, `INTERACT` |
| Interaction | Adjacent grid cell in the player's facing direction |
| Ingredients | Onion and tomato; the default `cramped_room` orders three-onion soup |
| Pot capacity | At most three ingredients |
| Holding | One object; another ingredient or dish cannot be collected while occupied |
| Cooking start | Empty-hand `INTERACT` at a cookable pot in the default new dynamics |
| Cooking time | **20 MDP steps** |
| Soup pickup | A dish is required |
| Delivery reward | **20 sparse reward** for the default recipe |
| Bonus orders | Official `order_bonus=2` multiplier |
| Default shaping | Pot placement **3**, dish pickup **3**, soup pickup **5** |
| Environment horizon | **400 MDP steps** |
| Delivery termination | None; the episode continues to the horizon |

The returned `score` is cumulative **sparse reward only**. Shaping is retained separately in `info["shaped_reward"]`, `info["official_info"]`, and `score_breakdown`; it is not silently added to the delivery score. There is no per-physics-step penalty.

To select another official dynamics variant:

```bash
.venv/bin/python examples/run_kitchen.py \
  --old-dynamics --no-render \
  --output-dir results/old_dynamics \
  --allow-overwrite
```

Or pass official MDP overrides explicitly:

```python
from overcooked_physics import OvercookedPhysicsEnv

env = OvercookedPhysicsEnv(
    layout_name="cramped_room",
    mdp_params={"old_dynamics": True},
)
```

Changing these overrides creates a non-default experiment; it should not be compared with the default 20-step/20-reward configuration without reporting the changes.

## Physics execution

One call to `OvercookedPhysicsEnv.step()` consumes exactly one official joint action. The official MDP first computes the discrete successor. The physical controller then drives each chassis toward its new grid center and facing direction using MuJoCo dynamics.

- `state.t` and `steps` count official MDP decisions.
- `physics_step` and `physics_steps` count MuJoCo integration steps.
- The default `dt` is 0.002 seconds; physical execution has a minimum of 30 and a maximum of 900 integration steps per joint action.
- Completion requires grid-position, orientation, and velocity tolerances. Failure to settle within the physical budget is recorded as tracking error; it never changes the official state or reward.
- Chassis positions are written only when placing the initial state at reset, not to move robots between grid cells during an action.
- Labels and hidden decorative visuals have collision disabled. Wheels, chassis, cargo walls, pot rims, and physical items participate in collisions.
- Item bodies are created or moved once at a discrete interaction. Their subsequent motion is simulated; held items are not attached to the chassis or teleported every frame.

This separation is intentional: **20 cooking steps means 20 official decisions, not 20 physics ticks or a fixed wall-clock duration.**

### Physical item integrity

Each active held, counter, or pot item has an independent free joint, mass, inertia, and collision geometry. The cargo bed has a bottom plate and four solid walls and carries one item, matching the official single-held-object rule. Pot rims retain ingredients physically. Static dispenser icons represent the official infinite sources, not finite stock counts.

- `ItemPhysics` maps official held/counter/pot entries to physical bodies without duplicating visual-only inventory.
- Inactive bodies are hidden below the scene with gravity compensation. Collision is enabled from model compilation rather than toggled while the simulation is running.
- `physical_held` in each observation is derived from actual rigid-body assignments. `physical_lost_items` counts objects that escaped their cargo or station.
- A drop outside the cargo footprint, below the chassis, or outside a station is recorded with the actual body position. The corresponding logical item is removed, the physical body remains in the world, and the episode ends with `termination_reason=physical_drop` and `terminated=true`.
- `success` requires both at least one delivery and no physical item loss. A delivery cannot continue after a dropped item has been detected.
- Official Overcooked has no floor-scattered-item state. Fail-fast physical termination is therefore a safety mechanism, not a new official action or reward rule; the pure `OfficialOvercookedEnv` is unchanged.

The trajectory stores physical inventory, drop events, and every item body's `qpos/qvel`, allowing both logical accounting and rigid-body replay to be checked.

### Python API

```python
from overcooked_ai_py.mdp.actions import Action, Direction
from overcooked_physics import OvercookedPhysicsEnv

env = OvercookedPhysicsEnv(layout_name="cramped_room")
observation = env.reset()
observation, score, done, info = env.step({
    0: Direction.NORTH,
    1: Action.INTERACT,
})
print(observation[0]["lossless"].shape, score, info["reward"], done)
env.close()
```

`observation[i]["state"]` is the official `OvercookedState.to_dict()`. `observation[i]["lossless"]` is the official lossless encoding. `env.featurize_state()` exposes the official player-centric feature vectors. `observation[i]["physics_position"]` is additional continuous state and is not substituted for the grid observation.

For grid-only training without a physical scene:

```python
from overcooked_physics import OfficialOvercookedEnv

env = OfficialOvercookedEnv(layout_name="cramped_room")
observation = env.reset()
```

A custom policy implements `action(agent_idx, observation)`. A policy can additionally implement `joint_action(observation)` for coordinated joint decisions, as the included `KitchenPolicy` does with the official `JointMotionPlanner`. `StayPolicy` is a zero-delivery control.

## Scene library

Five standard layouts have matching 3D scenes:

- `cramped_room`
- `asymmetric_advantages`
- `coordination_ring`
- `forced_coordination`
- `counter_circuit`

Select one with `--layout NAME`. The pure `OfficialOvercookedEnv` can instantiate other layouts provided by the upstream package; a matching MJCF is required before using them with `OvercookedPhysicsEnv`.

```text
src/overcooked_physics/scenes/
├── official_<layout>.xml          # official terrain coordinates and scene composition
├── assets/labels/                # station, robot, and color-guide textures
└── objects/official/
    ├── environment/assets.xml    # materials and texture declarations
    ├── stations/                 # counter, onion, tomato, pot, dish, and serving tiles
    ├── items/                    # independent onion, tomato, dish, and soup geometry
    │   └── physical/             # independent rigid bodies for actual inventory
    └── robots/                   # framed cargo bodies, actuators, and contacts per robot
```

The root XML contains `<include>` directives for reusable modules. Because MuJoCo rejects including the same file at multiple stations, `scene_assets.load_mujoco_model()` recursively expands includes before compilation and loads binary assets explicitly. The original modules and their hashes are still retained in trajectory scene bundles.

To regenerate all five scenes and label textures:

```bash
.venv/bin/python tools/generate_kitchen_labels.py
.venv/bin/python tools/build_official_scenes.py
```

To export a flattened scene:

```python
from overcooked_physics.scene_assets import flatten_scene_xml

xml = flatten_scene_xml("src/overcooked_physics/scenes/official_cramped_room.xml")
```

The scene uses the official `(x, y)` grid, with north decreasing grid `y`. Keep the MDP layout and MJCF stations consistent when adding a scene.

## Benchmark outputs

```text
results/benchmark/scripted/
├── summary.json
├── episodes.csv
└── episodes/
    └── seed_0/
        ├── result.json
        ├── trajectory.jsonl.gz
        ├── scene.xml
        ├── objects/
        └── assets/
```

Each result contains the resolved official and physics configurations, upstream revision, package versions, policy source hash, scene hashes, deliveries, sparse and shaped rewards, milestones, path length, tracking error, `dropped_items`, detailed `physical_failures`, and wall time.

The seed is an episode/policy identifier. The default scene and official start state are deterministic; it is not a claim of randomized layouts.

### Trajectory schema 2.0

Every physics integration step has one JSON record in the gzip stream:

| Fields | Contents |
| --- | --- |
| `step`, `mdp_step` | Zero-based physics transition and corresponding official decision |
| `observation`, `next_observation` | Official grid state and lossless encoding, physical robot positions, `physical_held`, and `physical_lost_items` |
| `actions`, `policy_actions`, `new_actions` | Official joint action and the boundary where it was requested |
| `official_info` | Official per-agent sparse/shaped rewards and event information at the MDP boundary |
| `reward`, `score` | Sparse reward at the boundary and cumulative sparse score |
| `state`, `orders` | Official state, physical inventory, tracking error, drop events, and order status |
| `physics` | Post-step robot and item-body `qpos`, `qvel`, and `ctrl` |
| `done`, `terminated`, `truncated` | Horizon, external-cap, and physical-failure semantics |

An MDP reward is attached to the first physics record of that joint action, so rewards sum to the sparse score without dividing reward by integration steps. The remaining physics records have zero incremental reward.

`success` requires at least one delivery and no physical item loss. It is an evaluation metric, not an official terminal state. `terminated=true` marks a physical drop failure; the standard horizon remains a time-limit truncation. `--max-steps` is an external evaluation cap and does not rewrite `horizon`.

Read records without loading the entire trajectory into memory:

```python
from overcooked_physics import read_records

records = read_records("results/benchmark/scripted/episodes/seed_0/trajectory.jsonl.gz")
header = next(records)
for record in records:
    if record["record_type"] == "transition":
        print(record["step"], record["mdp_step"], record["reward"])
```

## Replay

```bash
MUJOCO_GL=egl .venv/bin/python examples/replay_trajectory.py \
  results/benchmark/scripted/episodes/seed_0/trajectory.jsonl.gz \
  --output-dir results/replay/seed_0
```

Replay reconstructs the pinned official MDP and the recorded scene bundle, then checks initial state, official joint transitions, every robot and item `qpos/qvel/ctrl`, observation chains, physical inventory and drop events, official event information, sparse score deltas, and both physical-failure and time-limit flags. `--max-steps N` validates a **physics-step** prefix. The default absolute tolerance is `1e-9`; bitwise reproducibility across different MuJoCo versions or hardware is not assumed.

Schema 2.0 is required; old custom-beef recordings are not accepted as OfficialSoup-v1 results.

## Validation

The following are deterministic functional runs with the scripted policy, not learned-policy or statistical results. Sparse score and shaping are reported separately.

| Run | MDP steps | Deliveries | Sparse score | Shaping | Physics steps | Dropped items | Maximum tracking error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| External 80-step cap | 80 | 2 | 40 | 34 | 38,985 | 0 | 0.150 m |
| Full official horizon | 400 | 3 | 60 | 59 | 68,478 | 0 | 0.385 m |

All 38,985 recorded physics transitions replayed completely: robot and item `qpos`, `qvel`, `ctrl`, sparse reward, and cumulative score had zero maximum absolute error at tolerance `1e-9`. The 400-step run ended with `termination_reason=horizon`, not early delivery termination. A five-step `StayPolicy` control produced zero deliveries and zero sparse/shaped reward.

A separate fault-injection run moved one held onion outside the cargo box. Both official and physical inventories then reported no held onion, `lost_items=1`, and `termination_reason=physical_drop`. Its 1,304 recorded physics transitions also replayed with zero maximum absolute error.

Additional checks covered:

- 400 randomized joint transitions against the directly instantiated official environment, including state, sparse reward, shaped reward, termination, and lossless observations;
- ingredient limits, manual cooking start, the 20-step boundary, dish-only soup pickup, 20-point delivery, non-terminal delivery, custom horizons, and old dynamics;
- all five MJCF layouts, official 96-dimensional feature encodings, dependency integrity, and wheel installation followed by a real joint action;
- actual item/cargo contacts, complete delivery accounting, injected-drop accounting and reset, and a 39-frame rendered GIF with ten-stage visual inspection.

The full-horizon maximum physical tracking error is **0.385 m**. This is a continuous-control limitation, not an MDP rule or replay mismatch; the current controller must not be presented as centimeter-accurate grid execution. Raw result paths are `results/physical_items_benchmark/`, `results/checks/physical_items_80/`, and `results/checks/physical_drop/`.

## Project layout

```text
overcooked_physics/
├── config/                     # official and physical execution defaults
├── docs/images/                # rendered overview, stages, and GIF
├── examples/                   # benchmark, demo, rendering, and replay CLIs
├── tools/                      # scene and label generators
├── src/overcooked_physics/
│   ├── official.py             # official MDP adapter; no alternate game rules
│   ├── api.py                  # joint-action to physical execution bridge
│   ├── policy.py               # scripted baseline using official joint planning
│   ├── physics.py              # MuJoCo dynamics and mecanum control
│   ├── items.py                # independent item rigid bodies and drop accounting
│   ├── geometry.py             # official grid-to-world mapping
│   ├── benchmark.py            # episode and multi-seed runners
│   ├── recording.py            # streaming schema 2.0 records and integrity
│   ├── metrics.py              # delivery, motion, and tracking metrics
│   ├── replay.py               # deterministic physics and MDP validation
│   ├── scene_assets.py         # include expansion, bundles, and asset hashes
│   └── scenes/                 # layouts and independent object XML modules
├── LICENSE
├── MANIFEST.in
├── pyproject.toml
└── README.md
```

## Limitations

- The official grid transition is authoritative; continuous robots track that transition. Physical collision or tracking failure does not rewrite the grid result and is reported separately.
- This is not a wheel-torque-only vehicle: the chassis controller includes force/torque assistance and attitude feedback.
- Pickup, placement, and delivery are official discrete interactions that move independent rigid bodies once; this is not contact-rich robotic-arm grasp planning. Physical drops terminate the episode rather than creating a resumable floor-item MDP.
- The scripted policy is a functional baseline, not an optimal multi-agent planner. The five scenes do not imply equally strong scripted performance on every layout.
- Exact replay is guaranteed only for the recorded software/hardware environment; cross-version determinism requires separate verification.

## Contributing

Issues and focused pull requests are welcome. When changing behavior:

1. Do not introduce a second implementation of official game rules or mix physical time into MDP time.
2. Pin and report upstream revisions and all non-default MDP parameters.
3. Validate all five scene bundles and exercise an actual soup delivery.
4. Record complete transitions and replay them before launching a long experiment.
5. Do not discard failed episodes or replace raw records with aggregate-only summaries.

## License and acknowledgements

Overcooked-Physics is released under the [MIT License](LICENSE).

Built with [MuJoCo](https://mujoco.org/). All official Overcooked game semantics are provided by the pinned [HumanCompatibleAI/overcooked_ai](https://github.com/HumanCompatibleAI/overcooked_ai) package. The mobile-robot physics, composable scenes, trajectory recording, and replay layer are implemented in this repository.
