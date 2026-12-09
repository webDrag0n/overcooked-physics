# Overcooked-Physics

[![Version](https://img.shields.io/badge/version-0.7.0-blue.svg)](https://github.com/webDrag0n/overcooked-physics)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![MuJoCo 3.x](https://img.shields.io/badge/MuJoCo-3.1%2B-orange.svg)](https://mujoco.org/)
[![Scene modules](https://img.shields.io/badge/MJCF-59%20modular%20assets-purple.svg)](#composable-scene-library)
[![Physics replay](https://img.shields.io/badge/physics%20replay-verified-success.svg)](#validation)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**An open-source MuJoCo benchmark for two-robot cooperative cooking, with composable 3D scenes, complete physics trajectories, configurable scoring, multi-seed evaluation, and deterministic replay.**

Overcooked-Physics is a standalone framework, not a wrapper around the official Overcooked environment. It does not require Robosuite or the parent DPT-Agent project.

<p align="center">
  <img src="docs/images/kitchen_overview.png" alt="Two mecanum robots in the enclosed Overcooked-Physics kitchen" width="800">
</p>

[Installation](#installation) · [Quickstart](#quickstart) · [Scene library](#composable-scene-library) · [Benchmark](#benchmark) · [Trajectory format](#trajectory-format) · [Replay](#replay-validation) · [Contributing](#contributing) · [License](#license)

## Features

- **Enclosed Overcooked-style kitchen:** perimeter walls and counters, a central handoff island, cooking pot, serving window, station labels, robot IDs, and a color guide.
- **Original-style item rules:** hold only one raw item, cook only the beef patty, and use a plate to assemble and serve the burger.
- **Composable MJCF assets:** 59 independent environment, station, item, and robot XML modules across three scene layouts, plus 12 label textures.
- **Two mecanum robots:** free rigid-body chassis, four driven wheel axles, eight passive rollers per wheel, and force/torque-level control.
- **Collaborative cooking:** ingredient collection, robot-to-robot handoff, pot assembly, cooking, plate pickup, delivery, and trash cleanup.
- **Complete records:** streaming JSONL.GZ transitions with observations, high-level and grounded actions, rewards, orders, pot contents, assembly contents, plate state, cooking progress, and `qpos/qvel/ctrl`.
- **Reproducible evaluation:** seeds, scoring weights, scene bundles, source hashes, multi-seed metrics, and CSV export.
- **Deterministic replay:** validate every recorded physics transition and regenerate rendered demonstrations.
- **Portable assets:** all MJCF modules and label textures are included in the wheel and copied into each recorded episode.

## Demonstration

The scripted baseline places lettuce and bread on the assembly counter, cooks only the beef patty, picks up a plate, combines the cooked patty with the vegetables on the plate, serves the plated burger, and clears the trash.

<p align="center">
  <img src="docs/images/demo.gif" alt="Beef-only cooking, plate pickup, and plated burger assembly" width="800">
</p>
<p align="center">
  <a href="docs/images/demo.gif">Open the full-resolution GIF</a>
</p>

<details>
<summary><strong>View the ten task stages</strong></summary>
<br>
<p align="center">
  <img src="docs/images/task_stages.png" alt="Ten stages of beef-only cooking, plate pickup, and final plated assembly" width="800">
</p>
</details>

## Installation

### Requirements

- Python 3.10 or newer
- MuJoCo 3.1 or newer, below 4.0
- EGL for headless rendering on Linux servers

### Install from source

```bash
git clone https://github.com/webDrag0n/overcooked-physics.git
cd overcooked-physics
python -m pip install .
```

For development:

```bash
python -m pip install -e .
```

For headless rendering:

```bash
export MUJOCO_GL=egl
```

All runtime dependencies are declared in [`pyproject.toml`](pyproject.toml). No additional package is required for trajectory recording or replay.

## Quickstart

Run three seeded benchmark episodes with small initial beef and trash position perturbations:

```bash
python examples/run_benchmark.py \
  --seeds 0 1 2 \
  --randomize \
  --output-dir results/benchmark/full \
  --allow-overwrite
```

Run and render one fully recorded episode:

```bash
MUJOCO_GL=egl python examples/run_kitchen.py \
  --output-dir results/demo \
  --allow-overwrite
```

Use the Python API with a custom policy:

```python
from overcooked_physics import Action, KitchenPolicy, run_benchmark, run_episode

result = run_episode(
    KitchenPolicy(),
    "results/my_episode",
    seed=0,
    config={"randomize": True, "render": False},
)

summary = run_benchmark(
    lambda seed: KitchenPolicy(),
    seeds=[0, 1, 2],
    output_dir="results/my_benchmark",
    config={"randomize": True, "render": False},
)
```

A custom policy implements `action(agent_idx, observation)` and returns an `Action` or `None`. High-level actions must remain active until their `GroundResult.done` is true; `run_episode` handles this persistence automatically.

Available action constructors include:

```python
Action.goto("beef")
Action.pick("payload")
Action.handoff()
Action.place("assembly")
Action.place("serve")
Action.wait()
```

## Composable scene library

The default `overcooked_kitchen.xml` is an enclosed Overcooked-style kitchen with perimeter walls, continuous counters, a central handoff island, a cooking pot, a serving window, and a color guide rendered into the scene. The original `kitchen_scene.xml` remains available as the classic layout.

<p align="center">
  <img src="docs/images/kitchen_side.png" alt="Isometric view of the enclosed kitchen, counters, robots, and serving window" width="800">
</p>

```text
src/overcooked_physics/scenes/
├── overcooked_kitchen.xml    # enclosed kitchen, default since v0.4
├── kitchen_scene.xml         # classic open kitchen
├── scene.xml                 # transport task
├── assets/labels/            # station, robot, and color-guide textures
└── objects/
    ├── overcooked/           # 23 modules for the enclosed kitchen
    │   ├── environment/      # room, walls, counters, cameras
    │   ├── stations/         # labeled ingredient, cooking, serving, plate, and waste stations
    │   ├── items/            # beef, lettuce, bread, plate, burger, trash
    │   └── robots/           # labeled bodies, actuators, contacts
    ├── kitchen/              # 22 classic kitchen modules
    └── transport/            # 14 transport modules
```

The library contains 59 object XML modules and 12 label textures. Environment files can contain related cameras or lights; every physical station and item has its own body XML. Robot bodies, actuators, and contacts are separated because MJCF requires them under different parent elements. The enclosed kitchen also reuses the classic lighting module.

### Locations and colors

All labels are rendered by MuJoCo in the scene itself, not added only to screenshots.

| Kitchen area | Text labels | Meaning |
| --- | --- | --- |
| North counter | `BEEF`, `LETTUCE`, `BREAD` | Red beef, green lettuce, and golden bread |
| Right counter | `COOK`, `TRASH` | Purple cooking station and gray waste bin |
| Left counter | `SERVE`, `PLATE`, `SCRAPS` | Teal serving station, white plate dispenser, and gray scrap source |
| Center island | `HANDOFF` | Yellow A-to-B ingredient handoff area |
| Robot bodies | `A`, `B` | Blue robot A and orange robot B |
| South floor | `KITCHEN COLOR GUIDE` | Color-to-object legend |

### Item names

The filename can differ from the stable MJCF identifier used by the policy and connector:

| Module | MJCF body | Purpose |
| --- | --- | --- |
| `objects/kitchen/items/beef.xml` | `payload` | Beef collected by robot A |
| `objects/kitchen/items/lettuce.xml` | `lettuce` | Burger ingredient collected by robot B |
| `objects/kitchen/items/bread.xml` | `bread` | Burger ingredient collected by robot B |
| `objects/kitchen/items/burger.xml` | `burger` | Assembled product |
| `objects/kitchen/items/trash.xml` | `trash` | Item cleared by robot A |

### Recompose a scene

An excerpt from [`overcooked_kitchen.xml`](src/overcooked_physics/scenes/overcooked_kitchen.xml):

```xml
<worldbody>
  <include file="objects/overcooked/environment/room.xml" />
  <include file="objects/overcooked/stations/beef_station.xml" />
  <include file="objects/overcooked/items/beef.xml" />
  <include file="objects/overcooked/robots/robot_A/body.xml" />
</worldbody>

<contact>
  <include file="objects/overcooked/robots/robot_A/contacts.xml" />
</contact>

<actuator>
  <include file="objects/overcooked/robots/robot_A/actuators.xml" />
</actuator>
```

Copy the full scene root and change or add include paths to create a new layout. Duplicate an object XML before changing its pose, color, or geometry if you want to preserve the original variant. Include paths are relative to the root scene, so keep the `objects/` directory beside it. Keep `assets/labels/` for the station text and color guide.

The built-in BeefBurger task expects both robots and all required objects. Preserve identifiers such as `payload`, `robot_A`, `robot_B`, and their joint names unless you also update the connector and policy. Station targets are read from named MJCF bodies at reset. Navigation obstacles include station `*_base` geometries and any additional `nav_*` geometries for walls, counters, and the handoff island. Moving a station and its item therefore updates the task target and A* obstacle automatically.

Use the enclosed preset for new scene files with a different filename, or select the classic preset for the original open kitchen:

```python
from overcooked_physics import OvercookedPhysicsEnv

env = OvercookedPhysicsEnv(
    scene_file="path/to/custom_scene.xml",
    scene_preset="overcooked",
)

classic = OvercookedPhysicsEnv(
    scene_file="src/overcooked_physics/scenes/kitchen_scene.xml",
    scene_preset="classic",
)
```

The corresponding YAML files are `config/overcooked_kitchen.yaml` and `config/classic_kitchen.yaml`. To regenerate the enclosed scene and its label textures after customization:

```bash
python tools/generate_kitchen_labels.py
python tools/build_overcooked_scene.py
```

To export a flattened MJCF without `include` directives:

```python
from overcooked_physics.scene_assets import flatten_scene_xml

xml = flatten_scene_xml("src/overcooked_physics/scenes/overcooked_kitchen.xml")
```

Flattening removes XML includes but does not inline PNG textures or other binary assets. `scene_assets.copy_scene_bundle()` copies the root scene and all recursive XML and binary dependencies. The benchmark records every asset hash plus a combined scene-bundle hash.

## Benchmark

### Task and termination

A successful episode requires **both** burger delivery and trash disposal. The default environment horizon is 40,000 physics steps, with `dt = 0.002` seconds. `--max-steps` can impose a smaller evaluation cap.

- `termination_reason=success`: all task goals are complete.
- `termination_reason=max_steps`: the external evaluation cap was reached.
- `termination_reason=horizon`: the environment horizon was reached.
- `truncated=true`: the episode ended without task success.

Capped failures are still complete recordings and are retained for analysis.

### Real pot cooking

The default `overcooked` preset uses `Overcooked-Physics Cooking-v3`: **single-item carrying, beef-only cooking, and a plate for final assembly.**

1. An agent can hold only one raw ingredient at a time. Picking another raw item while holding something is rejected with a `hands full` error.
2. Robot B picks up `lettuce` and places it on the assembly counter, then does the same for `bread`. These items are recorded in `assembly_contents`, not in the pot.
3. Robot A supplies `payload` by handoff. Use `Action.place("assembly")` to put **only the beef** into the pot. The pot does not accept lettuce or bread.
4. When `payload` is the only item in `pot_contents`, cooking starts automatically. During `cook_duration` physics steps, `cooking=true` and `cook_progress` advances from 0 to 1. The default is 1,200 steps, or 2.4 simulated seconds.
5. When the beef patty is cooked, `pot_patty=true` but `assembled` is still false. The pot contains a cooked patty, not a finished burger.
6. Use `Action.pick("plate")` at the plate station, then use `Action.pick("burger")` at the pot. The cooked patty, plate, lettuce, and bread are combined into the final burger. Only then do `assembled=true` and `plated=true`.
7. Use `Action.place("serve")` to deliver the plated burger.

The demonstration shows vegetables on the assembly counter, beef cooking alone, plate pickup, and final assembly on the plate. `assembly_contents`, `plate_holder`, and `plated` are recorded in every transition and in the order snapshot. A cooked patty cannot be picked up without a plate and both vegetables on the counter.

Set `cooking_enabled: false` to use the original instantaneous assembly behavior. The no-handoff negative control cannot cook the beef, and a plate does not allow picking raw meat while another raw item is held.

<p align="center">
  <img src="docs/images/cooking_pot.png" alt="Beef-only cooking, patty ready, plate pickup, and final plated burger" width="800">
</p>

Cooking is a deterministic state-machine transformation with object attachment, not a thermodynamic or chemical simulation.

### Scoring

The original team score is preserved and configurable in [`config/kitchen.yaml`](config/kitchen.yaml):

```yaml
scoring:
  serve: 100.0
  trash_disposal: 50.0
  step_cost: 0.003
  late_failure: 50.0
```

At physics step `t`:

```text
score(t) = 100 * served
         + 50 * trash_disposed
         - 0.003 * t
         - 50 * (t > deadline and not success)
```

The default deadline is 30,000 steps. A positive score alone does not imply success. `task_credit` is the sum of delivery and cleanup credits; `task_fraction` divides it by the maximum 150 task credits. Ingredient pickup and handoff milestones are logged but do not directly add score.

The shared team reward is the change in cumulative score:

```text
reward(t) = score(t) - score(t-1)
sum(reward) = final_score - initial_score
```

`OvercookedPhysicsEnv.step()` returns `(observation, cumulative_score, environment_done, info)`. Use `info["reward"]` for the incremental reward and `info["score_breakdown"]` for individual score terms. Every result also includes `reward_sum` and `score_consistency_error`.

### Negative controls

```bash
python examples/run_benchmark.py \
  --policy no_handoff --seeds 0 --max-steps 20000 \
  --output-dir results/benchmark/no_handoff

python examples/run_benchmark.py \
  --navigation direct --seeds 0 --max-steps 20000 \
  --output-dir results/benchmark/direct_nav
```

### Metrics

Each episode records:

- success, termination reason, physics steps, simulated time, and wall time;
- score components, total reward, and normalized task completion;
- first-completion times for eight task milestones;
- per-agent and total travel distance, and robot separation;
- policy calls, operator counts, action completions, failures, failure reasons, and idle steps.

Cross-seed output includes success rate, score and step statistics, successful-episode steps, path length, milestone completion rates, action failures, and total runtime. Standard deviations are population standard deviations. Small seed counts are functional checks, not substitutes for statistical evaluation.

## Trajectory format

```text
results/benchmark/full/
├── summary.json
├── episodes.csv
└── episodes/
    └── seed_0/
        ├── result.json
        ├── trajectory.jsonl.gz
        ├── scene.xml
        └── objects/              # all recursive MJCF dependencies
```

- **`summary.json`** — resolved configuration, environment metadata, episode summaries, and aggregates.
- **`episodes.csv`** — one row per episode for plotting and statistical analysis.
- **`result.json`** — score breakdown, termination, milestones, metrics, runtime provenance, and file hashes.
- **`trajectory.jsonl.gz`** — streaming JSON records; the full episode is not accumulated in memory.
- **`scene.xml` and `objects/`** — exact scene inputs required to reproduce the episode.

The `episode_start` record contains configuration, initial observations and physics state, RNG state, package/Python/MuJoCo versions, policy source hash, and scene-bundle metadata. Each `transition` contains:

| Fields | Contents |
| --- | --- |
| `observation`, `next_observation` | Structured per-agent observations before and after the step |
| `actions`, `policy_actions`, `new_actions` | Persistent commands, newly requested commands, and request flags |
| `ground_results` | Completion, failure status, and grounded action for each robot |
| `reward`, `score`, `score_breakdown` | Shared incremental reward, cumulative score, and score terms |
| `state`, `orders` | Holders, recipe progress, robot positions, and order completion |
| `physics` | Post-step MuJoCo `qpos`, `qvel`, and `ctrl` |
| `done`, `environment_done`, `terminated`, `truncated` | External and environment termination flags |

`step` is a zero-based transition index, while `state.t` is the number of completed physics steps. The default kitchen has 128 `qpos`, 120 `qvel`, and 14 `ctrl` values. The final `episode_end` record repeats the episode summary.

Read a trajectory as a stream:

```python
from overcooked_physics import read_records

records = read_records("results/benchmark/full/episodes/seed_0/trajectory.jsonl.gz")
header = next(records)
for record in records:
    if record["record_type"] == "transition":
        print(record["step"], record["reward"], record["score"])
```

Expect approximately 37–43 MiB per 20,000-step full-physics episode. RGB frames are sampled separately for visualization; numeric transitions cover every physics step.

## Replay validation

```bash
MUJOCO_GL=egl python examples/replay_trajectory.py \
  results/benchmark/full/episodes/seed_0/trajectory.jsonl.gz \
  --output-dir results/replay/seed_0
```

Replay checks the initial state, every high-level action, every post-step `qpos/qvel/ctrl`, structured observations, environment state, score deltas, and termination flags. It validates all recorded scene-asset hashes and rejects missing or modified dependencies. Legacy monolithic scene recordings remain supported.

The command writes `validation.json` and `replay.gif`. Use `--max-steps N` to validate a prefix; its report then has `complete=false`. The default absolute tolerance is `1e-9`. Exact reproducibility across different MuJoCo versions or hardware is not assumed.

## Validation

The following results used Python 3.11, MuJoCo 3.1.6, and the default scoring weights. The randomized aggregate uses seeds 0, 1, and 2.

| Configuration | Seeds | Success rate | Score | Physics steps |
| --- | --- | ---: | ---: | ---: |
| Single-item carrying + plated burger (v0.7) | 0 | 100% | 58.119 | 30,627 |
| Beef-only cooking + assembly (v0.6) | 0 | 100% | 103.821 | 15,393 |
| Real pot cooking (v0.5) | 0 | 100% | 95.403 | 18,199 |
| Full policy, enclosed Overcooked kitchen (v0.4) | 0 | 100% | 107.268 | 14,244 |
| Full policy, classic modular kitchen | 0 | 100% | 85.311 | 21,563 |
| Recomposed beef station and item | 0 | 100% | 88.356 | 20,548 |
| Full policy, randomized | 0, 1, 2 | 100% | 85.657 ± 0.318 | 21,447.7 mean |
| No handoff, capped | 0 | 0% | -60.000 | 20,000 |
| Direct navigation, capped | 0 | 0% | -60.000 | 20,000 |

The v0.7 plated-burger episode enforced one held item throughout. Lettuce and bread were placed on the assembly counter at steps 3,949 and 6,981, beef entered the pot alone at step 12,244, a plate was picked up at step 18,764, and the cooked patty was assembled on it at step 25,401. The plated burger was served at step 30,627 with zero action failures. All 30,627 transitions replayed with zero maximum error in `qpos`, `qvel`, `ctrl`, reward, and cumulative score. The report is in `results/plated_burger/replay/validation.json`.

The v0.6 beef-only episode kept lettuce and bread out of the pot throughout. Cooking began at step 9,318, the patty became ready at step 10,517, and it was combined with lettuce and bread at step 10,518. The assembled burger was served and trash was cleared with zero action failures. All 15,393 transitions replayed with zero maximum error in `qpos`, `qvel`, `ctrl`, reward, and cumulative score. The report is in `results/beef_burger/replay/validation.json`.

The v0.5 real-pot episode completed ingredient placement, automatic cooking, cooked-product pickup, serving, and trash disposal with zero action failures. Cooking started at step 12,244, the burger became ready at step 13,443, and it was picked up at step 13,444. All 18,199 transitions replayed with zero maximum error in `qpos`, `qvel`, `ctrl`, reward, and cumulative score. The report is in `results/cooking_kitchen/replay/validation.json`.

The v0.4 enclosed kitchen completed all eight milestones with zero action failures. Its 14,244 transitions were fully replayed with zero maximum error in `qpos`, `qvel`, `ctrl`, reward, and cumulative score. The validation report is in `results/enclosed_kitchen/replay/validation.json`.

The six retained full-length benchmark trajectories passed hash, observation-chain, score-invariant, and gzip-footer checks. Their 125,906 transitions were replayed with zero maximum error in `qpos`, `qvel`, `ctrl`, reward, and cumulative score on the verified environment.

The v0.3 modular default and recomposed episodes also passed complete replay with zero errors. In the recomposed example, both `beef_station` and `payload` move from `x=-2.5` to `x=-2.2`; the task target and A* obstacle update automatically without changing the policy. The source bundle is retained in `results/recombined_scene/scene/`, and the default validation is in `results/modular_scene/`.

The modular and original scene compilers produce identical body, geometry, joint, actuator, contact, and initial-state data. Baseline episodes also expose 34 recoverable `bread out of pickup range` failures for robot B, demonstrating why action-level metrics are retained alongside task success.

These scripted-controller results demonstrate framework functionality, not learned-policy improvement or conference-scale statistical evidence.

## Project layout

```text
overcooked_physics/
├── config/                     # benchmark and scoring defaults
├── docs/images/                # real screenshots and demonstration GIF
├── examples/                   # benchmark, demo, rendering, and replay CLIs
├── tools/                      # enclosed-scene and label generators
├── src/overcooked_physics/
│   ├── api.py                  # environment and action API
│   ├── physics.py              # MuJoCo dynamics and mecanum control
│   ├── connector.py            # task state machine and score components
│   ├── benchmark.py            # episode and multi-seed runners
│   ├── recording.py            # streaming trajectory records and integrity
│   ├── metrics.py              # episode and aggregate metrics
│   ├── replay.py               # deterministic trajectory validation
│   ├── scene_assets.py         # includes, bundles, hashes, and flattening
│   ├── models/                 # optional programmatic model generators
│   └── scenes/                 # root scenes and independent object XMLs
├── LICENSE
├── MANIFEST.in
├── pyproject.toml
└── README.md
```

## Scope and limitations

Chassis, wheel axles, contacts, and actuation are simulated by MuJoCo. The chassis controller also includes force/torque assistance and attitude feedback; this is not a wheel-torque-only vehicle model. Pick, handoff, ingredient placement, delivery, and disposal are discrete, range-checked high-level operations with object attachment, not contact-rich robotic-arm manipulation. Pot cooking is a timed state-machine transformation, not a thermodynamic or chemical simulation.

The current recipe uses fixed role assignments and an A* grid that models station obstacles, not general multi-robot motion planning or learned cooperation. The framework is at an alpha development stage and currently focuses on the BeefBurger and transport tasks.

## Contributing

Issues and focused pull requests are welcome. When changing scene assets or evaluation behavior:

1. Keep the default score compatible, or explicitly version the benchmark and document the change.
2. Validate all MJCF includes and preserve the stable identifiers required by existing policies.
3. Record seeds, resolved configuration, and the complete scene bundle with experimental results.
4. Run a short recording and replay before launching a long experiment:

```bash
python examples/run_kitchen.py \
  --max-steps 40 --no-render \
  --output-dir results/checks/smoke

python examples/replay_trajectory.py \
  results/checks/smoke/trajectory.jsonl.gz
```

Do not discard failed episodes or replace raw transition records with aggregate-only summaries.

## License

Overcooked-Physics is released under the [MIT License](LICENSE).

## Acknowledgements

Built with [MuJoCo](https://mujoco.org/). The task design is inspired by [Overcooked](https://github.com/HumanCompatibleAI/overcooked_ai), while using an independently implemented mobile-robot physics environment rather than the official Overcooked simulator.
