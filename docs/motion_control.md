# Robot motion in MuJoCo

The [pickup clip](images/controlled_pickup.webp) shows robot B turning east, curling its fingers around an onion and lifting it. Each frame spans 20 physics steps, or 40 ms of simulated time. The [serving clip](images/ladle_service.webp) samples every 25 steps, or 50 ms. It starts with a ready pot and shows the ladle stroke and handoff with a cut between the two stations. Both loops pause on the last frame.

## From an action to a grasp

[Chassis control](../src/overcooked_physics/physics.py) steers toward the new heading during the current action. When parked close to a counter, the chassis first backs to within 30 mm of the aisle cell centre. This leaves room for the corners of the chassis and the folded arms to turn. The controller limits changes in planar velocity as a vector and preserves the direction of a half-turn near the angle wrap. A 45 ms response time filters small corrections. Carrying reduces the translation and yaw acceleration limits from 3.2 m/s² and 7.5 rad/s² to 1.0 m/s² and 2.0 rad/s².

[Arm planning](../src/overcooked_physics/arm_motion.py) uses the quintic progress function `10t³ − 15t⁴ + 6t⁵` for normalized time from zero to one. Fixed endpoints have zero reference velocity and acceleration. Folding and staging synchronize the arm joints. Reaching, lowering and lifting interpolate the grasp point, pitch, heading and roll relative to the chassis. The solver converts each wrist-local offset into an inverse kinematics target. A 35 ms filter tracks small corrections without restarting the trajectory.

### Arm geometry and limits

The upper arm measures 348 mm from the shoulder to the elbow. The forearm measures 318 mm from the elbow to the wrist. The [joint table](../src/overcooked_physics/models/mecanum_model.py) defines the mechanical stops and the position servo limits. Angles below are in degrees. The simulation and observations use radians. These limits are specific to this model. At zero shoulder pitch the arm points forward. Positive pitch lowers it.

| Joint in kinematic order | Local axis | Limits | Rest pose, left / right |
| --- | --- | ---: | ---: |
| Shoulder pitch | +Y | −78° to 142° | 114° / 114° |
| Shoulder yaw | +Z | −78° to 78° | 7° / −7° |
| Upper arm twist | +X | −112° to 112° | 13° / −13° |
| Elbow flexion | −Y | 5° to 130° | 122° / 122° |
| Forearm roll | +X | −145° to 145° | −45° / 45° |
| Wrist deviation | +Z | −62° to 62° | −5° / 5° |
| Wrist flexion | +Y | −78° to 80° | 3° / 3° |

For a given wrist position, several elbow poses can place the hand at the same target. The solver projects a downward, slightly outward preference onto the circle of possible elbow positions. It draws the elbow back for low reaches and increases the outward bias as the hand crosses the chest. Planned elbow flexion stays between 9° and 126°. The remaining wrist axes align the palm. The head tracks the work area with a filtered yaw and pitch command.

The [elbow test](../tests/test_arm_clearance.py) checks both arms at 1° intervals including the two stops. It calls MuJoCo’s `mj_geomDistance` on opposing visible parts, including the fork, moving insert, end rings and fasteners. This catches intersections between adjacent links that the contact solver skips. A second check requires at least 8 mm between the physical arm capsules. The [serving test](../tests/test_serving.py) checks both main housings and all 14 arm joint angles at each physics step.

### Measured clearance

The main upper-arm and forearm housings had 51.2 mm of clearance at reset. The previous four-axis model had 37.4 mm of overlap at reset using the same signed distance check. The values below are minimum distances between MuJoCo geometry pairs. The fork includes parts designed to run very close to the axle.

| Check | Minimum clearance |
| --- | ---: |
| Main housings across the 5° to 130° elbow sweep | 34.9 mm |
| Closest pair including fork, axle and trim across the sweep | 0.35 mm |
| Physical upper-arm and forearm capsules across the sweep | 9.9 mm |
| Left main housings during pickup, ladling and delivery | 43.2 mm |
| Right main housings during pickup, ladling and delivery | 47.6 mm |
| Ladle meshes above the worktop slabs during the fill action | 29.7 mm |

The serving route used a ready pot in `cramped_room` with robot B stationary. Robot A ran `south interact north east north interact south east south interact` for 21,817 physics steps. All 14 arm joints stayed at least 4.05° from a stop. A second route, `north west interact east north interact west`, checked the turn away from the pot after releasing an onion. The arm collision shapes registered no contact on either route. These checks cover the tested poses and trajectories. Fingers and held items can still overlap during assisted grasps.

### Hand control

[Hand control](../src/overcooked_physics/models/hand_model.py) drives 16 joints per hand. Four fingers each have three flexion joints. The thumb has four axes including opposition. The controller blends between eight postures for rest, opening, grasping produce, holding a rim, opening around a rim, operating a button and opening or closing around a handle. The arm servo command rate is limited to 4 rad/s. The finger reference limits are 9 rad/s and 68 rad/s². Measured velocities can differ under load.

[Grasping](../src/overcooked_physics/manipulation.py) uses the exact object identity and pose supplied by the simulator. A settled finger posture and grasp alignment within 28 mm activate a weld at the measured relative pose. Pickup requires a lift of at least 9 cm and a stable retreat. The constraint releases as the hand opens. For pot placement, the controller chooses the most open of three sites using measured ingredient positions. It lifts the empty hand above the rim and draws it back toward the chest before the chassis moves. The [item pool](../src/overcooked_physics/items.py) updates collision bounds when a slot changes shape.

## Ladling and serving

The [ladle controller](../src/overcooked_physics/serving.py) coordinates the right hand supporting the dish and the left hand operating the ladle. A waypoint on the robot side of the pot lifts the cup above the rim before it crosses. The reverse path returns the tool to the clip. Scoop progress requires the cup to reach the pot. Pour progress requires the tilted lip to be over the dish. The fill action finishes after the ladle is back in the clip.

[Soup visuals](../src/overcooked_physics/soup.py) animate stock, cooking progress, floating garnish, bubbles, the falling pot level, the liquid inside the tilted ladle and the rising level in the bowl. The stream follows an arc from the lip to the bowl. The tool follows the wrist through a MuJoCo mocap body and can roll within the grip. Neither the liquid nor the fingers apply contact forces. The animated transfer represents one official serving and does not simulate volume conservation or spills.

After release on the serving shelf, the bowl travels to the collection point over 1.05 s and rests there for 0.2 s. The game awards the delivery after this motion. An interrupted pour leaves the pot ready and restores an empty dish. An interrupted handoff restores the loaded bowl to the robot. These actions can be retried.

## Reproduce the measurements

Run from the project root with the installed package.

```bash
.venv/bin/python tools/benchmark_motion.py > motion.json
.venv/bin/python -m unittest discover -s tests -v
```

The following measurements used Python 3.10, MuJoCo 3.17.0 and a 2 ms physics step in `cramped_room`. Each pickup starts after 0.6 s of settling. A drives north before turning west. B turns east at its starting cell. Both timings include the turn. The eight-action route starts from a separate reset and sends A through `east north west west interact east north interact` while B stays still.

| Measurement | A picks up an onion | B picks up an onion | A delivers an onion to the pot |
| --- | ---: | ---: | ---: |
| Duration | 5.626 s | 5.560 s | 22.166 s |
| Peak arm joint speed | 3.246 rad/s | 3.063 rad/s | 3.786 rad/s |
| Arm RMS acceleration | 4.892 rad/s² | 4.794 rad/s² | 6.854 rad/s² |
| Arm RMS jerk | 1,895 rad/s³ | 1,979 rad/s³ | 3,605 rad/s³ |
| Largest arm command step | 0.00649 rad | 0.00613 rad | 0.00800 rad |
| Largest finger command step | 0.01521 rad | 0.01521 rad | 0.01521 rad |
| Peak planar acceleration | 5.507 m/s² | 5.266 m/s² | 5.964 m/s² |
| Dropped items | 0 | 0 | 0 |

Arm statistics pool the seven right-arm hinges. Acceleration and jerk come from successive differences of simulated joint velocities, including contact impulses. Command changes come from actuator inputs. These measurements describe fixed trajectories in one layout. The controller uses task-specific waypoints for the packaged arm lengths and worktop heights. Other robot geometries need new grasp offsets and clearance checks.
