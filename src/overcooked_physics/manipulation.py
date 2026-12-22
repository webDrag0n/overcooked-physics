import mujoco
import numpy as np

from overcooked_physics.arm_motion import (
    ArmPath,
    QuinticPath,
    arm_angles,
    grasp_pose,
    quintic_duration,
)
from overcooked_physics.items import ItemSpec
from overcooked_physics.models.hand_model import GRASP_OFFSETS, HAND_JOINTS, hand_pose
from overcooked_physics.models.mecanum_model import HINGES
from overcooked_physics.serving import LadleMotion
from overcooked_physics.soup import SoupVisuals

DAMPING = np.array([3.0, 3.0, 1.65, 1.6, 0.30, 0.30, 0.30])
GESTURES = ("open", "rim_open", "dish", "handle", "handle_open", "sphere", "press", "stow")


def grasp_kind(name):
    return "dish" if name in ("dish", "soup") else "sphere"


def open_hand(name):
    return "rim_open" if grasp_kind(name) == "dish" else "open"


class ManipulationController:
    def __init__(self, model, data, items):
        self.model = model
        self.data = data
        self.items = items
        self.soup = SoupVisuals(model, data)
        self.dt = float(model.opt.timestep)
        self._initial_eq_data = model.eq_data.copy()
        self._initial_eq_obj1id = model.eq_obj1id.copy()
        self._initial_eq_obj2id = model.eq_obj2id.copy()
        self.robots = {}
        for agent, label in enumerate(("A", "B")):
            robot = f"robot_{label}"
            arms = {}
            for side in ("left", "right"):
                prefix = f"{robot}_{side}"
                joints = {}
                actuators = {}
                for name in HINGES:
                    joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}_{name}_joint")
                    actuator = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{prefix}_{name}")
                    if joint < 0 or actuator < 0:
                        raise ValueError(f"Missing humanoid arm joint or actuator: {prefix}_{name}")
                    joints[name] = joint
                    actuators[name] = actuator
                digits = [model.joint(f"{prefix}_{name}_joint").id for name in HAND_JOINTS]
                finger_motors = [model.actuator(f"{prefix}_{name}").id for name in HAND_JOINTS]
                hinges = [joints[name] for name in HINGES]
                motors = [actuators[name] for name in HINGES]
                sign = 1 if side == "left" else -1
                arms[side] = {
                    "joints": joints,
                    "actuators": actuators,
                    "shoulder": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}_shoulder"),
                    "hand": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}_hand"),
                    "grip": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{prefix}_grip"),
                    "index_tip": model.site(f"{prefix}_index_tip").id,
                    "finger_motors": np.array(finger_motors),
                    "finger_qpos": model.jnt_qposadr[digits],
                    "gestures": {key: hand_pose(key, side) for key in GESTURES},
                    "dofs": model.jnt_dofadr[hinges],
                    "limits": model.jnt_range[hinges],
                    "motors": motors,
                    "gain": model.actuator_gainprm[motors, 0],
                    "home": np.radians([114, 7 * sign, 13 * sign, 122, -45 * sign, -5 * sign, 3]),
                }
            look = [model.actuator(f"{robot}_look_{axis}").id for axis in ("yaw", "pitch")]
            self.robots[agent] = {
                "name": robot,
                "head": model.body(f"{robot}_head").id,
                "look": look,
                "head_qpos": model.jnt_qposadr[model.actuator_trnid[look, 0]],
                "body": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, robot),
                "arms": arms,
                "weld": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, f"{robot}_grasp_weld"),
                "welded_key": None,
                "active": None,
                "grasped": False,
                "arm": "right",
                "last_result": None,
            }
            if self.robots[agent]["weld"] < 0:
                raise ValueError(f"Missing assisted grasp weld for {robot}")
            self.data.eq_active[self.robots[agent]["weld"]] = 0

        self.ladle = LadleMotion(self)

    def _attach_weld(self, agent, key):
        robot = self.robots[agent]
        arm = robot["arms"][robot["arm"]]
        slot = self.items.assignments[key]
        item_body = self.items.slots[slot]["body"]
        hand = self.data.body(arm["hand"])
        item = self.data.body(item_body)
        inverse = np.zeros(4)
        relative = np.zeros(4)
        mujoco.mju_negQuat(inverse, hand.xquat)
        mujoco.mju_mulQuat(relative, inverse, item.xquat)
        weld = robot["weld"]
        self.model.eq_obj1id[weld] = arm["hand"]
        self.model.eq_obj2id[weld] = item_body
        self.model.eq_data[weld, 0:3] = 0
        self.model.eq_data[weld, 3:6] = hand.xmat.reshape(3, 3).T @ (item.xpos - hand.xpos)
        self.model.eq_data[weld, 6:10] = relative
        self.model.eq_data[weld, 10] = 1
        self.model.eq_data[weld, 11] = 0
        self.data.eq_active[weld] = 1
        robot["welded_key"] = key

    def _release_weld(self, agent):
        robot = self.robots[agent]
        self.data.eq_active[robot["weld"]] = 0
        robot["welded_key"] = None

    def reset(self):
        for agent, robot in self.robots.items():
            weld = robot["weld"]
            self.model.eq_data[weld] = self._initial_eq_data[weld]
            self.model.eq_obj1id[weld] = self._initial_eq_obj1id[weld]
            self.model.eq_obj2id[weld] = self._initial_eq_obj2id[weld]
            self._release_weld(agent)
            robot["active"] = None
            self.data.ctrl[robot["look"]] = (0, 0.075)
            self.data.qpos[robot["head_qpos"]] = (0, 0.075)
            robot["grasped"] = False
            robot["arm"] = "right"
            robot["last_result"] = None
            for side, arm in robot["arms"].items():
                home = arm["home"]
                arm["motion"] = ArmPath(home, arm["limits"], side)
                rest = arm["gestures"]["stow"]
                arm["gesture"] = "stow"
                arm["fingers_path"] = QuinticPath(rest, rest, 0.0)
                self.data.qpos[arm["finger_qpos"]] = rest
                self.data.ctrl[arm["finger_motors"]] = rest
                for name, angle in zip(HINGES, home):
                    self.data.qpos[self.model.jnt_qposadr[arm["joints"][name]]] = angle
                self.data.qvel[arm["dofs"]] = 0
        self.soup.reset()
        mujoco.mj_forward(self.model, self.data)
        for robot in self.robots.values():
            for arm in robot["arms"].values():
                self._servo(arm, initialize=True)
        for agent in self.robots:
            self.ladle.park(agent)

    def _servo(self, arm, initialize=False):
        # Express gravity/Coriolis compensation and velocity damping as a
        # small offset on the existing MuJoCo position servos (tau = kp * dq).
        dofs = arm["dofs"]
        torque = self.data.qfrc_bias[dofs] - DAMPING * self.data.qvel[dofs]
        desired = np.clip(arm["motion"].joints + torque / arm["gain"], *arm["limits"].T)
        motors = arm["motors"]
        if initialize:
            self.data.ctrl[motors] = desired
        else:
            # Limit the last stage as well, including noisy contact feedback
            # and large changes of the IK solution near full extension.
            error = desired - self.data.ctrl[motors]
            rate = np.clip(error / (0.016 + self.dt), -4.0, 4.0)
            self.data.ctrl[motors] += self.dt * rate

    def _gesture(self, arm, name):
        """Blend all sixteen digit joints on one time base, including reversals."""
        if arm["gesture"] != name:
            start = self.data.ctrl[arm["finger_motors"]]
            goal = arm["gestures"][name]
            seconds = quintic_duration(max(abs(goal - start)), 9.0, 68.0)
            arm["fingers_path"] = QuinticPath(start, goal, seconds)
            arm["gesture"] = name
        path = arm["fingers_path"]
        if not path.finished:
            self.data.ctrl[arm["finger_motors"]] = path.advance(self.dt)
        return path.finished and max(abs(self.data.qpos[arm["finger_qpos"]] - path.goal)) < 0.10

    def _point(self, arm, gesture):
        wrist = self.data.body(arm["hand"])
        return wrist.xpos + wrist.xmat.reshape(3, 3) @ GRASP_OFFSETS[gesture]

    def _command_target(
        self,
        agent,
        side,
        target,
        speed=1.0,
        wrist_offset=None,
        anchor=None,
        key=None,
        joint_speed=2.85,
        heading=None,
        roll=0.0,
    ):
        robot = self.robots[agent]
        arm = robot["arms"][side]
        task = robot["active"]
        phase = key or (task["phase"] if task is not None else "carry")
        body = self.data.body(robot["body"])
        local = body.xmat.reshape(3, 3).T @ (target - body.xpos)
        relative = local - self.model.body(arm["shoulder"]).pos
        if heading is None:
            # Approach from the working side. A neutral inward angle keeps
            # the wrist in front of its own shoulder during a close reach.
            heading = 0.52 if anchor is None else 0.40
            if phase == "carry" or (phase == "retreat" and task["operation"] == "pickup"):
                heading = 1.17
        if wrist_offset is None:
            wrist_offset = 0.16
        if anchor is None:
            pose = np.array([*relative, wrist_offset, heading, roll])
        else:
            pose = grasp_pose(relative, GRASP_OFFSETS[anchor], wrist_offset, heading, roll)
        if phase in ("close", "release"):
            phase = "descend"
        if phase in ("stage", "unclip", "clip", "support"):
            arm["motion"].move(phase, arm_angles(pose, side), self.dt, joint_speed=joint_speed)
        else:
            arm["motion"].move(phase, pose, self.dt, cartesian=True, speed=speed, joint_speed=joint_speed)
        return arm["motion"].finished

    def _carry_target(self, agent):
        robot = self.robots[agent]
        body = self.data.body(robot["body"])
        return body.xpos + body.xmat.reshape(3, 3) @ np.array([0.422, -0.035, 0.925])

    def _stage_target(self, agent, task=None):
        robot = self.robots[agent]
        body = self.data.body(robot["body"])
        if task is not None and task["operation"] == "fill":
            return body.xpos + body.xmat.reshape(3, 3) @ np.array([0.453, -0.328, 0.763])
        pose = [0.55, 0, 0.77]
        if task is not None and task["operation"] == "place" and task["target_key"][0] == "pot_ingredient":
            pose = [0.61, 0.0, 0.93]
        return body.xpos + body.xmat.reshape(3, 3) @ pose

    def grip_position(self, agent, side=None):
        robot = self.robots[agent]
        side = side or robot["arm"]
        return np.array(self.data.site_xpos[robot["arms"][side]["grip"]])

    def object_position(self, key):
        if key not in self.items.assignments:
            return None
        slot = self.items.slots[self.items.assignments[key]]
        return np.array(self.data.qpos[slot["qpos"] : slot["qpos"] + 3])

    def object_velocity(self, key):
        if key not in self.items.assignments:
            return None
        slot = self.items.slots[self.items.assignments[key]]
        return np.array(self.data.qvel[slot["dof"] : slot["dof"] + 3])

    def begin(self, agent, task):
        robot = self.robots[agent]
        if robot["active"] is not None:
            raise RuntimeError(f"Robot {agent} is already executing a manipulation skill")
        if task["operation"] == "place" and task["target_key"][0] == "pot_ingredient":
            task = {**task, "drop_target": self._pot_drop_target(task)}
        if task.get("serve"):
            x, y = task["target_grid"]
            task = {**task, "window": self.data.site(f"serve_{x}_{y}_handoff").xpos.copy()}
        robot["arm"] = task.get("arm", "right")
        robot["last_result"] = None
        robot["active"] = {
            **task,
            "phase": "stage",
            "phase_tick": 0,
            "ticks": 0,
            "status": "running",
            "failure_reason": None,
            "started": False,
        }

    def _phase(self, task, phase):
        task["phase"] = phase
        task["phase_tick"] = 0

    def _succeed(self, agent, task):
        task["status"] = "success"
        task["failure_reason"] = None

    def _fail(self, agent, task, reason):
        task["status"] = "failure"
        task["failure_reason"] = reason

    def _result(self, agent, task):
        return {
            "agent": agent,
            "operation": task["operation"],
            "target": list(task["target_grid"]),
            "arm": task.get("arm", "right"),
            "success": task["status"] == "success",
            "status": task["status"],
            "failure_reason": task["failure_reason"],
            "phase": task["phase"],
            "physics_ticks": task["ticks"],
            "grasp_mode": "scene_assisted",
            "grasp_verified": task.get("grasp_verified", False),
            "scoop": float(task.get("scoop", 0)),
            "pour": float(task.get("pour", 0)),
            "handoff": float(task.get("handoff", 0)),
        }

    def complete(self, agent):
        robot = self.robots[agent]
        task = robot["active"]
        if task is None:
            return robot["last_result"]
        if task["status"] == "running":
            self._fail(agent, task, "manipulation_step_budget_exhausted")
        if task["status"] == "failure" and task["operation"] == "pickup" and robot["welded_key"] is not None:
            self._release_weld(agent)
            key = task["source_key"]
            if key in self.items.assignments:
                slot = self.items.slots[self.items.assignments[key]]
                start = slot["qpos"]
                self.data.qpos[start : start + 7] = task["source_pose"]
                self.data.qvel[slot["dof"] : slot["dof"] + 6] = 0
        if task["status"] == "failure" and task.get("released"):
            self._restore_held(agent, task)
        if task["operation"] == "fill":
            self.soup.finish(agent)
            self.ladle.park(agent)
        result = self._result(agent, task)
        robot["last_result"] = result
        robot["active"] = None
        return result

    def _restore_held(self, agent, task):
        """Roll back an interrupted release when the official action becomes STAY."""
        robot = self.robots[agent]
        key = task["target_key"] if task.get("placed") else ("held", agent)
        if key not in self.items.assignments:
            return  # A physical drop is terminal and must stay lost.
        slot = self.items.slots[self.items.assignments[key]]
        self.items.delivering.discard(key)
        self.items.claim(key, ("held", agent), self.items.specs[key])
        hand = self.data.body(robot["arms"][robot["arm"]]["hand"])
        relative = self.model.eq_data[robot["weld"]]
        start = slot["qpos"]
        self.data.qpos[start : start + 3] = hand.xpos + hand.xmat.reshape(3, 3) @ relative[3:6]
        mujoco.mju_mulQuat(self.data.qpos[start + 3 : start + 7], hand.xquat, relative[6:10])
        self.data.qvel[slot["dof"] : slot["dof"] + 6] = 0
        self.data.eq_active[robot["weld"]] = 1
        robot["welded_key"] = ("held", agent)
        robot["grasped"] = True

    def _timeout(self, agent, task, limit, reason):
        if task["status"] == "running" and task["phase_tick"] >= limit:
            self._fail(agent, task, reason)
            return True
        return False

    def _pickup(self, agent, task, arm):
        key = task["source_key"]
        position = self.object_position(key)
        if position is None:
            self._fail(agent, task, "target_object_disappeared")
            return
        side = task["arm"]
        kind = grasp_kind(task["object_name"])
        phase = task["phase"]
        palm = self._point(arm, kind)
        if phase in ("approach", "descend", "close"):
            # Do not chase the same object once it is attached. The task's
            # source slot is authoritative even among identical ingredients.
            target = position.copy()
            if phase == "approach":
                target[2] += 0.17
            elif kind == "dish":
                target[2] += 0.010
            settled = self._command_target(
                agent, side, target, anchor=kind, speed=0.65 if phase == "descend" else 1.0
            )
            shaped = self._gesture(arm, kind if phase == "close" else open_hand(task["object_name"]))
            error = np.linalg.norm(palm - target)
            if phase == "close":
                # Game-style grasp. Gate on measured reach and finger posture.
                # Binding the current relative pose avoids snapping the object.
                if shaped and settled and error < 0.028:
                    task["lift_origin"] = position.copy()
                    start = self.items.slots[self.items.assignments[key]]["qpos"]
                    task["source_pose"] = self.data.qpos[start : start + 7].copy()
                    self._attach_weld(agent, key)
                    self._phase(task, "lift")
                self._timeout(agent, task, 400, "hand_not_aligned")
            else:
                if settled and shaped and error < 0.035:
                    self._phase(task, "descend" if phase == "approach" else "close")
                self._timeout(agent, task, 800, "object_not_reached")
        elif phase == "lift":
            target = task["lift_origin"] + [0, 0, 0.17]
            settled = self._command_target(agent, side, target, speed=0.55, anchor=kind)
            self._gesture(arm, kind)
            if (
                settled
                and position[2] >= task["lift_origin"][2] + 0.09
                and np.linalg.norm(palm - position) < 0.06
            ):
                task["grasp_verified"] = True
                self._phase(task, "retreat")
            self._timeout(agent, task, 600, "object_not_lifted")
        elif phase == "retreat":
            target = self._carry_target(agent)
            finished = self._command_target(agent, side, target)
            self._gesture(arm, kind)
            robot = self.robots[agent]
            if (
                finished
                and np.linalg.norm(self.grip_position(agent) - target) < 0.07
                and np.linalg.norm(palm - position) < 0.065
                and self.data.eq_active[robot["weld"]]
            ):
                spec = ItemSpec(task["object_name"], task["target_grid"], task["object_name"] == "soup")
                self.items.claim(key, ("held", agent), spec)
                robot["welded_key"] = ("held", agent)
                robot["grasped"] = True
                self._succeed(agent, task)
            self._timeout(agent, task, 650, "object_not_secured_in_carry_pose")

    def _pot_drop_target(self, task):
        # Three 7 cm ingredients fit side by side on a 10 cm circle inside
        # the rim. Pick the most open sector once, before approaching.
        target = np.array(task["world_position"], dtype=float)
        grid = task["target_grid"]
        occupied = [
            self.object_position(key)[:2]
            for key in self.items.assignments
            if key[:2] == ("pot_ingredient", grid)
        ]
        angles = np.arange(3) * (2 * np.pi / 3)
        sites = target[:2] + 0.10 * np.column_stack((np.sin(angles), np.cos(angles)))
        if occupied:
            separation = np.linalg.norm(sites[:, None, :] - np.asarray(occupied), axis=2)
            target[:2] = sites[separation.min(axis=1).argmax()]
        else:
            target[:2] = sites[0]
        return target

    def _place(self, agent, task, arm):
        key = ("held", agent)
        target = np.asarray(task.get("drop_target", task["world_position"]), dtype=float)
        into_pot = task["target_key"][0] == "pot_ingredient"
        kind = grasp_kind(task["object_name"])
        phase = task["phase"]
        if phase == "handoff":
            self._handoff(agent, task)
            return
        if phase == "clear_pot":
            # Pull back at rim height before turning the base. Folding directly
            # from above the pot sweeps the forearm down across the near rim.
            near = self._carry_target(agent)
            finished = self._command_target(agent, task["arm"], near, heading=1.17)
            self._gesture(arm, "stow")
            if finished and np.linalg.norm(self.grip_position(agent) - near) < 0.045:
                self._succeed(agent, task)
            self._timeout(agent, task, 850, "hand_did_not_clear_pot")
            return
        if key not in self.items.assignments and phase != "retreat":
            self._fail(agent, task, "held_object_disappeared")
            return
        aim = target.copy()
        if phase in ("approach", "retreat"):
            aim[2] += 0.30 if into_pot else 0.18
        elif into_pot:
            aim[2] += 0.24
        else:
            aim[2] += 0.01
        settled = self._command_target(
            agent,
            task["arm"],
            aim,
            speed=0.52 if phase == "descend" else 1.0,
            anchor=kind,
            wrist_offset=0.075 if into_pot else 0.16,
        )
        opening = phase in ("release", "retreat")
        shaped = self._gesture(arm, open_hand(task["object_name"]) if opening else kind)
        error = np.linalg.norm(self._point(arm, kind) - aim)
        if phase == "approach":
            if settled and error < 0.065:
                self._phase(task, "descend")
            self._timeout(agent, task, 850, "placement_pre_pose_unreachable")
        elif phase == "descend":
            slow = np.linalg.norm(self.object_velocity(key)) < 0.25
            if settled and error < 0.055 and slow:
                self._phase(task, "release")
            self._timeout(agent, task, 600, "placement_surface_not_reached")
        elif phase == "release":
            path = arm["fingers_path"]
            if not task.get("released") and path.elapsed >= 0.35 * path.seconds:
                task["released"] = self.robots[agent]["welded_key"] == key
                self._release_weld(agent)
            position = self.object_position(key)
            if into_pot:
                released = (
                    np.linalg.norm(position[:2] - task["world_position"][:2]) < 0.24
                    and 0.50 < position[2] < 1.01
                )
            else:
                released = np.linalg.norm(position - target) < 0.15
            if released and shaped and task.get("released"):
                self.items.claim(
                    key,
                    task["target_key"],
                    ItemSpec(task["object_name"], task["target_grid"], task["object_name"] == "soup"),
                )
                task["placed"] = True
                self.robots[agent]["grasped"] = False
                self._phase(task, "retreat")
            self._timeout(agent, task, 420, "object_not_stable_at_placement_target")
        elif phase == "retreat":
            position = self.object_position(task["target_key"])
            if settled and position is not None and np.linalg.norm(self._point(arm, kind) - position) > 0.10:
                if into_pot:
                    self._phase(task, "clear_pot")
                elif task.get("serve"):
                    task["origin"] = position
                    self._phase(task, "handoff")
                else:
                    self._succeed(agent, task)
            self._timeout(agent, task, 600, "hand_did_not_clear_placed_object")

    def _handoff(self, agent, task):
        # The restaurant side is outside the MDP. Once the bowl is resting
        # on the pass, slide it through the window before awarding delivery.
        arm = self.robots[agent]["arms"][task["arm"]]
        arm["motion"].move("stow", arm["home"], self.dt)
        self._gesture(arm, "stow")
        t = min(1.0, task["phase_tick"] * self.dt / 1.05)
        task["handoff"] = u = t**3 * (10 - 15 * t + 6 * t * t)
        end = task["window"] + [0, 0, 0.018]
        self.items.slide_to_window(task["target_key"], (1 - u) * task["origin"] + u * end)
        if task["phase_tick"] * self.dt >= 1.25:
            self._succeed(agent, task)

    def _cook(self, agent, task, arm):
        target = np.asarray(task["world_position"], dtype=float)
        phase = task["phase"]
        aim = target.copy()
        # Position the fingertip centre just above the raised switch face.
        aim[2] += 0.004 if phase == "press" else 0.135
        settled = self._command_target(
            agent, task["arm"], aim, anchor="press", wrist_offset=0.26, heading=0.90
        )
        shaped = self._gesture(arm, "press")
        distance = np.linalg.norm(self.data.site_xpos[arm["index_tip"]] - aim)
        if settled and shaped and distance < 0.06:
            if phase == "retreat":
                self._succeed(agent, task)
            else:
                self._phase(task, "press" if phase == "approach" else "retreat")
        self._timeout(agent, task, 750, "pot_control_unreachable")

    def _look(self, agent, task):
        """Lead a reach with a small gaze shift, keeping the neck relaxed on the move."""
        robot = self.robots[agent]
        gaze = robot["look"]
        if task is None:
            goal = (0.0, 0.16 if robot["grasped"] else 0.075)
        else:
            target = task["world_position"]
            if task["operation"] == "fill":
                phase = task["phase"]
                if phase in ("stage", "grip_ladle", "unclip", "clip", "release_ladle"):
                    target = self._point(robot["arms"]["left"], "handle")
                elif phase in ("over_bowl", "pour", "level"):
                    target = self.object_position(("held", agent))
            elif task["phase"] == "handoff":
                target = task["window"]
            root = self.data.body(robot["body"])
            local = root.xmat.reshape(3, 3).T @ (target - self.data.xpos[robot["head"]])
            azimuth = np.arctan2(local[1], max(local[0], 0.12))
            pitch = np.arctan2(-local[2], np.hypot(*local[:2]))
            goal = (np.clip(azimuth * 0.65, -0.56, 0.56), np.clip(pitch * 0.6, 0.04, 0.36))
        command = self.data.ctrl[gaze]
        self.data.ctrl[gaze] = command + self.dt * np.clip((goal - command) / 0.18, -1.35, 1.35)

    def update(self, ready_agents):
        self.soup.simmer()
        for agent, robot in self.robots.items():
            task = robot["active"]
            self._look(agent, task)
            side = robot["arm"]
            arm = robot["arms"][side]
            filling = task is not None and task["operation"] == "fill"
            if not filling:
                self.ladle.park(agent)
            for other_side, other_arm in robot["arms"].items():
                if other_side != side and not filling:
                    other_arm["motion"].move("stow", other_arm["home"], self.dt)
                    self._gesture(other_arm, "stow")
            held = self.items.specs.get(("held", agent))
            if task is None:
                if robot["grasped"] and held:
                    self._command_target(agent, side, self._carry_target(agent))
                    self._gesture(arm, grasp_kind(held.name))
                else:
                    arm["motion"].move("stow", arm["home"], self.dt)
                    self._gesture(arm, "stow")
                continue
            if task["status"] != "running":
                continue
            task["ticks"] += 1
            if agent in ready_agents and not task["started"]:
                task["started"] = True
                body = self.data.body(robot["body"])
                task["base_position"] = body.xpos[:2].copy()
                task["base_yaw"] = float(np.arctan2(body.xmat[3], body.xmat[0]))
            if filling:
                self._command_target(agent, side, self._stage_target(agent, task), key="support")
                self._gesture(arm, "dish")
                self.ladle.update(agent, task)
                continue
            if not task["started"] or task["phase"] == "stage":
                if not task["started"] and held is None:
                    arm["motion"].move("stow", arm["home"], self.dt)
                    self._gesture(arm, "stow")
                    continue
                target = self._stage_target(agent, task)
                self._command_target(agent, side, target, wrist_offset=0.08 if target[2] > 1.0 else 0.16)
                self._gesture(arm, grasp_kind(held.name) if held else open_hand(task["object_name"]))
                if task["started"]:
                    task["phase_tick"] += 1
                    if arm["motion"].finished and np.linalg.norm(self.grip_position(agent) - target) < 0.14:
                        self._phase(task, "approach")
                    self._timeout(agent, task, 1200, "safe_arm_staging_pose_unreachable")
                continue
            task["phase_tick"] += 1
            if task["operation"] == "pickup":
                self._pickup(agent, task, arm)
            elif task["operation"] == "place":
                self._place(agent, task, arm)
            elif task["operation"] == "cook":
                self._cook(agent, task, arm)
            else:
                self._fail(agent, task, "unknown_manipulation_operation")
        for robot in self.robots.values():
            for arm in robot["arms"].values():
                self._servo(arm)

    def manipulation_done(self, agent):
        task = self.robots[agent]["active"]
        return task is None or task["status"] != "running"

    def snapshot(self, agent):
        robot = self.robots[agent]
        task = robot["active"]
        joints = {}
        for side, arm in robot["arms"].items():
            joints[side] = {
                name: float(self.data.qpos[int(self.model.jnt_qposadr[joint])])
                for name, joint in arm["joints"].items()
            }
        return {
            "robot_type": "mecanum_humanoid_dexterous",
            "head_joint_positions": dict(zip(("yaw", "pitch"), self.data.qpos[robot["head_qpos"]].tolist())),
            "hand_gestures": {side: arm["gesture"] for side, arm in robot["arms"].items()},
            "finger_joint_positions": {
                side: self.data.qpos[arm["finger_qpos"]].round(5).tolist()
                for side, arm in robot["arms"].items()
            },
            "active_skill": self._result(agent, task) if task is not None else None,
            "last_skill_result": robot["last_result"],
            "grasped": robot["grasped"],
            "grasp_constraint_active": bool(self.data.eq_active[robot["weld"]]),
            "grip_position": self.grip_position(agent).round(6).tolist(),
            "arm_joint_positions": joints,
        }
