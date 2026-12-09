from pathlib import Path

import numpy as np
from overcooked_physics import state as pyhop

from overcooked_physics.api_types import EnvConnector, GroundResult
from overcooked_physics.physics import Transport3DEnv


class Transport3DConnector(EnvConnector):
    name = "transport3d"

    def __init__(self, env_conf, display=False):
        self.cfg = dict(env_conf)
        scene_file = self.cfg.get("scene_file")
        if scene_file is None:
            scene_file = Path(__file__).resolve().parent / "scenes" / "scene.xml"
        self.num_agents = 2
        self.horizon = int(self.cfg.get("horizon", 2000))
        self.speed = float(self.cfg.get("speed", 1.2))
        self.frame_every = int(self.cfg.get("frame_every", 20))
        self._env = Transport3DEnv(
            scene_file,
            seed=int(self.cfg.get("seed", 0)),
            randomize=bool(self.cfg.get("randomize", False)),
            render=bool(display or self.cfg.get("render", False)),
            drive_model=self.cfg.get("drive_model", "kinematic"),
            render_width=int(self.cfg.get("render_width", 800)),
            render_height=int(self.cfg.get("render_height", 600)),
            custom_cameras=bool(self.cfg.get("custom_cameras", False)),
        )
        self.stations = {
            "start": np.array([-2.0, -1.5]),
            "handover": np.array([0.0, 0.0]),
            "target_bin": np.array([2.0, 1.5]),
            "trash": np.array([1.5, -1.5]),
            "trash_bin": np.array([-2.0, 1.5]),
        }
        self._t = 0
        self.frames = [] if self._env.renderer is not None else None
        self.reset()

    def reset(self):
        self._env.reset()
        self._t = 0
        if not hasattr(self, "holders"):
            self.holders = {"payload": None, "trash": None}
        else:
            for object_name in self.holders:
                self.holders[object_name] = None
        self.placed = {"payload": False, "trash": False}
        self.active_target = [None, None]
        self.route_stage = [0, 0]
        if self.frames is not None:
            self.frames = [self._env.render("overview")]
        return self.state_snapshot()

    @staticmethod
    def _label(agent_idx):
        return "A" if agent_idx == 0 else "B"

    def _holding(self, agent_idx):
        label = self._label(agent_idx)
        for obj, holder in self.holders.items():
            if holder == label:
                return obj
        return None

    def _distance(self, agent_idx, target):
        return float(np.linalg.norm(self._env.robot_position(agent_idx) - np.asarray(target)))

    def _target_position(self, agent_idx, target):
        if target in ("payload", "trash"):
            return self._env.object_position(target)[:2]
        position = np.array(self.stations[target], copy=True)
        if target == "handover":
            position[1] += -0.28 if agent_idx == 0 else 0.28
        elif target == "start":
            position[0] -= 0.65
        elif target in ("target_bin", "trash_bin"):
            position[0] -= 0.75
        return position

    def _at(self, agent_idx, target, tolerance=0.16):
        return self._distance(agent_idx, self._target_position(agent_idx, target)) <= tolerance

    def _goto(self, agent_idx, target):
        current = self._env.robot_position(agent_idx)
        if self.active_target[agent_idx] != target:
            self.active_target[agent_idx] = target
            self.route_stage[agent_idx] = 0
        via = None
        if (agent_idx == 0 and target == "handover" and self.route_stage[agent_idx] < 2
                and current[0] < -1.0 and current[1] < -0.75):
            if self.route_stage[agent_idx] == 0:
                via = np.array([-2.65, -2.5])
                next_stage = 1
            else:
                via = np.array([0.0, -2.5])
                next_stage = 2
            if float(np.linalg.norm(current - via)) <= 0.22:
                self.route_stage[agent_idx] = next_stage
                via = np.array([0.0, -2.5]) if next_stage == 1 else None
        destination = via if via is not None else self._target_position(agent_idx, target)
        delta = destination - current
        distance = float(np.linalg.norm(delta))
        tolerance = {"start": 0.30, "handover": 0.16, "trash": 0.32,
                     "target_bin": 0.52, "trash_bin": 0.52}.get(target, 0.16)
        if via is None and distance <= tolerance:
            self._env.set_controls(agent_idx, 0, 0, 0)
            return GroundResult(done=True, status="Succeeded", env_action={"target": target, "stop": True})
        velocity = delta / max(distance, 1e-8) * min(self.speed, distance * 2.5)
        yaw_rate = 0.0
        self._env.set_controls(agent_idx, velocity[0], velocity[1], yaw_rate)
        return GroundResult(
            done=False,
            status=f"Working, moving to {target} ({distance:.2f}m)",
            env_action={"target": target, "via": None if via is None else via.tolist(),
                        "vx": float(velocity[0]), "vy": float(velocity[1]), "w": yaw_rate},
        )

    def _pick(self, agent_idx, object_name):
        if object_name not in self.holders:
            return GroundResult(done=True, status=f"Failed, unknown object {object_name}")
        if self.placed[object_name]:
            return GroundResult(done=True, status=f"Failed, {object_name} already placed")
        if self._holding(agent_idx) is not None:
            return GroundResult(done=True, status=f"Failed, already holding {self._holding(agent_idx)}")
        if self.holders[object_name] is not None:
            return GroundResult(done=True, status=f"Failed, {object_name} held by {self.holders[object_name]}")
        if self._distance(agent_idx, self._env.object_position(object_name)[:2]) > 0.75:
            return GroundResult(done=True, status=f"Failed, {object_name} out of pickup range")
        self.holders[object_name] = self._label(agent_idx)
        return GroundResult(done=True, status="Succeeded", env_action={"pick": object_name})

    def _handoff(self, agent_idx):
        if agent_idx != 1:
            return GroundResult(done=True, status="Failed, robot B must receive the handoff")
        if self.holders["payload"] != "A":
            return GroundResult(done=True, status="Failed, robot A is not holding payload")
        separation = float(np.linalg.norm(self._env.robot_position(0) - self._env.robot_position(1)))
        if separation > float(self.cfg.get("handoff_range", 0.85)):
            return GroundResult(done=True, status=f"Failed, robots too far for handoff ({separation:.2f}m)")
        self.holders["payload"] = "B"
        return GroundResult(done=True, status="Succeeded", env_action={"handoff": "A->B", "distance": separation})

    def _place(self, agent_idx, destination):
        object_name = self._holding(agent_idx)
        if object_name is None:
            return GroundResult(done=True, status="Failed, not holding an object")
        expected = "target_bin" if object_name == "payload" else "trash_bin"
        if destination != expected:
            return GroundResult(done=True, status=f"Failed, {object_name} belongs in {expected}")
        if self._distance(agent_idx, self._target_position(agent_idx, destination)) > 0.80:
            return GroundResult(done=True, status=f"Failed, {destination} out of placement range")
        self.holders[object_name] = None
        self.placed[object_name] = True
        position = np.array([*self.stations[destination], 0.16])
        self._env.set_object_pose(object_name, position)
        return GroundResult(done=True, status="Succeeded", env_action={"place": object_name, "in": destination})

    def tick(self, pending_ops):
        results = {}
        for agent_idx in range(self.num_agents):
            op = pending_ops.get(agent_idx)
            if op is None or op[0] == "op_wait":
                self._env.set_controls(agent_idx, 0, 0, 0)
                results[agent_idx] = GroundResult(done=True, status="", env_action={"wait": True})
                continue
            args = list((op[1] or {}).get("args", []))
            if args and isinstance(args[0], int):
                args = args[1:]
            name = op[0]
            if name == "op_goto" and args:
                results[agent_idx] = self._goto(agent_idx, args[0])
            elif name == "op_pick" and args:
                self._env.set_controls(agent_idx, 0, 0, 0)
                results[agent_idx] = self._pick(agent_idx, args[0])
            elif name == "op_handoff":
                self._env.set_controls(agent_idx, 0, 0, 0)
                results[agent_idx] = self._handoff(agent_idx)
            elif name == "op_place" and args:
                self._env.set_controls(agent_idx, 0, 0, 0)
                results[agent_idx] = self._place(agent_idx, args[0])
            else:
                self._env.set_controls(agent_idx, 0, 0, 0)
                results[agent_idx] = GroundResult(done=True, status=f"Failed, unknown operator {name}{tuple(args)}")
        self._env.step()
        for object_name, holder in self.holders.items():
            if holder is not None:
                agent_idx = 0 if holder == "A" else 1
                x, y = self._env.robot_position(agent_idx)
                self._env.set_object_pose(object_name, np.array([x, y, 0.36]))
        self._t += 1
        if self.frames is not None and self._t % self.frame_every == 0:
            self.frames.append(self._env.render("overview"))
        return results

    @property
    def timestep(self):
        return self._t

    def is_done(self):
        return all(self.placed.values()) or self._t >= self.horizon

    def episode_score(self):
        score = (50 if self.placed["payload"] else 0) + (30 if self.placed["trash"] else 0)
        return float(score - 0.002 * self._t)

    def is_success(self):
        return all(self.placed.values())

    def featurize(self, agent_idx):
        state = pyhop.State(f"transport3d_agent_{agent_idx}")
        state.agent = agent_idx
        state.position = self._env.robot_position(agent_idx).tolist()
        state.holding = self._holding(agent_idx)
        state.partner_holding = self._holding(1 - agent_idx)
        state.payload_holder = self.holders["payload"]
        state.trash_holder = self.holders["trash"]
        state.payload_placed = self.placed["payload"]
        state.trash_placed = self.placed["trash"]
        state.at_start = self._at(agent_idx, "start", tolerance=0.35)
        state.at_handover = self._at(agent_idx, "handover", tolerance=0.35)
        state.partner_at_handover = self._at(1 - agent_idx, "handover", tolerance=0.35)
        state.at_target = self._at(agent_idx, "target_bin", tolerance=0.80)
        state.at_trash = self._at(agent_idx, "trash", tolerance=0.60)
        state.at_trash_bin = self._at(agent_idx, "trash_bin", tolerance=0.80)
        state.signature = (
            tuple(np.round(self._env.robot_position(agent_idx), 2)),
            state.holding,
            state.partner_holding,
            state.payload_placed,
            state.trash_placed,
        )
        return state

    def observation_spec(self):
        return {"type": "structured_json", "agents": 2, "fields": ["position", "holding", "partner_holding", "placed"]}

    def action_spec(self):
        return {"type": "mid_level_ops", "operators": self.allowed_operators(), "low_level": "continuous vx/vy/yaw_rate"}

    def env_legend(self):
        return (
            "3D MuJoCo dual-mobile-robot transport. A picks payload at start and hands it to B at handover; "
            "B places payload in target_bin. A picks trash and places it in trash_bin. "
            "Pickups require range <=0.75m, handoff <=0.85m, placement <=0.80m. "
            "Each chassis is a free rigid body with four driven wheel axles and eight passive rollers per wheel. "
            "Mecanum inverse kinematics maps desired velocity to wheel motors and force/torque-level chassis actuation "
            "with attitude feedback; chassis positions are never written directly by the controller. "
        )

    def allowed_operators(self):
        return ["op_goto", "op_pick", "op_handoff", "op_place", "op_wait"]

    def orders_snapshot(self):
        return [
            {"name": "payload", "holder": self.holders["payload"], "placed": self.placed["payload"], "destination": "target_bin"},
            {"name": "trash", "holder": self.holders["trash"], "placed": self.placed["trash"], "destination": "trash_bin"},
        ]

    def state_snapshot(self, agent_idx=0):
        return {
            "t": self._t,
            "positions": {self._label(i): self._env.robot_position(i).round(4).tolist() for i in range(2)},
            "holders": dict(self.holders),
            "placed": dict(self.placed),
            "score": self.episode_score(),
        }

    def render_ascii(self, agent_idx=0):
        return str(self.state_snapshot(agent_idx))

    def close(self):
        self._env.close()
