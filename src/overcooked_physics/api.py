from pathlib import Path

from overcooked_ai_py.mdp.actions import Action

from overcooked_physics.official import OfficialOvercookedEnv, joint_action
from overcooked_physics.physics import MujocoKitchen


class OvercookedPhysicsEnv(OfficialOvercookedEnv):
    def __init__(
        self,
        layout_name="cramped_room",
        horizon=400,
        mdp_params=None,
        scene_file=None,
        render=False,
        render_width=960,
        render_height=720,
        frame_every=30,
        speed=1.2,
        min_physics_steps_per_action=30,
        max_physics_steps_per_action=900,
    ):
        super().__init__(layout_name, horizon, mdp_params)
        if self.num_agents != 2:
            raise ValueError("OvercookedPhysicsEnv requires a two-player official layout")
        if scene_file is None:
            scene_file = Path(__file__).resolve().parent / "scenes" / f"official_{layout_name}.xml"
        self._physics = MujocoKitchen(
            scene_file,
            self.mdp,
            render=render,
            render_width=render_width,
            render_height=render_height,
            speed=speed,
        )
        self.config.update(
            {
                "scene_file": str(Path(scene_file).resolve()),
                "render": render,
                "render_width": render_width,
                "render_height": render_height,
                "frame_every": frame_every,
                "speed": speed,
                "min_physics_steps_per_action": min_physics_steps_per_action,
                "max_physics_steps_per_action": max_physics_steps_per_action,
            }
        )
        if not 1 <= min_physics_steps_per_action <= max_physics_steps_per_action:
            raise ValueError("Physics step limits must satisfy 1 <= min <= max")
        if frame_every <= 0:
            raise ValueError("frame_every must be positive")
        self.physics_steps = 0
        self.physical_failures = []
        self.frames = [] if render else None
        self._physics.reset(self.state)
        if self.frames is not None:
            self.frames.append(self.render("overview"))

    def reset(self):
        super().reset()
        self.physics_steps = 0
        self.physical_failures = []
        self._physics.reset(self.state)
        if self.frames is not None:
            self.frames = [self.render("overview")]
        return self.observation()

    def observation(self):
        observations = super().observation()
        held = self._physics.items.held_items()
        for agent in observations:
            observations[agent]["physics_position"] = self._physics.robot_position(agent)
            observations[agent]["physical_held"] = held[str(agent)]
            observations[agent]["physical_lost_items"] = len(self._physics.items.lost)
            observations[agent]["physical_failure"] = bool(self.physical_failures)
        return observations

    def _record_drops(self, events):
        for event in sorted(
            events, key=lambda item: item["key"][2] if item["key"][0] == "pot_ingredient" else -1, reverse=True
        ):
            key = event["key"]
            if key[0] == "held":
                player = self.state.players[key[1]]
                if player.has_object():
                    player.remove_object()
            elif key[0] in ("counter", "pot_soup"):
                if self.state.has_object(key[1]):
                    self.state.remove_object(key[1])
            elif key[0] == "pot_ingredient":
                soup = self.state.objects.get(key[1])
                if soup is not None and key[2] < len(soup._ingredients):
                    del soup._ingredients[key[2]]
                    if not soup._ingredients:
                        self.state.remove_object(key[1])
            event["mdp_step"] = self.timestep
            event["physics_step"] = self.physics_steps
        self.physical_failures.extend(events)

    def is_success(self):
        return super().is_success() and not self.physical_failures

    def is_done(self):
        return bool(self.physical_failures) or super().is_done()

    def step(self, actions, on_physics_step=None):
        if self.physical_failures:
            raise RuntimeError("Cannot continue an episode after physical item loss")
        actions = joint_action(actions, self.num_agents)
        previous_observation = self.observation()
        _, _, official_done, info = super().step(actions)
        self._physics.sync_state(self.state)
        action_physics_steps = 0
        observation = previous_observation
        for tick in range(self.config["max_physics_steps_per_action"]):
            before_tick = observation
            self._physics.drive(self.state)
            self._physics.step()
            self.physics_steps += 1
            action_physics_steps += 1
            drops = self._physics.check_drops()
            if drops:
                self._record_drops(drops)
            done = self.is_done()
            observation = self.observation()
            settled = not drops and self._physics.at_targets(self.state)
            action_done = done and (bool(drops) or settled or tick + 1 == self.config["max_physics_steps_per_action"])
            if self.frames is not None and self.physics_steps % self.config["frame_every"] == 0:
                self.frames.append(self.render("overview"))
            if on_physics_step is not None:
                on_physics_step(
                    {
                        "observation": before_tick,
                        "next_observation": observation,
                        "reward": info["reward"] if tick == 0 else 0,
                        "shaped_reward": info["shaped_reward"] if tick == 0 else 0,
                        "score": self.episode_score(),
                        "score_breakdown": self.score_breakdown(),
                        "official_info": info["official_info"] if tick == 0 else None,
                        "orders": self.orders_snapshot(),
                        "state": self.state_snapshot(),
                        "done": action_done,
                        "environment_done": action_done,
                        "terminated": bool(self.physical_failures),
                        "truncated": official_done and not self.physical_failures,
                        "physical_failures": self.physical_failures,
                        "physics": self.physics_snapshot(),
                    }
                )
            if drops or (tick + 1 >= self.config["min_physics_steps_per_action"] and settled):
                break
        info["state"] = self.state_snapshot()
        info["physics_steps"] = action_physics_steps
        info["terminated"] = bool(self.physical_failures)
        info["truncated"] = official_done and not self.physical_failures
        info["physical_failures"] = self.physical_failures
        return observation, self.episode_score(), self.is_done(), info

    def physics_snapshot(self):
        data = self._physics.data
        return {"qpos": data.qpos.copy(), "qvel": data.qvel.copy(), "ctrl": data.ctrl.copy()}

    def state_snapshot(self):
        state = super().state_snapshot()
        state.update(
            {
                "grid_positions": state["positions"],
                "positions": {
                    str(agent): self._physics.robot_position(agent).round(6).tolist()
                    for agent in range(self.num_agents)
                },
                "physics_step": self.physics_steps,
                "simulation_time_s": self.physics_steps * float(self._physics.model.opt.timestep),
                "tracking_error_m": {
                    str(agent): float(error) for agent, error in enumerate(self._physics.tracking_errors(self.state))
                },
                "physical_items": self._physics.items.snapshot(),
                "physical_failure": bool(self.physical_failures),
            }
        )
        return state

    def render(self, camera="overview"):
        return self._physics.render(camera)

    def close(self):
        self._physics.close()


__all__ = ["Action", "OfficialOvercookedEnv", "OvercookedPhysicsEnv"]
