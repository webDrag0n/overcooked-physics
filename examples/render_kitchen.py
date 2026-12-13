import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

from overcooked_physics import KitchenPolicy, OvercookedPhysicsEnv
from overcooked_physics.benchmark import save_rendered_episode


def main():
    parser = argparse.ArgumentParser(description="Render the official soup task through its first delivery")
    parser.add_argument("--layout", default="cramped_room")
    parser.add_argument("--output-dir", default="results/official_renders")
    parser.add_argument("--allow-overwrite", action="store_true")
    args = parser.parse_args()
    output = Path(args.output_dir)
    if (output / "renders.json").exists() and not args.allow_overwrite:
        raise FileExistsError(f"{output} already contains renders; use --allow-overwrite")
    output.mkdir(parents=True, exist_ok=True)
    env = OvercookedPhysicsEnv(layout_name=args.layout, render=True, frame_every=1000000)
    policy = KitchenPolicy()
    policy.bind(env.mdp)
    observation = env.reset()
    captures = []

    def capture(key, title):
        if any(item["key"] == key for item in captures):
            return
        title = f"{len(captures) + 1}. {title.partition('. ')[2]}"
        name = f"{len(captures) + 1:02d}_{key}"
        paths = {}
        for camera in ("overview", "side"):
            path = output / f"{name}_{camera}.png"
            Image.fromarray(env.render(camera)).save(path)
            paths[camera] = str(path)
        captures.append({"key": key, "title": title, "paths": paths, "state": env.state_snapshot()})

    capture("initial", "1. Official layout and ingredient dispensers")
    while not env.is_done() and not env.is_success():
        actions = policy.joint_action(observation)
        observation, _, _, _ = env.step(actions)
        env.frames.append(env.render("overview"))
        stats = env.official.game_stats
        soups = [obj for obj in env.state.objects.values() if obj.name == "soup"]
        if any(stats["onion_pickup"]):
            capture("onion", "2. Pick up one onion (empty hands required)")
        if any(stats["potting_onion"]):
            capture("potting", "3. Place an onion into the pot")
        if any(soup.is_full for soup in soups):
            capture("full", "4. Three onions in the pot")
        if any(soup.is_cooking for soup in soups):
            capture("cooking", "5. Empty-hand INTERACT starts cooking")
        if any(soup.is_cooking and soup._cooking_tick >= 10 for soup in soups):
            capture("halfway", "6. Ten of twenty official MDP steps")
        if any(soup.is_ready for soup in soups):
            capture("ready", "7. Soup is ready after 20 MDP steps")
        if any(stats["dish_pickup"]):
            capture("dish", "8. Pick up a dish")
        if any(stats["soup_pickup"]):
            capture("soup", "9. INTERACT transfers cooked soup to the dish")
        if env.is_success():
            capture("delivery", "10. Deliver soup: official sparse reward +20")
    if not env.is_success():
        raise RuntimeError(f"No soup was delivered: {env.state_snapshot()}")

    sheet = Image.new("RGB", (960, ((len(captures) + 1) // 2) * 400), "white")
    draw = ImageDraw.Draw(sheet)
    for index, item in enumerate(captures):
        x, y = (index % 2) * 480, (index // 2) * 400
        image = Image.open(item["paths"]["overview"]).convert("RGB").resize((480, 360))
        sheet.paste(image, (x, y))
        draw.rectangle((x, y + 360, x + 480, y + 400), fill=(18, 43, 60))
        draw.text((x + 10, y + 373), item["title"], fill="white")
    sheet.save(output / "task_stages.png")
    Image.open(captures[0]["paths"]["overview"]).save(output / "kitchen_overview.png")
    Image.open(captures[0]["paths"]["side"]).save(output / "kitchen_side.png")
    ready = next(item for item in captures if item["key"] == "ready")
    Image.open(ready["paths"]["side"]).save(output / "cooking_pot.png")
    save_rendered_episode(env, output)
    (output / "renders.json").write_text(
        json.dumps(
            {
                "render_only": True,
                "layout": args.layout,
                "deliveries": env.delivery_count(),
                "score": env.episode_score(),
                "mdp_steps": env.timestep,
                "horizon": env.horizon,
                "captures": captures,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "deliveries": env.delivery_count(),
                "score": env.episode_score(),
                "mdp_steps": env.timestep,
                "task_stages": str((output / "task_stages.png").resolve()),
            },
            indent=2,
        )
    )
    env.close()


if __name__ == "__main__":
    main()
