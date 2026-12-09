import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

from overcooked_physics import KitchenPolicy, OvercookedPhysicsEnv


def main():
    parser = argparse.ArgumentParser(description="Render Overcooked-Physics milestones")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--randomize", action="store_true")
    parser.add_argument("--output-dir", default="results/overcooked_physics/renders")
    parser.add_argument("--allow-overwrite", action="store_true")
    args = parser.parse_args()

    output = Path(args.output_dir)
    result_path = output / "result.json"
    if result_path.exists() and not args.allow_overwrite:
        raise FileExistsError(f"{result_path} exists; use --allow-overwrite or another --output-dir")
    output.mkdir(parents=True, exist_ok=True)

    env = OvercookedPhysicsEnv(seed=args.seed, randomize=args.randomize, render=True)
    policy = KitchenPolicy()
    observation = env.reset()
    captures = []

    def capture(name, title):
        paths = {}
        for camera in ("overview", "side"):
            path = output / f"{name}_{camera}.png"
            Image.fromarray(env.render(camera)).save(path)
            paths[camera] = str(path)
        captures.append({"name": name, "title": title, "paths": paths, "state": env.state_snapshot()})

    capture("01_initial", "Kitchen and ingredients")
    pending = {i: None for i in range(env.num_agents)}
    while not env.connector.is_done():
        for i in range(env.num_agents):
            if pending[i] is None:
                pending[i] = policy.action(i, observation[i])
        observation, score, done, info = env.step(pending)
        for i, result in info["ground_results"].items():
            if result.done:
                pending[i] = None
        c = env.connector
        if c.holders["payload"] == "A" and not any(x["name"] == "02_beef" for x in captures):
            capture("02_beef", "A picks up beef")
        if c.cfg.get("plate_required", False):
            if {"lettuce", "bread"}.issubset(c.assembly_contents) and not any(x["name"] == "03_ingredients" for x in captures):
                capture("03_ingredients", "Lettuce and bread on counter, not in pot")
            if c.holders["payload"] == "B" and not any(x["name"] == "04_handoff" for x in captures):
                capture("04_handoff", "A hands beef to B")
            if c.cooking and c.cook_steps >= c.cook_duration * 0.45 and not any(x["name"] == "05_cooking" for x in captures):
                capture("05_cooking", "Pot cooks only the beef patty")
            if c.pot_patty and not any(x["name"] == "06_cooked" for x in captures):
                capture("06_cooked", "Beef patty is cooked")
            if c.holders["plate"] == "B" and not c.assembled and not any(x["name"] == "07_plate" for x in captures):
                capture("07_plate", "B picks up a plate")
            if c.assembled and c.holders["burger"] == "B" and not any(x["name"] == "08_assembled" for x in captures):
                capture("08_assembled", "Cooked patty + lettuce + bread on plate")
            if c.served and not any(x["name"] == "09_served" for x in captures):
                capture("09_served", "Burger is served on a plate")
            if c.is_success() and not any(x["name"] == "10_complete" for x in captures):
                capture("10_complete", "Burger served and trash cleared")
        elif c.cfg.get("recipe_mode", "pot_recipe") == "beef_burger":
            if all(c.holders[name] == "B" for name in ("lettuce", "bread")) and not any(x["name"] == "03_ingredients" for x in captures):
                capture("03_ingredients", "Lettuce and bread stay out of pot")
            if c.holders["payload"] == "B" and not any(x["name"] == "04_handoff" for x in captures):
                capture("04_handoff", "A hands beef to B")
            if c.cooking and c.cook_steps >= c.cook_duration * 0.45 and not any(x["name"] == "05_cooking" for x in captures):
                capture("05_cooking", "Pot cooks only the beef patty")
            if c.pot_patty and not any(x["name"] == "06_cooked" for x in captures):
                capture("06_cooked", "Beef patty is cooked")
            if c.assembled and c.holders["burger"] == "B" and not any(x["name"] == "07_assembled" for x in captures):
                capture("07_assembled", "Cooked patty + lettuce + bread")
            if c.served and not any(x["name"] == "08_served" for x in captures):
                capture("08_served", "Burger is assembled and served")
            if c.is_success() and not any(x["name"] == "09_complete" for x in captures):
                capture("09_complete", "Burger served and trash cleared")
        elif c.cfg.get("cooking_enabled", False):
            if len(c.pot_contents) >= 2 and not any(x["name"] == "03_ingredients" for x in captures):
                capture("03_ingredients", "Ingredients go into the pot")
            if c.holders["payload"] == "B" and not any(x["name"] == "04_handoff" for x in captures):
                capture("04_handoff", "A hands beef to B")
            if c.cooking and c.cook_steps >= c.cook_duration * 0.45 and not any(x["name"] == "05_cooking" for x in captures):
                capture("05_cooking", "Pot cooks the ingredients")
            if c.pot_burger and not any(x["name"] == "06_cooked" for x in captures):
                capture("06_cooked", "Cooked burger is ready")
            if c.served and not any(x["name"] == "07_served" for x in captures):
                capture("07_served", "B serves the burger")
            if c.is_success() and not any(x["name"] == "08_complete" for x in captures):
                capture("08_complete", "Burger served and trash cleared")
        else:
            if all(c.holders[name] == "B" for name in ("lettuce", "bread")) and not any(x["name"] == "03_ingredients" for x in captures):
                capture("03_ingredients", "B collects lettuce and bread")
            if c.holders["payload"] == "B" and not any(x["name"] == "04_handoff" for x in captures):
                capture("04_handoff", "A hands beef to B")
            if c.assembled and not any(x["name"] == "05_assembled" for x in captures):
                capture("05_assembled", "B assembles the burger")
            if c.served and not any(x["name"] == "06_served" for x in captures):
                capture("06_served", "B serves the burger")
            if c.is_success() and not any(x["name"] == "07_complete" for x in captures):
                capture("07_complete", "Burger served and trash cleared")
        if done:
            break

    if not env.connector.is_success():
        raise RuntimeError(f"Kitchen demo did not complete: {env.state_snapshot()}")
    result = {"success": True, "score": score, "steps": env.connector.timestep,
              "orders": env.orders_snapshot(), "captures": captures}
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    sheet = Image.new("RGB", (800, ((len(captures) + 1) // 2) * 340), "white")
    draw = ImageDraw.Draw(sheet)
    for index, capture_info in enumerate(captures):
        x = (index % 2) * 400
        y = (index // 2) * 340
        image = Image.open(capture_info["paths"]["overview"]).convert("RGB").resize((400, 300))
        sheet.paste(image, (x, y))
        draw.rectangle((x, y + 300, x + 400, y + 340), fill=(18, 43, 60))
        draw.text((x + 12, y + 311), capture_info["title"], fill="white")
    sheet.save(output / "contact_sheet.png")
    print(json.dumps({"success": True, "steps": env.connector.timestep, "images": len(captures) * 2 + 1,
                      "contact_sheet": str((output / "contact_sheet.png").resolve())}, indent=2))
    env.close()


if __name__ == "__main__":
    main()
