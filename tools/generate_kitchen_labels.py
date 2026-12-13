from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "src" / "overcooked_physics" / "scenes" / "assets" / "labels"
BACKGROUND = "#142c3d"
COLORS = {
    "A": "#2389da",
    "B": "#f28e2b",
    "ONION": "#d99632",
    "TOMATO": "#d94b3d",
    "POT": "#8064c9",
    "SERVE": "#2aa198",
    "DISH": "#e8edf0",
    "COUNTER": "#a47c51",
}


def font(size):
    path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    return ImageFont.truetype(path, size) if Path(path).is_file() else ImageFont.load_default()


def centered_text(draw, box, text, text_font, fill="white"):
    left, top, right, bottom = draw.textbbox((0, 0), text, font=text_font)
    x = box[0] + (box[2] - box[0] - (right - left)) / 2
    y = box[1] + (box[3] - box[1] - (bottom - top)) / 2 - top
    draw.text((x, y), text, font=text_font, fill=fill)


def station_label(text, color):
    image = Image.new("RGB", (512, 128), BACKGROUND)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 18, 128), fill=color)
    draw.rectangle((0, 116, 512, 128), fill=color)
    centered_text(draw, (24, 0, 512, 116), text, font(62))
    return image


def robot_label(text, color):
    image = Image.new("RGB", (256, 256), color)
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((10, 10, 246, 246), radius=28, outline="white", width=8)
    centered_text(draw, (0, 0, 256, 256), text, font(156))
    return image


def legend():
    image = Image.new("RGB", (1200, 320), BACKGROUND)
    draw = ImageDraw.Draw(image)
    centered_text(draw, (0, 8, 1200, 56), "OFFICIAL OVERCOOKED", font(40))
    rows = (("A", "B", "ONION", "TOMATO"), ("POT", "SERVE", "DISH", "COUNTER"))
    for row_index, entries in enumerate(rows):
        for column, name in enumerate(entries):
            left, right = column * 300, (column + 1) * 300
            top = 66 + row_index * 126
            draw.rounded_rectangle((left + 12, top + 18, left + 58, top + 64), radius=6, fill=COLORS[name])
            centered_text(
                draw, (left + 66, top, right - 6, top + 86), "ROBOT " + name if name in ("A", "B") else name, font(30)
            )
    return image


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name in ("onion", "tomato", "pot", "serve", "dish", "counter"):
        station_label(name.upper(), COLORS[name.upper()]).save(OUTPUT / f"{name}.png")
    for robot in ("A", "B"):
        robot_label(robot, COLORS[robot]).save(OUTPUT / f"robot_{robot}.png")
    legend().save(OUTPUT / "legend.png")
    print(f"Generated 9 official-kitchen label textures in {OUTPUT}")


if __name__ == "__main__":
    main()
