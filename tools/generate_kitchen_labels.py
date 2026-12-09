from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "src" / "overcooked_physics" / "scenes" / "assets" / "labels"
BACKGROUND = "#142c3d"
COLORS = {
    "A": "#2389da",
    "B": "#f28e2b",
    "BEEF": "#c94c4c",
    "LETTUCE": "#42b883",
    "BREAD": "#e3ac3f",
    "COOK": "#8064c9",
    "SERVE": "#2aa198",
    "SCRAPS": "#65727d",
    "TRASH": "#65727d",
    "HANDOFF": "#e7c83d",
    "PLATE": "#e8edf0",
}


def font(size):
    candidates = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
    )
    for candidate in candidates:
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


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
    centered_text(draw, (24, 0, 512, 116), text, font(68))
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
    centered_text(draw, (0, 8, 1200, 56), "KITCHEN COLOR GUIDE", font(40))
    rows = (
        ("A", "B", "BEEF", "LETTUCE", "BREAD"),
        ("COOK", "SERVE", "SCRAPS", "HANDOFF", "PLATE"),
    )
    for row_index, entries in enumerate(rows):
        cell_width = 1200 / len(entries)
        for column, name in enumerate(entries):
            left = int(column * cell_width)
            right = int((column + 1) * cell_width)
            top = 66 + row_index * 126
            draw.rounded_rectangle(
                (left + 12, top + 18, left + 58, top + 64),
                radius=6,
                fill=COLORS[name],
            )
            text = "ROBOT A" if name == "A" else "ROBOT B" if name == "B" else name
            centered_text(draw, (left + 66, top, right - 6, top + 86), text, font(36))
    return image


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    labels = {
        "beef": "BEEF",
        "lettuce": "LETTUCE",
        "bread": "BREAD",
        "cook": "COOK",
        "serve": "SERVE",
        "scraps": "SCRAPS",
        "trash": "TRASH",
        "handover": "HANDOFF",
        "plate": "PLATE",
    }
    for filename, text in labels.items():
        station_label(text, COLORS[text]).save(OUTPUT / f"{filename}.png")
    for robot in ("A", "B"):
        robot_label(robot, COLORS[robot]).save(OUTPUT / f"robot_{robot}.png")
    legend().save(OUTPUT / "legend.png")
    print(f"Generated {len(labels) + 3} label textures in {OUTPUT}")


if __name__ == "__main__":
    main()
