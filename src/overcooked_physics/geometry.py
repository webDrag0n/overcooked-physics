CELL_SIZE = 0.8
# Keep each 70 mm wide stove control inside the counter during aisle turns.
STOVE_KEY_RADIUS = 0.348
STOVE_KEY_HEIGHT = 0.697
STOVE_DISPLAY_Y = 0.274


def grid_to_world(position, shape):
    x, y = position
    width, height = shape
    return ((x - (width - 1) / 2) * CELL_SIZE, ((height - 1) / 2 - y) * CELL_SIZE)
