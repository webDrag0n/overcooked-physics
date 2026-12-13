CELL_SIZE = 0.8


def grid_to_world(position, shape):
    x, y = position
    width, height = shape
    return ((x - (width - 1) / 2) * CELL_SIZE, ((height - 1) / 2 - y) * CELL_SIZE)
