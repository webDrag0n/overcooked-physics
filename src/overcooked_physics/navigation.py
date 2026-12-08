import heapq
import math

import numpy as np


class GridNavigator:
    def __init__(self, obstacles, bounds=(-4.0, 4.0), resolution=0.2, clearance=0.32):
        self.bounds = bounds
        self.resolution = resolution
        self.clearance = clearance
        self.obstacles = [tuple(value) for value in obstacles]
        low, high = bounds
        count = int(round((high - low) / resolution)) + 1
        self.low = low
        self.count = count
        self.blocked = set()
        for center_x, center_y, half_x, half_y in self.obstacles:
            for ix in range(count):
                x = low + ix * resolution
                for iy in range(count):
                    y = low + iy * resolution
                    if abs(x - center_x) <= half_x + clearance and abs(y - center_y) <= half_y + clearance:
                        self.blocked.add((ix, iy))

    def to_grid(self, point):
        return (
            int(round((point[0] - self.low) / self.resolution)),
            int(round((point[1] - self.low) / self.resolution)),
        )

    def to_point(self, node):
        return np.array([self.low + node[0] * self.resolution, self.low + node[1] * self.resolution])

    def nearest_free(self, node):
        if node not in self.blocked and 0 <= node[0] < self.count and 0 <= node[1] < self.count:
            return node
        candidates = []
        for x in range(self.count):
            for y in range(self.count):
                if (x, y) not in self.blocked:
                    candidates.append((x, y))
        return min(candidates, key=lambda other: abs(other[0] - node[0]) + abs(other[1] - node[1]))

    def plan(self, start, goal):
        start_node = self.nearest_free(self.to_grid(start))
        goal_node = self.nearest_free(self.to_grid(goal))
        frontier = [(0.0, start_node)]
        costs = {start_node: 0.0}
        parents = {start_node: None}
        while frontier:
            cost, node = heapq.heappop(frontier)
            if node == goal_node:
                break
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                neighbor = (node[0] + dx, node[1] + dy)
                if neighbor in self.blocked or not (0 <= neighbor[0] < self.count and 0 <= neighbor[1] < self.count):
                    continue
                if dx and dy and ((node[0] + dx, node[1]) in self.blocked or (node[0], node[1] + dy) in self.blocked):
                    continue
                new_cost = cost + math.sqrt(dx * dx + dy * dy)
                if new_cost < costs.get(neighbor, float("inf")):
                    costs[neighbor] = new_cost
                    parents[neighbor] = node
                    heuristic = math.dist(neighbor, goal_node)
                    heapq.heappush(frontier, (new_cost + heuristic, neighbor))
        if goal_node not in parents:
            raise ValueError(f"No collision-free path from {start} to {goal}")
        nodes = []
        node = goal_node
        while node is not None:
            nodes.append(node)
            node = parents[node]
        points = [self.to_point(node) for node in reversed(nodes)]
        return self.simplify(points)

    def line_free(self, start, end):
        distance = float(np.linalg.norm(end - start))
        steps = max(1, int(math.ceil(distance / (self.resolution / 2))))
        for index in range(steps + 1):
            point = start + (end - start) * (index / steps)
            if self.to_grid(point) in self.blocked:
                return False
        return True

    def simplify(self, points):
        if len(points) <= 2:
            return points
        simplified = [points[0]]
        index = 0
        while index < len(points) - 1:
            next_index = len(points) - 1
            while next_index > index + 1 and not self.line_free(points[index], points[next_index]):
                next_index -= 1
            simplified.append(points[next_index])
            index = next_index
        return simplified
