"""Reverse distances through a room's passable metatiles for the search heuristic."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .observation import Scene


def tiles(bank: bytes, width: int) -> np.ndarray:
    pages = min(width // 256, 15)
    data = np.frombuffer(bank, "u1", count=pages * 27 * 16).reshape(pages, 27, 16)
    return data.transpose(1, 0, 2).reshape(27, -1)


@dataclass(frozen=True, slots=True)
class Field:
    distance: np.ndarray

    @classmethod
    def build(cls, bank: bytes, room: np.ndarray, goal: tuple[int, int] | None) -> Field:
        # A platform can be crossed from below. Only full wall tiles block the field.
        threshold = np.frombuffer(bank, "u1", count=4, offset=0x1E98)
        open_cells = room < threshold[room >> 6]
        open_cells[-1] = False
        distance = np.full(room.shape, -1, np.int32)
        if goal:
            destinations = [goal]
        else:
            columns = np.flatnonzero(open_cells.any(axis=0))
            destinations = [(int(columns[-1]), y) for y in range(len(room))] if len(columns) else []
        queue = deque((x, y, 0) for x, y in destinations)
        height, width = room.shape
        while queue:
            x, y, depth = queue.popleft()
            if 0 <= x < width and 0 <= y < height and open_cells[y, x]:
                open_cells[y, x] = False
                distance[y, x] = depth
                for dx, dy in ((1, 0), (0, 1), (-1, 0), (0, -1)):
                    queue.append((x + dx, y + dy, depth + 1))
        return cls(distance)

    def at(self, scene: Scene) -> int:
        x, y = (scene.x + 8) // 16, (scene.y + 24) // 16
        if 0 <= y < self.distance.shape[0] and 0 <= x < self.distance.shape[1]:
            return int(self.distance[y, x])
        return -1
