"""CPU pheromone diffusion shared by desktop and Reel modes."""

import numpy as np
from numba import njit


@njit
def diffuse_pheromones_cpu(pheromone_map, diffusion_rate=0.02):
    height, width = pheromone_map.shape
    new_map = pheromone_map.copy()

    for y in range(height):
        for x in range(width):
            pheromone = pheromone_map[y, x]
            diffused_amount = pheromone * diffusion_rate
            if diffused_amount > 0:
                shared_amount = diffused_amount / 16  # Distribute to 8 neighbors
                new_map[y, x] -= diffused_amount
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if dx != 0 or dy != 0:
                            nx = x + dx
                            ny = y + dy
                            if 0 <= nx < width and 0 <= ny < height:
                                new_map[ny, nx] += shared_amount
    return new_map
