"""Subtle mirrored ant silhouettes, drawn in pool-local screen coordinates."""

from functools import lru_cache

import pygame


@lru_cache(maxsize=512)
def _mirror(sprite):
    """Prepare one reflection per immutable, cached ant sprite."""
    box = sprite.get_bounding_rect(min_alpha=8)
    if not box.width or not box.height:
        return None, 0
    width = max(1, round(box.width * 0.90))
    height = max(2, round(box.height * 0.58))
    result = pygame.transform.scale(
        pygame.transform.flip(sprite.subsurface(box), False, True), (width, height)
    )
    result.fill((150, 184, 203, 255), special_flags=pygame.BLEND_RGBA_MULT)
    for row in range(height):
        strength = round(94 * (1 - row / height) ** 1.35)
        result.fill(
            (255, 255, 255, strength),
            (0, row, width, 1),
            special_flags=pygame.BLEND_RGBA_MULT,
        )
    anchor = round((sprite.get_width() / 2 - box.x) * width / box.width)
    return result, anchor


def draw_reflection(destination, sprite, x, y):
    """Blit below the ant center; callers clip the composite to visible water."""
    reflection, anchor = _mirror(sprite)
    if reflection is not None:
        destination.blit(reflection, (round(x) - anchor, round(y) + 2))
