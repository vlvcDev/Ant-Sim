"""Shared Reel pacing for simulation, encoding, and seed selection."""

FPS = 30
INTRO = 3
REVEAL = 4
DEFAULT_DURATION = 30
MIN_DURATION = 15
MAX_DURATION = 120


def match_seconds(duration):
    if not MIN_DURATION <= duration <= MAX_DURATION:
        raise ValueError(f"Duration must be {MIN_DURATION}–{MAX_DURATION} seconds.")
    return duration - INTRO - REVEAL
