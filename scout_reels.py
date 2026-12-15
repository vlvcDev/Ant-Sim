"""Scout fresh seeded Ant Arena matches without drawing or encoding video."""

import argparse
from dataclasses import asdict, dataclass
import json

from reel_layout import LAYOUTS
from reel_race import Race
from reel_timing import DEFAULT_DURATION, FPS, match_seconds


@dataclass(frozen=True)
class Candidate:
    seed: int
    layout: str
    rating: float
    lead_changes: int
    last_lead_change_s: float | None
    final_margin: int
    scoring_teams: int
    ore_delivered: int
    late_ore: int
    seconds_since_delivery: float
    final_scores: tuple


def scout(seed, layout, duration, *, race_factory=Race):
    """Use the same ticks as the render. Rankings don't use team identity."""
    frames = match_seconds(duration) * FPS
    race = race_factory(seed, layout)
    previous_changes = last_change = total = last_delivery = early_total = 0
    for tick in range(1, frames + 1):
        race.step()
        if race.lead_changes != previous_changes:
            last_change = tick
            previous_changes = race.lead_changes
        new_total = sum(race.scores)
        if new_total != total:
            last_delivery = tick
            total = new_total
        if tick == frames * 3 // 4:
            early_total = total

    scores = tuple(race.scores)
    margin = race.lead_margin()
    teams = sum(score > 0 for score in scores)
    late_ore = total - early_total
    silence = (frames - last_delivery) / FPS
    # Ignore early jostling unless the race stays close and active late.
    # Use ratios for closeness and a cap so a high scoring map doesn't dominate.
    closeness = max(0, 1 - margin / max(5, sorted(scores)[-1])) if teams >= 2 else 0
    rating = (
        28 * closeness + 5 * teams + min(18, 3 * race.lead_changes)
        + 16 * last_change / frames + min(16, late_ore * 1.3)
        - 2 * min(20, silence) - (24 if teams < 2 else 0)
    )
    return Candidate(seed, race.layout, round(rating, 2), race.lead_changes,
                     round(last_change / FPS, 2) if last_change else None, margin, teams,
                     total, late_ore, round(silence, 2), scores)


def rank_candidates(candidates, *, balance_layouts=False):
    ranked = sorted(candidates, key=lambda candidate: (-candidate.rating, candidate.seed))
    if not balance_layouts:
        return ranked
    within_layout = {}
    decorated = []
    for index, candidate in enumerate(ranked):
        slot = within_layout.get(candidate.layout, 0)
        decorated.append((slot, index, candidate))
        within_layout[candidate.layout] = slot + 1
    return [candidate for _, _, candidate in sorted(decorated)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=0, help="first seed to try")
    parser.add_argument("--count", type=int, default=30, help="number of consecutive seeds")
    parser.add_argument("--duration", type=int, default=DEFAULT_DURATION, help="total Reel seconds")
    parser.add_argument("--layout", choices=("auto", *LAYOUTS), default="auto")
    parser.add_argument("--top", type=int, default=14, help="maximum candidates in the output")
    parser.add_argument("--balance-layouts", action="store_true",
                        help="give every represented layout a slot before repeating")
    args = parser.parse_args()
    if args.count < 1 or args.top < 1:
        parser.error("--count and --top must be positive")
    try:
        match_seconds(args.duration)
    except ValueError as exc:
        parser.error(str(exc))
    candidates = [scout(seed, args.layout, args.duration)
                  for seed in range(args.start, args.start + args.count)]
    ranked = rank_candidates(candidates, balance_layouts=args.balance_layouts)
    print(json.dumps({"duration": args.duration, "screened": len(ranked),
                      "candidates": [asdict(c) for c in ranked[:args.top]]}, indent=2))


if __name__ == "__main__":
    main()
