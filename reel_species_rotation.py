"""A single species slot shared by live simulation, preplay and reel scouting."""
from reel_fire_trio import opening_tick as fire_opening
from reel_acid_volley import opening_tick as acid_opening


def species_rotation(seed,fire=None,acid=None,*,hybrid=True,other_species=False,
                     fire_force=False,acid_force=False):
    """Resolve defaults without perturbing gameplay RNG or preview overrides.

    Fire's previously deployed seed roll is kept intact. Acid gets its own
    roll whenever fire does not qualify; explicit showcases reserve the slot.
    """
    fire_requested=bool(fire or fire_force)
    acid_requested=bool(acid or acid_force)
    if not hybrid or other_species or fire_requested or acid_requested:
        return fire_requested,acid_requested
    fire_allowed=fire is not False
    acid_allowed=acid is not False
    if fire_allowed and fire_opening(seed,True) is not None:
        return True,False
    if acid_allowed and acid_opening(seed,True) is not None:
        return False,True
    return False,False
