"""Stable name-keyed cosmetic headwear choices, independent of rendering."""
from hashlib import blake2s
from unicodedata import normalize

HATS = ("cowboy", "top-hat", "wizard", "crown", "hard-hat", "pirate", "beanie", "propeller",
        "viking", "chef", "baseball", "jester", "mushroom", "graduate", "traffic-cone", "frog")


def colony_hat(name):
    name = " ".join(normalize("NFKC", name).casefold().split())
    if name == "efren":
        return "jester"
    return HATS[blake2s(name.encode("utf8"), person=b"AntHatV1",
                         digest_size=1).digest()[0] % len(HATS)]


def colony_wears_hat(name):
    """Three quarters of names get headwear; independent of style and dye."""
    name = " ".join(normalize("NFKC", name).casefold().split())
    if name == "efren":
        return True
    return blake2s(name.encode("utf8"), person=b"HatWear1",digest_size=1).digest()[0] % 4 != 0


def colony_hat_variant(name):
    name = " ".join(normalize("NFKC", name).casefold().split())
    roll = blake2s(name.encode("utf8"), person=b"HatDyeV1", digest_size=2).digest()
    return int.from_bytes(roll,"big") % 3
