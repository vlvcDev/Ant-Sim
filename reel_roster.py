"""Seeded palette and three-part names for an Ant Arena episode."""

from colorsys import rgb_to_hsv
from dataclasses import dataclass
from itertools import combinations
from random import Random

TEAM_COUNT = 4

# Bright, saturated choices remain readable against the dark blue cave.
PALETTE = (
    (255, 94, 110), (255, 142, 69), (252, 201, 74), (248, 237, 91),
    (184, 240, 75), (111, 238, 113), (83, 237, 177), (77, 232, 231),
    (61, 183, 255), (117, 157, 255), (174, 138, 255), (218, 132, 255),
    (252, 111, 225), (255, 146, 188),
)

# Historical-sounding given names and invented heraldic houses. Prefixes
# stay short so the scoreboard and pixel-art winner stamp can use them.
GIVEN_PREFIXES = (
    "Aldric", "Alaric", "Astrid", "Beren", "Bruna", "Cassia", "Cato", "Cerdic",
    "Eadric", "Godwin", "Hadrian", "Harald", "Isolde", "Ivar", "Leofric", "Maud",
    "Osric", "Rowan", "Sabina", "Selwyn", "Sigrid", "Thora", "Ulf", "Zenobia",
)
HOUSE_PREFIXES = ("Ash", "Briar", "Crow", "Dusk", "Flint", "Grey", "Iron", "Raven", "Thorn")
HOUSE_ENDINGS = tuple(("", ending) for ending in ("fell", "hold", "mere", "watch", "wick"))
FORMAL_ENDINGS = (
    ("", ""), (" ", "of Black Cairn"), (" ", "of Cinder Hall"), (" ", "of High Tarn"),
    (" ", "of Saltmarsh"), (" ", "of the Old Ford"), (" ", "of the Nine Barrows"),
    (" ", "of Dunmere"), (" ", "the Uncrowned"), (" ", "the Resolute"),
    (" ", "Foxglove"), (" ", "Stonehand"), (" ", "the Steadfast"), (" ", "III"),
)
WRY_ENDINGS = tuple((" ", ending) for ending in (
    "the Alleged", "the Brief", "the Dubious", "the Interim", "the Lesser",
    "the Overdue", "the Slightly Bold", "the Twice-Taxed", "the Unamused",
    "the Uninvited", "the Unready", "of No Fixed Realm", "of Questionable Claim",
))


@dataclass(frozen=True)
class Team:
    parts: tuple[str, str, str]
    color: tuple[int, int, int]
    wry: bool

    @property
    def name(self):
        return "".join(self.parts).rstrip()

    @property
    def callsign(self):
        return self.parts[0]


def hue_distance(a, b):
    difference = abs(rgb_to_hsv(*a)[0] - rgb_to_hsv(*b)[0])
    return min(difference, 1 - difference)


PALETTE_COMBOS = tuple(
    batch for batch in combinations(PALETTE, TEAM_COUNT)
    if all(hue_distance(a, b) >= 0.115 for a, b in combinations(batch, 2))
)


def make_roster(seed):
    # Preserve the original palette roll, even when the names are revised.
    palette_rng = Random(f"ant-arena/roster/v1/{seed}")
    colors = list(palette_rng.choice(PALETTE_COMBOS))
    palette_rng.shuffle(colors)
    rng = Random(f"ant-arena/names/v2/{seed}")
    wry_slots = set(rng.sample(range(TEAM_COUNT), rng.choice((1, 1, 2))))
    given = iter(rng.sample(GIVEN_PREFIXES, TEAM_COUNT))
    houses = iter(rng.sample(HOUSE_PREFIXES, TEAM_COUNT))
    formal_endings = iter(rng.sample(FORMAL_ENDINGS, TEAM_COUNT))
    house_endings = iter(rng.sample(HOUSE_ENDINGS, TEAM_COUNT))
    wry_endings = iter(rng.sample(WRY_ENDINGS, len(wry_slots)))
    roster = []
    for index, color in enumerate(colors):
        if index in wry_slots:
            prefix, ending = next(given), next(wry_endings)
        elif rng.randrange(4) == 0:
            prefix, ending = next(houses), next(house_endings)
        else:
            prefix, ending = next(given), next(formal_endings)
        roster.append(Team((prefix, *ending), color, index in wry_slots))
    return tuple(roster)


# Keep the prefix short for the HUD and bitmap winner stamp. The optional
# middle and ending are displayed together on the opening and result cards.
CAVE_PREFIXES = (
    "Kank", "Gorp", "Murg", "Brog", "Grunk", "Drok", "Krag", "Klonk",
    "Gronk", "Ronk", "Bunk", "Grom", "Bork", "Krunk", "Zonk", "Nurg",
    "Thok", "Bram", "Glorp", "Chonk", "Gak", "Ogg", "Bogg", "Drum",
)
CAVE_TAILS = (
    ("", "jaw"), ("", "rock"), ("", "muck"), ("", "bit"), ("", "grub"),
    (" ", "No Rock"), (" ", "Eat Dirt"), (" ", "Big Stick"), (" ", "Rock Good"),
)
MEME_ENDINGS = (
    (" ", "Oremaxxing"), (" ", "Aura Debt"), (" ", "Locked In"),
    (" ", "Got Nerfed"), ("", ".exe"), (" ", "Is Cooked"), (" ", "Has Lag"),
    (" ", "in 4K"), (" ", "Side Quest"), (" ", "Low Ping"), (" ", "Final Boss"),
    (" ", "No Thoughts"), (" ", "On Cooldown"), (" ", "Unbothered"),
    (" ", "Touch Grass"), (" ", "Needs Loot"), (" ", "Mic Muted"),
    (" ", "Two Rocks"), (" ", "Nonchalant"),
)


DEADPAN_NAMES = (
    ("John", " ", "Ant"), ("Jane", " ", "Ant"), ("Todd", " ", "Ant Jr."),
    ("Dave", " ", "From HR"), ("Janet", " ", "On Break"), ("Gary", "", ""),
    ("Doug", " ", "the Intern"), ("Pam", " ", "From Payroll"),
    ("Linda", " ", "Off Duty"), ("Keith", " ", "the Temp"),
    ("Ned", " ", "Next Door"), ("Pat", " ", "With a Clipboard"),
    ("Bev", " ", "Out of Office"), ("Frank", " ", "From Sales"),
    ("Sam", " ", "the Other Ant"), ("Deb", " ", "With the Keys"),
    ("Bob", " ", "Night Shift"), ("Gus", " ", "Clocked Out"),
    ("Glen", " ", "From IT"), ("Irene", " ", "In a Meeting"),
    ("Clive", " ", "Pending Approval"), ("Jeff", " ", "the Backup"),
    ("Diane", " ", "Per My Email"), ("Norm", " ", "From Compliance"),
    ("Earl", " ", "Regular Ant"), ("Carol", " ", "Home by Five"),
    ("Bill", " ", "the Landlord"), ("Terry", " ", "On Retainer"),
    ("Ralph", " ", "Here to Help"), ("Susan", " ", "From Legal"),
    ("Ed", " ", "Under Review"), ("Wanda", " ", "the Manager"),
    ("Rita", " ", "On Hold"), ("Marty", " ", "At the Desk"),
    ("Hank", " ", "Who Asked"), ("Paul", " ", "Carpool"),
    ("Efren", "", ""),
)

ODDBALL_NAMES = (
    ("Toaster", "", ""), ("Waffle", " ", "on Break"), ("Brick", " ", "Esq."),
    ("Crouton", " ", "the Third"), ("Mop", " ", "With a Plan"),
    ("Pocket", " ", "Lint"), ("Coupon", " ", "Expired"), ("Puddle", "", ""),
    ("Spork", " ", "Jr."), ("Pebble", " ", "the Auditor"),
    ("Bucket", " ", "Ant"), ("Napkin", " ", "From Home"),
    ("Tongs", " ", "the Elder"), ("Sock", " ", "Lost & Found"),
    ("Packet", " ", "of Salt"), ("Tater", " ", "Tot"),
    ("Stapler", "", ""), ("Receipt", " ", "No Returns"),
    ("Gravel", " ", "With Benefits"), ("Spatula", " ", "Esq."),
    ("Pickle", " ", "At Large"), ("Pencil", " ", "No. 2"),
    ("Biscuit", " ", "the Witness"), ("Coaster", "", ""),
    ("Lint", " ", "of Record"), ("Spoon", " ", "the Spare"),
    ("Sponge", " ", "on Loan"), ("Pebbles", " ", "Pending"),
    ("Helmet", " ", "the Brains"), ("Crumb", " ", "With a Permit"),
    ("Pylon", " ", "Do Not Move"), ("Tin", " ", "of Beans"),
)


def _siege_name_cards(seed):
    """Choose the name families and their optional endings."""
    rng = Random(f"ant-arena/ore-siege/names/v3/{seed}")
    used = set()
    # Expand the deadpan pool without reshuffling all old replay names.
    efren_rng = Random(f"ant-arena/ore-siege/efren/v1/{seed}")

    def pick(options):
        choices = [parts for parts in options if parts[0] not in used]
        if options is DEADPAN_NAMES and "Efren" not in used:
            original = [parts for parts in choices if parts[0] != "Efren"]
            parts = rng.choice(original)
            if efren_rng.randrange(len(choices)) == 0:
                parts = ("Efren", "", "")
        else:
            parts = rng.choice(choices)
        used.add(parts[0])
        return parts

    def cave():
        middle, postfix = rng.choice((("", ""), *CAVE_TAILS))
        return pick(tuple((prefix, middle, postfix) for prefix in CAVE_PREFIXES))

    def meme():
        middle, postfix = rng.choice(MEME_ENDINGS)
        prefixes = (*CAVE_PREFIXES, *(p for p, _, _ in ODDBALL_NAMES))
        return pick(tuple((prefix, middle, postfix) for prefix in prefixes))

    # Anchor the roster with one of each new style. Most rosters give a
    # third slot to those styles, but always leave a seat for a classic.
    names = [(pick(DEADPAN_NAMES), True), (pick(ODDBALL_NAMES), True)]
    if rng.randrange(2):
        classic, other = (cave, False), (meme, True)
    else:
        classic, other = (meme, True), (cave, False)
    make, wry = classic
    names.append((make(), wry))
    if rng.random() < .70:
        names.append((pick(rng.choice((DEADPAN_NAMES, ODDBALL_NAMES))), True))
    else:
        make, wry = other
        names.append((make(), wry))
    rng.shuffle(names)
    return names


def siege_names(seed, teams):
    """Use short names by default without changing the callsigns or colors."""
    names = _siege_name_cards(seed)
    # Keep the length roll separate so changing it won't reshuffle the roster.
    rng = Random(f"ant-arena/ore-siege/name-length/v1/{seed}")
    long_names = [i for i, (parts, _) in enumerate(names)
                  if len("".join(parts).split()) > 1]
    featured = rng.choice(long_names) if long_names and rng.randrange(2) == 0 else None
    for i in long_names:
        if i != featured:
            (prefix, _, _), wry = names[i]
            names[i] = ((prefix, "", ""), wry)
    return tuple(Team(parts, team.color, wry)
                 for team, (parts, wry) in zip(teams, names, strict=True))
