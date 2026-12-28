"""Placed Great Works from setup/main/00_great_works.txt."""
from dataclasses import replace

from capital_profiles import capital
from cultural_styles import STYLES

CAPITAL_WONDERS = {
    2478: ("Great Zanisite Library", "library", None),
    2720: ("Temple of the Unconquered Zani", "nazani_temple", (135, -73)),
    3735: ("Djeba Temple", "rock_temple", (-166, 123)),
    3883: ("Gerrbaen", "primary", None),
    4662: ("Mausoleum of Jaoz", "primary", None),
    4588: ("Temple to Jarenam the Great", "temple", (-193, 139)),
    4673: ("Sanctuary of the First Spore", "spore", (185, -58)),
}

# Territory, city, monument, architectural family, layout, terrain, and monument plan.
WONDERS = (
    (2805, "Tariku", "Tariku Pyramids", "adobe", "grid", "flood_plain", "pyramids"),
    (2155, "Yeadida", "Zewggad Acropolis", "shellstone", "diamond", "fields", "acropolis"),
    (1889, "Tharros", "Gozon's Mound", "nurago", "winding", "fields", "mound"),
    (2306, "Emeona", "Lighthouse of Emeona", "arteonian", "grid", "harbor", "lighthouse"),
    (3988, "Veddabi", "Veddtunn", "dwarven", "terraces", "orchards", "runehall"),
    (1849, "Cuwa", "Stellaric Guildhouses", "forest_elven", "winding", "harbor", "guildhouses"),
    (2548, "Mazos", "Naval Academy of Mazos", "shellstone", "fan", "harbor", "naval_school"),
    (1977, "Ddemedoch", "Theater of Emildar", "forest_elven", "radial", "alpine", "theater"),
    (5896, "Tuar-Antlada", "Shrine of Na'athran", "high_elven", "diamond", "deep_groves", "aerie"),
    (2509, "Naoned", "Citadel of the Jodok", "dwarven", "angled", "fields", "pass_keep"),
    (662, "Saousvad'E", "Sanctuary of Atheus", "high_elven", "diamond", "orchards", "temple"),
    (748, "Dengolo", "Standing Stones of Dengolo", "stilt", "radial", "alpine", "standing_stones"),
    (2405, "Luthrhunith", "Hall of the Six Stoneborn", "dwarven", "terraces", "taiga_harbor", "runehall"),
    (5343, "Eresteria", "Shrine of the Unbroken Watch", "high_elven", "diamond", "jungle_harbor", "watch"),
    (2716, "Melithr", "Skyloom Spire", "forest_elven", "radial", "jungle", "spire"),
    (4733, "Aeltzak", "Deepstone Vault", "mycelar", "rings", "fungi_harbor", "vault"),
    (5392, "Mimgong", "Steps of the Everywhen", "forest_elven", "winding", "deep_groves", "pilgrim_steps"),
    (888, "Yeza", "The Dawnward Stair", "arteonian", "terraces", "flood_plain", "pilgrim_steps"),
    (2356, "Venerurich", "The Root of First Spring", "forest_elven", "rings", "deep_groves", "root"),
    (6026, "Kharazgapt", "Lighthouse of Kharazgapt", "dwarven", "terraces", "mountain_harbor", "lighthouse"),
    (1921, "Thromdur", "Runehall of Deepstone", "dwarven", "terraces", "cliffs", "runehall"),
    (6432, "Saelvael", "High Aerie of the First Wind", "high_elven", "diamond", "taiga_harbor", "aerie"),
    (6314, "Maraxtok", "Crystal Vault of the Twilight Throne", "stilt", "angled", "jungle", "vault"),
    (2506, "Nursaf", "Ruins of the Well Court", "adobe", "blocks", "dunes", "fallen_court"),
)


# Harbor or gate side where it differs from the family's: 1 is west, -1 is east.
FACING = {1849: -1, 4733: 1, 6432: 1, 3988: 1, 748: 1}


def wonder_profile(row):
    territory, city, title, base, plan, landscape, composition = row
    family = next(style for style in STYLES if style.key == base)
    palette = " ".join(family.roofs)
    angle = (territory % 23 - 11) * .017
    center = (-195, 122) if composition in ("lighthouse", "naval_school") else (64, 127)
    if composition == "theater":
        center = (28, -172)     # Lake Gater reflects its steps
    profile = capital("", territory, f"wonder_{territory}", city, base, plan, landscape,
                      title, composition, center, angle, family.stone, palette, mirror=FACING.get(territory))
    if territory in (2306, 1977, 2716, 2506):
        profile = replace(profile, sparse=True)
    return profile


WONDER_SITES = tuple(wonder_profile(row) for row in WONDERS)
