"""Cultural atlas profiles. Group keys come from common/cultures."""
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Style:
    key: str
    title: str
    groups: str
    plan: str
    roof: str
    wall: str
    landscape: str
    stone: str
    roofs: tuple[str, str, str]
    green: str
    angle: float
    mirror: int


STYLES = (
    Style("arteonian", "Arteonian civic grid",
          "arteonian middleonian westeonian northern_arteonian yedidyah horteonian",
          "grid", "gable", "ashlar", "fields", "#cbb28b",
          ("#a9664d", "#be7c58", "#a68e69"), "#989b71", -.08, 1),
    Style("high_elven", "High Elven garden city",
          "high_elves high_half_elves angel_elves",
          "diamond", "hip", "ashlar", "orchards", "#d6c7a3",
          ("#668579", "#7b938b", "#a1a58c"), "#88a279", .08, -1),
    Style("forest_elven", "Forest Elven grove city",
          "forest_elves southern_forest_elves morrigon_forest_elves",
          "winding", "leaf", "hedge", "groves", "#aaa784",
          ("#7a8260", "#9b9664", "#a5805d"), "#7e9362", -.15, 1),
    Style("dwarven", "Dwarven masonry city",
          "gold_dwarves silver_dwarves common_dwarves castaway_dwarves",
          "terraces", "step", "bastion", "outcrops", "#aaa497",
          ("#767975", "#949085", "#af8d59"), "#9a9876", .04, -1),
    Style("northland", "Northern timber city",
          "norrfallian northlander polarian rimebound_group polarian_arame",
          "lanes", "steep", "palisade", "conifers", "#9d8b73",
          ("#765746", "#977055", "#9b825f"), "#879181", .17, 1),
    Style("dragkhanic", "Dragkhanic brick city",
          "dragkhanic dragkhanic_eastern dragkhanic_western dragkhanic_jarenam dragkhanic_islander red_draconic",
          "angled", "swept", "brick", "gardens", "#b58166",
          ("#844f46", "#795e59", "#a2684a"), "#93956a", -.08, -1),
    Style("steppe", "Steppe gathering city",
          "alaguric hazalars selaskusian western_zerywani eastern_zerywani",
          "radial", "round", "earth", "grassland", "#bc9f76",
          ("#c5b18c", "#ac9075", "#b28b5c"), "#a5a071", .1, 1),
    Style("adobe", "Adobe courtyard city",
          "phanician beatepian beatepian_upper esquelian",
          "blocks", "flat", "earth", "scrub", "#c69a72",
          ("#c79c76", "#d2ab84", "#b88764"), "#9e9a70", -.07, -1),
    Style("shellstone", "Shellstone arcade city",
          "sea_elves sunset_elves intermarenican",
          "fan", "barrel", "ashlar", "orchards", "#d9c6a1",
          ("#858f89", "#b5795f", "#a19a73"), "#919972", .19, 1),
    Style("mycelar", "Mycelar ring city",
          "mycelar islander_mycelar sporling",
          "rings", "cap", "hedge", "fungi", "#ac997f",
          ("#a56559", "#ae8271", "#887088"), "#93936d", -.23, -1),
)


# How far each people's streets lean, in radians. Their public buildings are cut to the same angle.
STREET_ANGLES = {"gable": -.07, "hip": .06, "leaf": -.09, "step": .04, "steep": .09, "swept": -.06,
                 "round": .07, "flat": -.05, "barrel": .08, "cap": -.08}


@dataclass(frozen=True)
class Geography:
    style: Style
    conditions: tuple[str, ...]
    general: bool = True


def geography(culture, key, title, landscape, *conditions, general=True):
    base = next(style for style in STYLES if style.key == culture)
    return Geography(replace(base, key=key, title=title, landscape=landscape), conditions, general)


# Matching culture families retain their architecture. Unmapped cultures can
# use these regional drawings too. Put specific matches before general ones.
GEOGRAPHIES = (
    geography("northland", "timber_port", "Timber harbor", "harbor",
              "is_coastal = yes", "is_port = yes", general=False),
    geography("shellstone", "shellstone_port", "Shellstone harbor", "harbor",
              "is_coastal = yes", "is_port = yes"),
    geography("adobe", "dune_city", "Desert dune city", "dunes",
              "OR = { terrain = desert terrain = desert_hills }"),
    geography("dwarven", "mountain_city", "Mountain citadel", "alpine",
              "terrain = mountain"),
    geography("northland", "winter_city", "Winter timber city", "snow",
              "OR = { terrain = tundra terrain = glacier }"),
    geography("forest_elven", "woodland_city", "Deep woodland city", "deep_groves",
              "OR = { terrain = forest terrain = eldritch_forest }"),
    geography("arteonian", "river_city", "River crossing city", "river",
              "terrain = riverine_terrain"),
)
