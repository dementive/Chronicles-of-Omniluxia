"""Where each named city really stands, read off the campaign map and out of the game's own descriptions.

Directions are compass points on the finished sheet, where north is up. The numbers in `ranges` say how high the
heightmap climbs in that direction, in its own gray levels: 30 is a line of hills and 100 a wall of mountains.
A city's harbor or gate side is its profile's `mirror`: 1 is west and -1 is east.
"""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Rock:
    """A city built into the mountain. Shelves of streets climb the cliff, with rooms cut in behind them."""
    sides: dict                 # compass side: paces from the middle of the sheet to the foot of the first cliff
    shelves: int = 3
    portal: tuple | None = None         # side and place along it of the great carved front
    use: str = "homes"          # homes, farms, or gems
    broken: bool = False        # shaken down by the earthquake


@dataclass(frozen=True)
class Lie:
    ranges: dict = field(default_factory=dict)
    rock: Rock | None = None
    lake: str = ""              # a side the lake laps
    cliffs: bool = False        # the shore falls straight into the sea away from the quay
    cleft: bool = False         # a split summit on either side of the monument
    farms: int = 0              # fields outside the walls, where the landscape alone would not draw enough
    road: str = ""              # "along" when the road runs north and south past the gate


RACGERRAC = dict(ranges={"E": 86, "SE": 105, "S": 110, "SW": 91})

# The mountains round an ordinary city. A culture's hill city stands for many places, so these are nobody's in particular.
HILLS = {
    "arteonian_hill": Lie({"N": 100, "NE": 110, "E": 60, "NW": 45}),
    "high_elven_hill": Lie({"E": 80, "SE": 110, "S": 95, "NE": 40}),
    "forest_elven_hill": Lie({"N": 90, "NW": 80, "NE": 100, "E": 50}),
    "steppe_hill": Lie({"S": 100, "SE": 80, "SW": 90}),
    "adobe_hill": Lie({"N": 105, "NW": 90, "NE": 60, "W": 40}),
    "zanic_hill": Lie({"E": 90, "NE": 110, "N": 85, "SE": 45}),
    "werhen_hill": Lie({"S": 105, "SE": 110, "E": 70, "SW": 50}),
    "stilt_hill": Lie({"N": 95, "NW": 100, "W": 45, "NE": 50}),
    "nurago_hill": Lie({"E": 75, "NE": 105, "N": 100, "S": 50, "SE": 60}),
    "domed_hill": Lie({"N": 110, "NE": 80, "NW": 95}),
    "hearth_hill": Lie({"N": 100, "NE": 80, "NW": 80, "S": 70, "SW": 60}),
}

LIES = {
    "racgerrac": Lie(**RACGERRAC, farms=9, rock=Rock({"E": 268, "S": 176}, 3, ("S", 74))),
    "racgerrac_earthquake": Lie(**RACGERRAC, farms=9, rock=Rock({"E": 268, "S": 176}, 3, ("S", 74), broken=True)),
    "wonder_1921": Lie({"NW": 60, "W": 81, "SW": 83, "S": 54}, Rock({"W": 270}, 3, ("W", 40))),
    "gailaththar": Lie({"NE": 70, "E": 90, "SE": 40}, Rock({"E": 286}, 2), cliffs=True),
    "starogod": Lie({"E": 45, "SE": 100, "S": 111, "SW": 93}, Rock({"S": 196}, 2, use="gems")),
    "kolmluainnikkill": Lie({"NE": 60, "E": 122, "SE": 46, "SW": 81, "W": 79, "NW": 35}, Rock({"E": 290}, 2), road="along"),
    "hlivikkabi": Lie({"N": 60, "NW": 100, "W": 103, "SW": 60, "S": 60, "SE": 69}, Rock({"N": 216, "S": 216}, 1), farms=4),
    "oznirath": Lie({"N": 117, "NE": 60, "E": 100, "SE": 50, "S": 60, "NW": 45}, Rock({"N": 222, "S": 222}, 1)),
    "jarahabi": Lie({"N": 90, "NW": 65, "W": 58, "SW": 60, "S": 70, "SE": 70, "NE": 90, "E": 40},
                    Rock({"W": 286, "N": 206}, 2)),
    "gorgerrabi": Lie({"NE": 75, "N": 106, "NW": 60, "S": 85, "SE": 75, "W": 40}, Rock({"N": 186}, 3, use="farms")),
    "bad_furqorin": Lie({"N": 90, "NE": 100, "E": 98, "NW": 78, "SE": 60}),
    "saptabi": Lie({"NE": 139, "N": 116, "NW": 70, "W": 56, "SW": 47, "S": 45}),
    "tiuban": Lie({"N": 128, "NE": 113, "NW": 100}),
    "tiuban_rebuilt": Lie({"N": 128, "NE": 113, "NW": 100}),
    "yadjar": Lie({"NW": 60, "N": 50, "W": 50}),
    "heavenly_feather": Lie({"S": 90, "SW": 50, "SE": 40}),
    "yokoshkyo": Lie({"W": 42}, farms=4),
    "ulvenar": Lie({"N": 55, "NE": 35, "NW": 27}),
    "valsiilsyngvw": Lie({"SW": 39, "S": 49}),
    "durobaeraste": Lie({"SE": 70, "S": 28}),
    "pdeso": Lie({"NW": 80, "W": 70}),
    "pdeso_second_city": Lie({"NW": 80, "W": 70}),
    "esenzeu": Lie({"S": 60, "SW": 50}),
    "esenzeu_second_city": Lie({"S": 60, "SW": 50}),
    "sampan": Lie({"N": 60, "NE": 90, "NW": 45}),
    "dui_ttaushu": Lie({"E": 100, "NE": 40, "SE": 45}, farms=4),
    "skarvokh": Lie({"E": 80, "NE": 90, "SE": 50, "N": 45, "S": 40}),
    "sum_khaya": Lie({"E": 90, "NE": 90, "SE": 60}),
    "siznl": Lie({"NE": 40, "E": 27}, cliffs=True),
    "siznl_fallen": Lie({"NE": 40, "E": 27}, cliffs=True),
    "wonder_3988": Lie({"E": 127, "SE": 136, "S": 87, "NE": 40}),
    "wonder_1849": Lie({"SW": 89, "S": 78, "W": 40}),
    "wonder_1977": Lie({"E": 89, "SE": 80, "S": 85, "SW": 74, "NE": 55, "W": 40}, lake="N"),
    "wonder_2716": Lie({"S": 90, "SE": 100, "SW": 63, "E": 60}),
    "wonder_662": Lie({"E": 62, "NE": 42, "NW": 40}),
    "wonder_748": Lie({"N": 60, "NE": 45, "NW": 40}),
    "wonder_2509": Lie({"W": 34, "SW": 36}),
    "wonder_6026": Lie({"W": 77, "NW": 62}, cleft=True),
    "wonder_6432": Lie({"E": 73, "SE": 79, "S": 71, "NE": 40}),
}
