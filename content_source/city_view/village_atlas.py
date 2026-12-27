"""Small, unwalled settlements with a single Folk destination."""
from dataclasses import dataclass, replace
from math import sin

from cultural_atlas import AtlasDrawing, INK, rect, shade
from atlas_plots import softened
from cultural_styles import STYLES, Style


@dataclass(frozen=True)
class Village:
    style: Style
    terrains: tuple[str, ...]
    hut: tuple[int, int]
    road: tuple[tuple[int, int], ...]
    homes: tuple[tuple[int, int, float], ...]
    gardens: tuple[tuple[int, int], ...]


def style(family, key, title, landscape, angle):
    base = next(profile for profile in STYLES if profile.key == family)
    return replace(base, key=key, title=title, landscape=landscape, angle=angle, mirror=1)


VILLAGES = (
    Village(style("forest_elven", "village_woodland", "Woodland hamlet", "groves", -.12),
            ("forest", "eldritch_forest", "taiga"), (110, -62),
            ((-640, 88), (-273, 28), (-109, 38), (29, -6), (112, -5), (243, 59), (630, 135)),
            ((-146, 4, -.21), (-91, 61, -.27), (-52, -12, .36), (-20, 34, .19),
             (14, -37, -.13), (47, 20, .08), (78, 27, -.16), (125, 31, .26), (174, 5, .28)),
            ((-121, -43), (12, 78))),
    Village(style("dwarven", "village_upland", "Upland crofts", "outcrops", .14),
            ("hills", "mountain"), (-72, -72),
            ((-646, 234), (-310, 142), (-159, 105), (-102, 56), (-29, 43), (45, -1),
             (86, -12), (161, -61), (403, -151), (646, -137)),
            ((-159, 66, -.44), (-112, 85, -.32), (-68, 22, -.19), (-43, 73, -.18),
             (-13, 10, -.5), (34, 30, -.41), (65, -36, -.27), (111, 8, -.42), (146, -28, -.44),
             (179, -37, -.39)),
            ((-100, 134), (30, 87), (151, 38))),
    Village(style("adobe", "village_dry", "Dryland village", "dunes", -.04),
            ("desert", "desert_hills", "dry_plains", "dry_hills", "badlands"), (96, 61),
            ((-651, 25), (-276, -23), (-146, 5), (-57, 4), (37, -17), (137, -1), (645, 30)),
            ((-131, -29, -.02), (-109, 32, .08), (-74, -24, 0), (-55, 40, -.07),
             (-24, -40, .12), (13, 20, -.10), (36, -47, -.01), (68, 17, .07),
             (82, -44, .02), (125, -31, .13), (136, 29, .04)),
            ((-87, 84), (-36, 96))),
    Village(style("arteonian", "village_lane", "Fieldside village", "fields", .05),
            (), (-116, 49),
            ((-652, -25), (-273, -13), (-166, 9), (-62, 3), (7, -14), (100, -5), (207, 33), (640, 49)),
            ((-152, -20, .03), (-106, -25, -.06), (-66, -34, .05), (-58, 36, .08),
             (-24, 19, -.09), (8, -42, .14), (30, 15, .21), (58, -43, .17),
             (85, 25, .12), (119, -26, .28), (147, 43, .32), (178, 8, .42)),
            ((-131, -82), (52, 74), (164, -39))),
)


class VillageDrawing(AtlasDrawing):
    def __init__(self, profile):
        self.profile = profile
        super().__init__(profile.style, 94153)
        self.sites = {"folk": (*profile.hut, 34, 30, 2, -58)}

    def boundary(self):
        # This footprint keeps landscape scatter out of the house plots.
        return rect(0, 24, 490, 290)

    def street_plan(self):
        return []

    def render(self):
        self.paper_and_landscape()
        p = self.profile
        road = softened(p.road)
        self.line(road, "#b9a482", 14)
        self.line(road, "#e4cfa5", 11)
        for x, y in p.gardens:
            self.poly(rect(x, y, 57, 39, .08), shade(self.style.green, 36), "#ac9a76", .8)
            for dx in range(-23, 25, 8):
                self.line([(x+dx+1, y-17), (x+dx-1, y+17)], "#9c8f68", .65)
        if p.style.landscape == "outcrops":
            for y in (-140, 163):
                for band in range(7):
                    self.line([(x, y+band*7+22*sin(x*.012+band*.10)) for x in range(-598, 600, 22)],
                              "#ad997a", .65)
        for x, y, angle in p.homes:
            yard = rect(x, y+3, self.rng.uniform(25,34), self.rng.uniform(20,26), angle)
            self.poly(yard, "#d7c299", "#b6a17e", .6)
            self.house(x, y, self.rng.uniform(14, 25), self.rng.uniform(10, 15), angle)
            if self.rng.random() < .55:
                self.house(x+9, y+9, 7, 6, angle)
        x, y = p.hut
        nearest = min(road[1:-1], key=lambda q: (q[0]-x)**2+(q[1]-y)**2)
        self.line(softened([nearest, (x, nearest[1]*.4+y*.6), (x, y)]), "#c6ae86", 5)
        self.oval(x, y, 33, 26, "#d1be94", "#867253")
        self.house(x-6, y-3, 26, 21, .12)
        self.house(x+15, y+9, 12, 9, -.18)
        self.oval(x+11, y-10, 4, 3, "#a38967", INK, 8)
        if p.style.landscape == "groves":
            for dx, dy in ((-42, -13), (-26, -40), (15, -34), (37, -26), (37, 22)):
                self.plant(x+dx, y+dy, 8)
        return self.image
