"""Small, unwalled settlements with a single Folk destination."""
from dataclasses import dataclass, replace
from math import hypot

from cultural_atlas import AtlasDrawing
from scenery import WOOD
from sunlit_ink import INK, mix, rect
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
        x, y = profile.road[1]
        self.sites = {"folk": (*profile.hut, 34, 30, 2, -58), "gate": (x-34, y, 29, 22, 0, -52)}

    def boundary(self):
        # This footprint keeps landscape scatter out of the house plots.
        return rect(0, 24, 490, 290)

    def street_plan(self):
        return []

    def wall_path(self):
        return []

    def approach(self):
        return list(self.profile.road)

    def draw_city(self):
        p, f = self.profile, self.fx
        self.paper_and_landscape()
        self.lane(softened(p.road), 11)
        self.countryside()
        for x, y in p.gardens:
            self.fields(x, y, .46)
        for x, y, angle in p.homes:
            yard = rect(x, y+3, self.rng.uniform(25, 34), self.rng.uniform(20, 26), angle)
            self.poly(yard, mix(self.mood.paper, (255, 248, 224), .3))
            if f.random() < .6:
                self.fence(yard)
            self.house(x, y, self.rng.uniform(16, 25), self.rng.uniform(11, 15), angle)
            if self.rng.random() < .55:
                self.house(x+10, y+10, 8, 7, angle)
            self.crates(x-9, y+8, f.choice((0, 2, 3)), 1.6)
            if f.random() < .5:
                self.person(x+f.uniform(-8, 8), y+11)
            if f.random() < .4:
                self.beast(x+f.uniform(-10, 10), y+12, f.uniform(0, 6), .7)
        x, y = p.hut
        nearest = min(p.road[1:-1], key=lambda q: (q[0]-x)**2+(q[1]-y)**2)
        self.lane(softened([nearest, (x, nearest[1]*.4+y*.6), (x, y)]), 5)
        self.yard(x, y, 32, 25)
        self.house(x-6, y-3, 26, 21, .12)
        self.house(x+15, y+9, 12, 9, -.18)
        self.block(rect(x+11, y-12, 3, 3, .4), "#a99bd0", 5, .5)
        self.smoke.append(self.point(x-6, y-3))
        self.haystack(x-24, y+11)
        self.crowd(x+2, y+19, 9, 3, 5)
        for dx, dy in ((-42, -13), (-29, -30), (15, -34), (37, -22)):
            self.plant(x+dx, y+dy, 8)
        self.watch_post(*self.sites["gate"][:2])
        greens = [(px, py+side) for px, py in p.road[2:-2] for side in (-19, 19)]
        clear = max(greens, key=lambda q: min(hypot(q[0]-hx, q[1]-hy) for hx, hy, *_ in (*p.homes, p.hut, *p.gardens)))
        self.well_green(*clear, 9)

    def watch_post(self, x, y):
        """Where strangers are stopped: a lookout, a guard hut and a bar across the road."""
        self.fixtures.append((x, y, 26))
        self.square_tower(x-3, y-17, 9, 15, 0, WOOD, True)
        self.house(x+13, y-16, 14, 9, 0)
        self.block(rect(x+2, y+10, 3, 3), WOOD, 5, .6)
        self.lift_line([(x+2, y+10), (x+2, y-9)], 5, 1.2)
        self.line([(x+2, y+10), (x+2, y-9)], INK, 1.9)
        self.line([(x+2, y+10), (x+2, y-9)], "#b5432f", 1.1)
        for dx, dy in ((-5, -5), (-5, 5), (9, -6)):
            self.person(x+dx, y+dy)
        self.crates(x+15, y+14, 4, 2.4)
        self.fence(rect(x+14, y+14, 18, 9))

    def render(self):
        self.draw_city()
        self.flights()
        return self.finish(self.wall)
