"""Every building a territory can raise, drawn as a small cutout shared by all cities of one people.

A cutout carries its own paved lot and its own shadow, so the window can lay it
over the houses of any map the moment the building exists.
"""
from dataclasses import dataclass, replace
from math import atan2, cos, hypot, pi, sin

import cv2
import numpy as np
from PIL import Image, ImageDraw

from capital_profiles import CAPITALS
from cultural_atlas import SITES, AtlasDrawing
from cultural_styles import GEOGRAPHIES, STREET_ANGLES, STYLES
from landmarks import Landmarks
from scenery import CANVAS, STRAW, WOOD
from sunlit_ink import INK, SCALE, ellipse_points, lit, mix, noise, rect


@dataclass(frozen=True)
class Work:
    key: str
    building: str               # script name, empty when something else decides
    lot: tuple                  # paces
    where: str = "city"         # city, road, outside, shore, span or village
    round: bool = False
    fall: int = 26              # room for the shadow, down and right


def site_lot(key, grow=1.68):
    _, _, rx, ry, _, _ = SITES[key]
    return round(rx*grow), round(ry*grow)


WORKS = (
    Work("library", "library_building", site_lot("library"), fall=30),
    Work("market", "commerce_building", site_lot("market")),
    Work("arena", "circus_building", (121, 84), round=True, fall=36),
    Work("tavern", "brewery_building", site_lot("tavern")),
    Work("guild", "adventurer_guild_building", site_lot("guild")),
    Work("tower", "mage_tower_building", (38, 38), fall=46),
    Work("folk", "", site_lot("folk")),
    Work("academy", "magic_academy_building", site_lot("academy"), fall=40),
    Work("palace", "palace_building", (74, 54), fall=34),
    Work("forum", "forum_building", (54, 42)),
    Work("temple", "temple_building", (52, 42), fall=32),
    Work("theater", "theathre_building", (54, 44), fall=30),
    Work("camp", "military_building", (56, 42)),
    Work("fortress", "fortress_building", (52, 44), fall=44),
    Work("school", "academy_building", (48, 38)),
    Work("foundry", "foundry_building", (46, 36), fall=34),
    Work("granary", "population_building", (46, 34)),
    Work("tribunal", "court_building", (42, 36)),
    Work("baths", "public_works_building", (46, 36)),
    Work("treasury", "town_hall_building", (36, 32), fall=30),
    Work("mill", "workshop_building", (40, 34), fall=42),
    Work("slum", "slum_building", (62, 46), "outside", True),
    Work("earthworks", "fortress_ramparts_building", (60, 50), "outside", True),
    Work("aqueduct_left", "aqueduct_building", (324, 26), "span"),
    Work("aqueduct_right", "aqueduct_building", (324, 26), "span"),
    Work("aqueduct_up", "aqueduct_building", (26, 240), "span"),
    Work("aqueduct_down", "aqueduct_building", (26, 240), "span"),
    Work("shipyard_left", "port_building", (66, 52), "shore"),
    Work("shipyard_right", "port_building", (66, 52), "shore"),
    Work("cove_left", "port_building", (190, 184), "outside", fall=26),
    Work("cove_right", "port_building", (190, 184), "outside", fall=26),
    Work("basin", "port_building", (72, 54), "outside", True),
    Work("suburb_1", "", (76, 48), "outside", True),
    Work("suburb_2", "", (76, 48), "outside", True),
    # A metropolis raises these for its own glory. "road" stands astride a street and leaves it open.
    Work("arch", "", (20, 40), "road", fall=30),
    Work("avenue", "", (80, 36), "road", fall=30),
    Work("guardians", "", (26, 42), "road", fall=26),
    Work("colossus", "", (42, 42), round=True, fall=52),
    Work("column", "", (28, 28), fall=56),
    Work("fountain", "", (38, 32), round=True, fall=20),
    Work("gardens", "", (58, 42), fall=20),
    Work("obelisks", "", (40, 22), fall=54),
    Work("rider", "", (30, 26), round=True, fall=44),
    Work("shrine", "", (70, 56), "outside", True),
    Work("barracks", "barracks_building", (58, 42), "village"),
    Work("estate", "latifundia_building", (76, 54), "village"),
    Work("mine", "slave_mine_building", (58, 44), "village", True),
    Work("farms", "basic_settlement_infratructure_building", (92, 64), "village", True),
    Work("hillfort", "hill_fort", (64, 54), "village", True),
    Work("legation", "local_forum_building", (44, 34), "village"),
)
BY_KEY = {work.key: work for work in WORKS}
# Window pixels: red buttons for places you can enter, small cream plates for works that simply stand there.
VISITED = {"library": 74, "market": 74, "arena": 66, "tavern": 70, "guild": 136, "tower": 96, "folk": 82,
           "academy": 118, "gate": 84, "shrine": 74}
PLATES = {"palace": 88, "forum": 46, "temple": 82, "theater": 86, "camp": 86, "fortress": 58, "school": 60,
          "foundry": 56, "granary": 56, "tribunal": 82, "baths": 80, "treasury": 66, "mill": 36, "slum": 78,
          "earthworks": 70, "aqueduct": 66, "port": 36, "barracks": 60, "estate": 74, "mine": 38, "farms": 116,
          "hillfort": 102, "legation": 118, "arch": 90, "colossus": 80, "gardens": 88}
LABELS = {**{key: (width, 24) for key, width in VISITED.items()}, **{key: (width, 17) for key, width in PLATES.items()},
          **{key: (4, 2) for key in ("suburb_1", "suburb_2", "suburb_3", "avenue_1", "avenue_2", "guardians", "column",
                                     "fountain", "obelisks", "rider")}}
# Which cutout stands in for a work whose art depends on where it lands.
BUILDINGS = {**{work.key: work.building for work in WORKS if work.building and "_" not in work.key},
             "aqueduct": "aqueduct_building", "port": "port_building"}
NAZANI = ("bharamunta", "durobaeraste", "pdeso", "pdeso_second_city", "esenzeu", "esenzeu_second_city")


def family_styles():
    styles = {style.key: style for style in STYLES}
    styles["nazani"] = next(c.style for c in CAPITALS if c.style.key == "bharamunta")
    styles["winter"] = next(g.style for g in GEOGRAPHIES if g.style.key == "winter_city")
    return styles


def family_of(style):
    """The people whose builders raised this city. Every culture has a roof of its own."""
    if style.key in NAZANI or style.key.startswith("zanic"):
        return "nazani"
    if style.landscape.startswith("snow") and style.roof == "steep":
        return "winter"
    return next(s.key for s in STYLES if s.roof == style.roof)


# Dim settings darken a shared cutout to match its map.
TINTS = {"cavern": "0.80 0.80 0.94 1", "caldera": "0.90 0.84 0.84 1", "dunes": "1 0.96 0.90 1"}


# The steepest lean any people's streets have. Cutouts leave room for it, so every family's art is one size.
LEAN = max(map(abs, STREET_ANGLES.values()))


def turned(lot, lean=LEAN):
    """Upright box around a plot that leans with its streets."""
    w, h = lot
    return w*cos(lean)+h*sin(abs(lean)), h*cos(lean)+w*sin(abs(lean))


def cut_size(work):
    """Paces, with room for the soft edge above and the shadow below."""
    return tuple(-(-int(n+Cutout.PAD+work.fall)//4)*4 for n in turned(work.lot))


def cut_center(work):
    return tuple(Cutout.PAD+n/2 for n in turned(work.lot))


class Cutout(Landmarks, AtlasDrawing):
    PAD = 8

    def __init__(self, style, work):
        super().__init__(replace(style, mirror=1, landscape=style.landscape if style.landscape == "snow" else "fields"),
                         sum(map(ord, work.key))*37)
        self.work = work
        self.size = cut_size(work)
        full = tuple(n*SCALE for n in self.size)
        self.image = Image.new("RGB", full, mix(self.mood.paper, self.style.stone, .36))
        self.draw = ImageDraw.Draw(self.image)
        self.heights = Image.new("L", full)
        self.height_pen = ImageDraw.Draw(self.heights)
        self.silhouettes = []   # side views of statues, waiting to be thrown as shadows
        self.solid = Image.new("L", full)
        self.solid_pen = ImageDraw.Draw(self.solid)

    def point(self, x, y):
        if self.zoom != 1:
            fx, fy = self.focus
            x, y = fx+(x-fx)*self.zoom, fy+(y-fy)*self.zoom
        a, (cx, cy) = self.style.angle, cut_center(self.work)
        return cx+x*cos(a)-y*sin(a), cy+x*sin(a)+y*cos(a)

    def inside(self, x, y):
        return True

    # -- grounds ------------------------------------------------------------
    def ground(self, points, color, edge=INK, width=.7):
        self.solid_pen.polygon(self.pixels(points), fill=255)
        self.poly(points, color, edge, width)

    def pave(self, paved=True, color=None, trim=0):
        w, h = self.work.lot
        color = color or mix(self.style.stone, self.mood.paper, .42)
        corners = rect(0, 0, w-trim, h-trim)
        self.ground(corners, color)
        if paved:
            self.paving(corners, color)
        return color

    def earth(self, rx, ry, color):
        """Bare trodden ground with a ragged edge, no kerb."""
        f = self.fx
        ring = [(x*f.uniform(.90, 1.04), y*f.uniform(.90, 1.04)) for x, y in ellipse_points(0, 0, rx, ry, 26)]
        self.ground(ring, color, None)
        for x, y in ring:
            for _ in range(3):
                self.dot(x*f.uniform(.86, .99), y*f.uniform(.86, .99), f.uniform(.2, .5), mix(color, INK, .4))

    def wall_round(self, w, h, height=5, gap=0, thick=2.4):
        stone = mix(self.style.stone, self.mood.paper, .2)
        for x, y, a, b in ((0, -h/2, w, thick), (-w/2, 0, thick, h), (w/2, 0, thick, h)):
            self.block(rect(x, y, a, b), stone, height, .6)
        for side in (-1, 1):
            length = (w-gap)/2
            self.block(rect(side*(gap/2+length/2), h/2, length, thick), stone, height, .6)

    def columns(self, points, height=6, r=1.25):
        for x, y in points:
            self.block(ellipse_points(x, y, r, r, 9), CANVAS, height, .45)

    # -- the nine places the window already visits ---------------------------
    def raise_work(self):
        key = self.work.key
        if key in SITES:
            self.sites = {key: (0, 0, *SITES[key][2:])}
            if key == "arena":
                self.solid_pen.polygon(self.pixels(ellipse_points(0, 0, 59, 41, 40)), fill=255)
            elif key != "tower":
                w, h = self.work.lot
                self.solid_pen.polygon(self.pixels(rect(0, 0, w, h)), fill=255)
            self.district(key)
        else:
            getattr(self, key.rsplit("_", 1)[0] if key.startswith(("aqueduct", "shipyard", "suburb", "cove")) else key)()

    # -- civic ----------------------------------------------------------------
    def palace(self):
        self.pave()
        self.wall_round(72, 52, 5, 14)
        self.stacked = True
        self.house(0, -15, 40, 15, 0, self.style.roofs[0], "hip" if self.style.roof == "gable" else None, 13)
        for side in (-1, 1):
            self.house(side*26, -1, 32, 11, pi/2, self.style.roofs[0])
        self.stacked = False
        self.columns([(x, -5.4) for x in range(-16, 17, 4)])
        green = mix(self.mood.paper, self.foliage(), .5)
        self.poly(rect(0, 9, 34, 20), green, INK, .5)
        self.poly(rect(0, 9, 4, 20), lit(self.mood.paper, .3))
        self.poly(rect(0, 9, 34, 3), lit(self.mood.paper, .3))
        self.block(ellipse_points(0, 9, 5.6, 4.6, 14), lit(self.style.stone, .4), 1.5, .6)
        self.oval(0, 9, 4.4, 3.5, self.mood.shallow, INK, 14, .4)
        for x in (-12, 12):
            for y in (3.5, 14.5):
                self.plant(x, y, 3.4, "leafy")
        for x in (-32, 32):
            for y in (-22, 22):
                self.round_tower(x, y, 4.6, 17, self.style.roofs[0], y < 0)
        for side in (-1, 1):
            for i in range(4):
                self.person(side*4, 19+i*1.9)
        self.crowd(0, 2, 13, 2, 7)

    def forum(self):
        paving = self.pave(color=lit(mix(self.style.stone, self.mood.paper, .5), .25))
        self.stacked = True
        self.house(0, -16.5, 50, 8, 0)
        for side in (-1, 1):
            self.house(side*22.5, 2, 28, 7, pi/2)
        self.stacked = False
        self.columns([(x, -10.6) for x in range(-16, 17, 4)] + [(side*17.4, y) for side in (-1, 1) for y in range(-7, 16, 4)], 5, 1.0)
        self.block(rect(0, -5, 13, 5), lit(paving, .2), 2.6)         # the speakers' platform
        self.person(-1, -5)
        for x, y in ((-11, 12), (11, 12), (0, 5)):
            self.block(rect(x, y, 3.4, 3.4), lit(paving, .35), 2.4, .5)
            self.block(ellipse_points(x, y, 1.1, 1.1, 8), "#b98a4a", 6.5, .4)
        self.crowd(0, 6, 15, 9, 38)

    def temple(self):
        stone = lit(mix(self.style.stone, self.mood.paper, .4), .25)
        self.pave(color=stone)
        self.stacked = True
        for w, h in ((46, 32), (42, 28), (38, 24)):
            self.block(rect(0, -3, w, h), stone, 1.3, .6)
        self.house(0, -3, 28, 16, 0, self.style.roofs[0], None, 11)
        ring = [(x, y) for x in range(-17, 18, 4) for y in (-13.4, 7.4)] + [(x, y) for x in (-17, 17) for y in (-9, -4, 1)]
        for x, y in ring:
            self.block(ellipse_points(x, y, 1.25, 1.25, 9), CANVAS, 7, .45)
        self.stacked = False
        for i in range(4):
            self.poly(rect(0, 12.4+i*1.4, 17+i*1.6, 1.2), lit(stone, .2), INK, .3)
        self.block(rect(-19, 16, 5, 4), "#b9a58a", 3, .6)
        self.dot(-19, 16, 1.4, "#ef8b36")
        self.dot(-19, 16, .7, "#ffe39a")
        self.plant(20, 15.5, 3.2, "leafy")
        self.crowd(2, 18, 11, 1.6, 13)

    def theater(self):
        stone = lit(mix(self.style.stone, self.mood.paper, .35), .2)
        self.pave(color=mix(self.mood.paper, self.style.stone, .4))
        cx, cy = 0, 4
        for i, r in enumerate((22, 19, 16, 13, 10)):
            arc = [(cx+r*1.08*cos(pi+pi*t/24), cy+r*sin(pi+pi*t/24)) for t in range(25)]
            self.lift(arc, 11-i*2.3)
            self.poly(arc, lit(stone, -.05+i*.06), INK, .6)
        for t in range(1, 8):
            a = pi+pi*t/8
            self.line([(cx+10*cos(a), cy+10*sin(a)), (cx+23*cos(a), cy+21.6*sin(a))], INK, .4)
        self.lift([(cx+7*cos(pi+pi*t/16), cy+7*sin(pi+pi*t/16)) for t in range(17)], 0)
        self.oval(cx, cy, 7.4, 6.6, lit(self.mood.paper, .3), INK, 20, .5)
        f = self.fx
        for _ in range(70):
            a, r = f.uniform(pi+.08, 2*pi-.08), f.uniform(10.5, 21)
            self.dot(cx+r*1.06*cos(a), cy+r*sin(a)-.3, .55, f.choice(("#b5533c", "#56708a", "#8a9a5b", "#d1a04a", "#7a5a72", "#6b4f3c")))
        self.block(rect(0, 9.5, 34, 5), WOOD, 2.4, .7)
        for i in range(-15, 16, 3):
            self.line([(i, 7.2), (i, 11.8)], mix(WOOD, INK, .4), .25)
        self.house(0, 16.5, 42, 7, 0, self.style.roofs[1], None, 9)
        for x in (-5, 1, 7):
            self.person(x, 9.4)
        self.stacked = True
        for side in (-1, 1):
            self.poly(rect(side*13, 9.4, 4.4, 3.4), mix(self.style.roofs[0], "#b5432f", .5), INK, .35)
        self.stacked = False

    def school(self):
        self.pave(color=mix(self.mood.paper, self.style.stone, .38))
        green = mix(self.mood.paper, self.foliage(), .45)
        self.stacked = True
        self.house(0, -14, 44, 8, 0)
        for side in (-1, 1):
            self.house(side*19.5, 1, 24, 7, pi/2)
        self.stacked = False
        self.columns([(x, -8.4) for x in range(-12, 13, 4)], 5, 1)
        self.poly(rect(0, 4, 26, 19), green, INK, .4)
        for x, y in ((-9, -1), (9, -1), (-9, 9), (9, 9)):
            self.plant(x, y, 3.2, "leafy")
        for i in range(9):                              # a ring of students around one master
            a = pi*.15+i*pi*1.7/8
            self.person(6*cos(a), 4+4.4*sin(a))
        self.block(ellipse_points(0, 4, 1.5, 1.5, 8), CANVAS, 2.6, .4)
        self.block(ellipse_points(19.5, -14, 5.4, 5.4, 14), lit(self.style.stone, .3), 11)
        self.stacked = True
        self.dome(19.5, -14, 4.6, 4.6, "#7b93a6", 4, 8)
        self.stacked = False

    def baths(self):
        stone = lit(mix(self.style.stone, self.mood.paper, .4), .2)
        self.pave(color=stone)
        self.stacked = True
        self.block(rect(-10, -6, 22, 20), stone, 5)
        self.dome(-10, -6, 8.6, 8.2, mix(self.style.roofs[0], "#8fa3a0", .35), 8, 12)
        self.house(12, -11, 18, 10, 0)
        self.stacked = False
        for x, y, rx, ry in ((9, 6, 11, 6.4), (-13, 11, 7, 4)):
            self.block(ellipse_points(x, y, rx+1.4, ry+1.4, 22), lit(stone, .25), 1.6, .6)
            self.oval(x, y, rx, ry, mix(self.mood.shallow, self.mood.deep, .25), INK, 22, .5)
            for k in (.72, .45):
                self.oval(x-.6, y-.4, rx*k, ry*k, None, mix(self.mood.shallow, (255, 255, 255), .55), 20, .3)
        self.columns([(9+13.6*cos(a), 6+8.8*sin(a)) for a in (i*2*pi/14 for i in range(14))], 5, .9)
        f = self.fx
        for _ in range(7):
            self.dot(9+f.uniform(-7, 7), 6+f.uniform(-3.5, 3.5), .6, f.choice(("#d9a67e", "#b98560", "#f0cda8")))
        self.crowd(-13, 5, 6, 1.4, 5)

    def tribunal(self):
        """Court of Law: a raised hall, a dais outside, and a scaffold nobody looks at."""
        stone = lit(mix(self.style.stone, self.mood.paper, .35), .15)
        self.pave(color=stone)
        self.stacked = True
        for w, h in ((36, 20), (32, 16)):
            self.block(rect(0, -6, w, h), stone, 1.8, .6)
        self.house(0, -7, 26, 11, 0, self.style.roofs[0], None, 10)
        self.stacked = False
        self.columns([(x, 2.2) for x in range(-13, 14, 4)], 8, 1.2)
        self.block(rect(-10, 11, 9, 6), WOOD, 3, .6)
        self.person(-10, 10.6)
        self.block(rect(11, 11.4, 7, 6), WOOD, 3.6, .6)
        self.lift_line([(8.6, 11.4), (13.6, 11.4)], 10, .8)
        self.line([(8.4, 11.4), (13.8, 11.4)], INK, 1.1)
        self.crowd(-9, 15.6, 7, 1.2, 9)
        self.crowd(3, 9, 3, 3, 5)

    def treasury(self):
        """Tax Office: thick walls, few windows, a queue."""
        stone = mix(self.style.stone, self.mood.paper, .25)
        self.pave()
        self.square_tower(-4, -5, 19, 11, 0)
        self.stacked = True
        self.house(-4, -5, 11, 10, 0, self.style.roofs[0], None, 5)
        self.stacked = False
        self.block(rect(11, -6, 9, 14), stone, 5)
        for i in range(3):
            self.block(rect(11, -10.5+i*4.4, 6, 2.8), "#8a6a45", 2, .4)
            self.dot(11, -10.5+i*4.4, .55, "#e9c25a")
        self.flag(-11, -12)
        for i in range(9):
            self.person(-13+i*2.7, 8.5+1.1*sin(i))
        self.block(rect(13, 8, 5, 3), WOOD, 2.4, .5)
        self.cart(-9, 13, 0, "#d8b45c")

    def camp(self):
        """Training Camp: ranks on the drill square, butts for the archers."""
        dust = mix(self.mood.paper, "#c79f6a", .32)
        self.pave(False, dust)
        self.fence(rect(0, 0, 54, 40))
        for i in range(3):
            self.house(-20, -11+i*11, 13, 7, 0, self.style.roofs[i % 3])
        for row in range(5):
            for file in range(8):
                self.person(-6+file*2.5, -9+row*2.7)
        self.person(17, -4)
        for i in range(3):
            y = 9+i*3.6
            self.cone(ellipse_points(22, y, 1.7, 1.5, 9), STRAW, 2.8, ribs=False)
            self.dot(22, y, .5, "#b5432f")
            self.person(6+i, y)
            self.line([(8+i, y), (13+i*2, y)], INK, .25)
        for x in (12, 18, 24):
            self.tent(x, -14, 6, self.style.roofs[0])
        self.flag(3, -15)

    def fortress(self):
        stone = mix(self.style.stone, self.mood.paper, .22)
        self.pave(False, mix(self.mood.paper, self.style.stone, .5))
        self.lift(rect(0, 0, 48, 40), 13)
        self.poly(rect(0, 0, 48, 40), stone, INK, 1)
        for i in range(12):
            for side in (-1, 1):
                self.poly(rect(-21+i*3.9, side*18.6, 2.2, 1.9), lit(stone, .35), INK, .35)
        for i in range(9):
            for side in (-1, 1):
                self.poly(rect(side*22.6, -14+i*3.6, 1.9, 2.1), lit(stone, .35), INK, .35)
        self.lift(rect(0, 0, 40, 32), 1)
        self.poly(rect(0, 0, 40, 32), mix(self.mood.paper, self.style.stone, .4), INK, .7)
        self.square_tower(-6, -4, 17, 22, 0, banner=True)
        self.house(11, -9, 13, 8, 0)
        self.house(12, 7, 15, 8, pi/2)
        for x in (-23, 23):
            for y in (-19, 19):
                self.round_tower(x, y, 5.6, 18, self.style.roofs[0] if self.style.wall != "bastion" else None)
        self.crates(-3, 11, 7, 2)
        self.crowd(1, 9, 8, 4, 9)

    def foundry(self):
        soot = mix(mix(self.mood.paper, self.style.stone, .5), "#5a4a42", .30)
        self.pave(False, soot)
        self.house(-11, -9, 19, 11, 0)
        for x, y in ((6, -10), (15, -10)):
            self.block(ellipse_points(x, y, 4.2, 4.2, 12), "#8b6a55", 15)
            self.lift(ellipse_points(x, y, 2.4, 2.4, 10), 11)
            for r, tone in ((2.4, "#8a2f16"), (1.8, "#e8782a"), (1.0, "#ffd36a")):
                self.oval(x, y, r, r, tone, INK if r > 2 else None, 12, .4)
        self.block(rect(4, 5, 13, 3), "#4a3a34", 1.4, .5)       # running metal in its channel
        self.poly(rect(4, 5, 11.6, 1.3), "#f0862e")
        self.poly(rect(4, 5, 11, .5), "#ffe08a")
        self.cone(ellipse_points(-14, 8, 6, 4.6, 11), "#4c4643", 5, ribs=False)
        self.cone(ellipse_points(16, 9, 4.6, 3.8, 10), "#6b5a4e", 4, ribs=False)
        for x in (-3, 1.4):
            self.block(rect(x, 11.5, 2.4, 1.3), "#50565c", 2.2, .4)
        self.crates(-3, 0, 5, 1.8)
        self.crowd(3, 9, 9, 3, 9)

    def granary(self):
        self.pave()
        self.house(-10, -9, 22, 9, 0, self.style.roofs[1], None, 9)
        self.house(-10, 3, 22, 9, 0, self.style.roofs[1], None, 9)
        for x, y in ((8, -9), (17, -9), (8, 1), (17, 1)):
            self.block(ellipse_points(x, y, 4, 4, 14), "#d9c094", 9)
            self.stacked = True
            self.cone(ellipse_points(x, y, 4.4, 4.3, 14), STRAW, 5)
            self.stacked = False
        f = self.fx
        for _ in range(17):
            x, y = f.uniform(-19, 4), f.uniform(10, 14)
            self.block(ellipse_points(x, y, 1.2, 1.0, 8), "#e6d3a4", 1.6, .35)
        self.cart(11, 11.4, 0, STRAW)
        self.beast(17, 11.4, 0, .85)
        self.crowd(3, 12, 6, 2, 6)

    def mill(self):
        self.pave(False, mix(self.mood.paper, self.style.stone, .3))
        self.house(9, 4, 16, 10, 0)
        self.zoom, self.focus = .84, (-6, -4)
        self.windmill(-6, -4)
        self.zoom = 1
        self.block(ellipse_points(-11, 11, 4, 3.4, 14), "#b7a78e", 2)
        self.oval(-11, 11, 2.6, 2.2, "#e8d5a2", INK, 12, .4)
        self.beast(-5.6, 12.4, 2.4, .8)
        for _ in range(9):
            self.block(ellipse_points(self.fx.uniform(2, 16), self.fx.uniform(12, 14.6), 1.1, .9, 8), "#efe0b8", 1.5, .35)
        self.crowd(3, 10, 5, 1.6, 4)

    # -- outside the walls ----------------------------------------------------
    def slum(self):
        f = self.fx
        self.earth(27, 20, mix(self.mood.paper, "#a98862", .30))
        placed = []
        for _ in range(900):
            x, y = f.uniform(-27, 27), f.uniform(-19, 19)
            if (x/27)**2+(y/19)**2 > .86 or any(hypot(x-a, y-b) < 5.6 for a, b in placed) or abs(y-4*sin(x*.14)) < 1.7:
                continue
            placed.append((x, y))
        for x, y in placed:
            self.house(x, y, f.uniform(5.2, 8), f.uniform(4.4, 6), f.uniform(-.6, .6),
                       f.choice((WOOD, "#a08a72", "#8d7a63", *self.style.roofs)), f.choice(("gable", "flat", "gable")), f.uniform(3.4, 5))
        for _ in range(5):
            x = f.uniform(-22, 16)
            y = 4*sin(x*.14)+f.uniform(-2, 2)
            self.line([(x, y-2), (x+5, y+1)], INK, .25)
            for i in range(3):
                self.poly(rect(x+1+i*1.5, y-1+i*.8, 1, 1.4), f.choice(("#efe6d2", "#b5533c", "#56708a")), INK, .2)
        for i in range(-24, 25, 5):
            self.crowd(i, 4*sin(i*.14), 2, 1, 2)
        self.crates(0, 0, 9, 11)

    def earthworks(self):
        """A star of banked earth, staked and ditched."""
        green = mix(self.mood.paper, self.foliage(), .55)
        soil = "#a5835a"
        def star(k):
            return [(x*k, y*k) for i in range(10) for x, y in [ellipse_points(0, 0, *((28, 23) if i % 2 == 0 else (18, 15)), 10, -pi/2)[i]]]
        self.ground(star(1.06), mix(soil, INK, .42), INK, .6)
        self.lift(star(.92), 6)
        self.poly(star(.92), green, INK, .8)
        self.lift(star(.70), 2)
        self.poly(star(.70), mix(self.mood.paper, soil, .45), INK, .6)
        edge = star(.99)
        for a, b in zip(edge, edge[1:]+edge[:1]):
            for i in range(5):
                t = (i+.5)/5
                x, y = a[0]+(b[0]-a[0])*t, a[1]+(b[1]-a[1])*t
                d = hypot(x, y)
                self.lift_line([(x, y), (x+2.4*x/d, y+2.4*y/d)], 4, .6)
                self.line([(x, y), (x+2.4*x/d, y+2.4*y/d)], INK, .9)
                self.line([(x, y), (x+2.2*x/d, y+2.2*y/d)], WOOD, .5)
        self.square_tower(0, -1, 8, 14, .2, WOOD, True)
        self.tent(-8, 4, 6, self.style.roofs[0])
        self.tent(8, 4, 6, self.style.roofs[1])
        self.crowd(0, 7, 6, 2, 7)

    def aqueduct(self):
        side = self.work.key.rsplit("_", 1)[1]
        stone = lit(mix(self.style.stone, self.mood.paper, .3), .1)
        length = 232 if side in ("up", "down") else 316
        def at(u, v):
            # u runs from the source toward the city
            return {"left": (u-length/2, v), "right": (length/2-u, v), "up": (v, length/2-u),
                    "down": (v, u-length/2)}[side]
        def slab(u, v, du, dv):
            return [at(u+a*du/2, v+b*dv/2) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        for i in range(int(length/11)):                 # piers, wider than the channel they carry
            self.block(slab(7+i*11, 0, 4.4, 11), lit(stone, -.10), 9, .6)
        for i in range(int(length/11)):                 # sunlight falls through the open arches
            self.height_pen.polygon(self.pixels(slab(12.5+i*11, 0, 7, 7.4)), fill=66)
        self.poly(slab(length/2, 0, length, 7.6), stone, INK, .8)
        for i in range(int(length/4.5)):
            self.line([at(i*4.5, -3.6), at(i*4.5, 3.6)], mix(stone, INK, .28), .25)
        self.height_pen.polygon(self.pixels(slab(length/2, 0, length, 7.6)), fill=78)
        for i in range(int(length/11)):
            self.height_pen.polygon(self.pixels(slab(12.5+i*11, 2.9, 6, 1.8)), fill=0)
        self.poly(slab(length/2, 0, length, 3), self.mood.shallow, INK, .5)
        self.poly(slab(length/2, -.5, length, .7), mix(self.mood.shallow, (255, 255, 255), .5))
        self.solid_pen.polygon(self.pixels(slab(length/2, 0, length, 7.6)), fill=255)
        x, y = at(length-9, 0)                          # the water castle that feeds the fountains
        self.square_tower(x, y, 18, 15, 0)
        self.stacked = True
        self.oval(x, y, 5, 5, self.mood.shallow, INK, 14, .6)
        self.stacked = False

    def shipyard(self):
        """Slips and a mast shed on a timber deck over the water. Only its landward edge meets the shore."""
        flip = -1 if self.work.key.endswith("right") else 1
        f, deck = self.fx, mix(WOOD, self.mood.paper, .2)
        w, h = self.work.lot

        def at(points):
            return [(flip*x, y) for x, y in points]

        for y in range(-24, 25, 6):                     # piles under the outer edge
            self.block(ellipse_points(flip*-7, y, 1.5, 1.5, 8), INK, 1.4)
        platform = at([(-7, -h/2+1), (w/2, -h/2+1), (w/2, h/2-1), (-7, h/2-1)])
        self.lift(platform, 3)
        self.ground(platform, mix(deck, self.mood.paper, .18), INK, .8)
        for i in range(17):
            self.line(at([(-7, -23+i*2.9), (w/2, -23+i*2.9)]), mix(deck, INK, .3), .25)
        for y, done in ((-15, .45), (3, .9)):
            slip = at([(-32, y-6), (22, y-6.5), (22, y+6.5), (-32, y+6)])
            self.ground(slip, deck, INK, .7)
            for i in range(17):
                self.line(at([(-31+i*3.2, y-6), (-31+i*3.2, y+6)]), mix(deck, INK, .4), .25)
            hull = [(flip*(u*17-5), y+v*5) for u, v in ((-1, 0), (-.7, -.75), (0, -1), (.7, -.8), (1, 0), (.7, .8), (0, 1), (-.7, .75))]
            self.lift(hull, 5)
            self.poly(hull, "#c59d6b" if done > .8 else mix(deck, INK, .25), INK, .8)
            for i in range(11):
                u = -.85+i*.17
                span = 5*(1-abs(u)**2.4)
                self.line([(flip*(u*17-5), y-span), (flip*(u*17-5), y+span)], INK if done < .8 else "#8d6a48", .55)
            self.line(at([(-22, y), (12, y)]), INK, .9)
        self.block(ellipse_points(flip*19, -6, 3.6, 3.6, 10), WOOD, 9)
        self.height_pen.line(self.pixels(at([(20, -6), (2, -9)])), fill=96, width=7)
        self.line(at([(21, -5.6), (2, -9)]), INK, 1.6)
        self.line(at([(21, -5.6), (2, -9)]), WOOD, .9)
        self.house(flip*11, 17, 30, 10, 0, None, None, 10)
        for i in range(5):
            self.block(rect(flip*27, -20+i*1.7, 9, 1.4), lit(WOOD, .1*(i % 3)), 2+i*.3, .35)
        self.crates(flip*28, 6, 6, 2.2)
        self.crowd(flip*8, 10.4, 14, 1.4, 13)
        f.random()

    def cove(self):
        """Open water coming in from the edge of the sheet, for a port whose map has no coast of its own.

        The harbor stands on it: quay, piers and ships over the water, warehouses and crane on the bank."""
        flip = -1 if self.work.key.endswith("right") else 1
        f = self.fx
        stone, deck = mix(self.style.stone, self.mood.paper, .3), mix(WOOD, self.mood.paper, .25)

        def bank(y):
            wash = 0 if abs(y) < 50 else 2.2*sin(y*.31)+1.6*sin(y*.83)
            return -104+158*max(0, 1-abs(y/90)**3.6)+wash

        def at(points):
            return [(flip*x, y) for x, y in points]

        ys = [y/2 for y in range(-180, 181, 5)]
        water = at([(-170, -90), *((bank(y), y) for y in ys), (-170, 90)])
        rows, columns = (n//4 for n in np.array(self.image).shape[:2])
        self.grain = noise(5, (rows, columns), 70)*.6 + noise(6, (rows, columns), 16)*.4
        self.flood(water)
        self.solid_pen.polygon(self.pixels(water), fill=255)
        self.line(at([(bank(y), y) for y in ys]), INK, .8)
        ripple = mix(self.mood.shallow, (255, 255, 255), .25)
        for _ in range(70):
            y = f.uniform(-80, 80)
            x, w = bank(y)-f.uniform(14, 120), f.uniform(4, 12)
            self.line(at([(x+i*w/4, y+.9*sin(i*1.6)) for i in range(5)]), ripple, .35)
        edge = [(bank(y), y) for y in range(-46, 47, 4)]
        quay = at([(x-4, y) for x, y in edge]+[(x+7, y) for x, y in reversed(edge)])
        self.lift(quay, 2.4)
        self.ground(quay, stone, INK, .9)
        for x, y in edge:
            self.line(at([(x-4, y), (x+7, y)]), mix(stone, INK, .35), .3)
        for y, length in ((-34, 44), (-8, 62), (17, 52), (39, 36)):
            x = bank(y)+1
            pier = rect(flip*(x-length/2), y, length, 7.6)
            self.lift(pier, 3.2)
            self.poly(pier, deck, INK, .8)
            for i in range(int(length/2.6)):
                self.line(at([(x-i*2.6, y-3.8), (x-i*2.6, y+3.8)]), mix(deck, INK, .5), .3)
            for i in range(4, int(length), 11):
                for side in (-1, 1):
                    self.dot(flip*(x-i), y+side*4.2, .8, INK)
            self.crates(flip*(x-length*.5), y, 3, 3)
            self.crowd(flip*(x-length*.4), y, length*.3, 1.8, 5)
            for side, size in ((-1, 25), (1, 19)):
                if f.random() < .8:
                    self.boat(flip*(x-length*f.uniform(.55, .9)), y+side*(5+size*.17), size, f.uniform(-.08, .08))
        for x, y, size, a in ((-72, -44, 34, 2.4), (-62, 52, 28, .5), (-40, -58, 15, 1.1), (-24, 62, 13, 2.8)):
            self.boat(flip*x, y, size, a)
        for y in (-32, -12, 9, 30):
            self.house(flip*(bank(y)+18), y, 13, 17, 0, None, None, 10)
        x = bank(-22)+4
        self.block(ellipse_points(flip*x, -21, 3.8, 3.8, 10), WOOD, 9)
        self.height_pen.line(self.pixels(at([(x+3, -21), (x-15, -24)])), fill=90, width=7)
        self.line(at([(x+4, -20.6), (x-15, -24)]), INK, 1.6)
        self.line(at([(x+4, -20.6), (x-15, -24)]), WOOD, .9)
        self.crates(flip*(bank(0)+2), 1, 7, 6)
        self.crowd(flip*(bank(0)+3), 0, 3, 34, 16)

    def basin(self):
        """A dug harbor for a port whose sea lies off the edge of the map."""
        stone = mix(self.style.stone, self.mood.paper, .3)
        self.ground(ellipse_points(0, 0, 35, 26, 32), stone, INK, .8)
        self.lift(ellipse_points(0, 0, 35, 26, 32), 2.4)
        self.lift(ellipse_points(0, 0, 28, 19.5, 32), 0)
        for k, t in ((1, .15), (.86, .45), (.66, .8)):
            self.oval(0, 0, 28*k, 19.5*k, mix(self.mood.shallow, self.mood.deep, t), INK if k == 1 else None, 32, .8)
        for i in range(16):                             # ship sheds radiate around the quay
            a = i*2*pi/16
            if i not in (0, 8):
                self.house(31.4*cos(a), 22.6*sin(a), 6.4, 5, atan2(22.6*sin(a), 31.4*cos(a)), None, "gable", 5)
        self.block(ellipse_points(0, 0, 7, 5.6, 14), stone, 3)
        self.round_tower(0, -.4, 3.2, 14, self.style.roofs[0], True)
        for x, y, s, a in ((-16, -4, 15, .5), (15, 6, 18, -.4), (3, 12, 12, .1), (12, -9, 11, 2.7), (-13, 8, 10, 1.2)):
            self.boat(x, y, s, a)
        self.crowd(0, 24, 9, .8, 8)

    def suburb(self):
        """Compact street frontage with rear yards and a small public space."""
        f = self.fx
        second = self.work.key.endswith("2")
        lane = [(x, (3 if second else -2)*sin(x*.055+second)) for x in range(-36, 37, 4)]
        pale = mix(self.mood.paper, (255, 248, 224), .42)
        court_x = -13 if second else 15
        cross = [(court_x, -22), (court_x+2, 0), (court_x-2, 22)]
        for path, width in ((lane, 6), (cross, 4)):
            self.solid_pen.line(self.pixels(path), fill=255, width=width*SCALE)
            self.line(path, pale, width)
        self.ground(ellipse_points(court_x+3, 0, 7, 5, 18), mix(pale, self.style.stone, .25), None)

        for side in (-1, 1):
            for x in (-30, -20, -10, 0, 10, 20, 30):
                if abs(x-court_x) < 7:
                    continue
                y = (3 if second else -2)*sin(x*.055+second)
                self.house(x+f.uniform(-.6, .6), y+side*8.5, f.uniform(7.2, 9), f.uniform(6.5, 8),
                           f.uniform(-.09, .09))
                if abs(x-court_x) < 13 or x in (-30, 30):
                    self.crates(x, y+side*14, 2, 1.4)
                elif f.random() < .72:
                    self.house(x+f.uniform(-1, 1), y+side*17, f.uniform(6, 8), f.uniform(5, 6), f.uniform(-.14, .14))
                else:
                    self.plant(x, y+side*17, 3, "leafy")
        self.crowd(court_x+3, 0, 5, 2, 5)
        self.cart(-6, lane[7][1], 0)

    # -- settlements ----------------------------------------------------------
    def barracks(self):
        self.pave(False, mix(self.mood.paper, "#c79f6a", .3))
        self.fence(rect(0, 0, 56, 40))
        for y in (-12, 0, 12):
            self.house(-10, y, 32, 8, 0, self.style.roofs[0])
        for row in range(4):
            for file in range(5):
                self.person(12+file*2.6, -6+row*2.8)
        self.square_tower(20, 12, 8, 14, 0, banner=True)

    def estate(self):
        self.pave(False, mix(self.mood.paper, self.foliage(), .30))
        self.house(-20, -14, 28, 12, 0, self.style.roofs[0], None, 10)
        self.house(-31, 2, 18, 9, pi/2)
        self.fence(rect(-14, 6, 20, 16))
        for _ in range(6):
            self.beast(-14+self.fx.uniform(-7, 7), 6+self.fx.uniform(-5, 5), self.fx.uniform(0, 6), .7)
        for row in range(11):
            for i in range(13):
                x, y = 5+i*2.5, -20+row*4
                self.lift(ellipse_points(x, y, 1.2, 1, 6), 1.7)
                self.oval(x, y, 1.35, 1.05, mix(self.style.green, "#5f7a3e", .5), INK, 7, .28)
        self.crowd(20, 2, 14, 18, 14)
        for i in range(5):
            self.house(-32+i*9, 21, 6.4, 5, 0, WOOD, "gable", 4)

    def mine(self):
        rock = mix(self.style.stone, "#8f8a80", .4)
        self.earth(27, 20, mix(self.mood.paper, rock, .4))
        for x, y, r in ((-15, -10, 12), (3, -13, 11), (17, -8, 9)):
            self.crag(x, y, r, r*1.1)
        for x in (-8, 9):
            self.block(rect(x, 1, 8, 5), WOOD, 6, .8)
            self.poly(rect(x, 1.6, 5, 3.2), INK)
            self.line([(x, 4), (x+3, 15)], mix(WOOD, INK, .4), 1.5)
        self.cone(ellipse_points(17, 10, 6, 4.6, 11), rock, 5, ribs=False)
        self.cart(0, 11, .4, "#c0a35a")
        self.house(-17, 12, 12, 7, 0, WOOD)
        self.crowd(2, 11, 12, 4, 13)

    def farms(self):
        self.earth(45, 31, mix(self.mood.paper, self.foliage(), .22))
        self.fields(-14, -4, .60)
        self.solid_pen.polygon(self.pixels(ellipse_points(0, 0, 44, 30, 30)), fill=255)
        self.zoom, self.focus = .95, (26, 4)
        self.farmstead(26, 4)
        self.zoom = 1
        for i in range(3):
            self.haystack(22+i*7, -18, 3)

    def hillfort(self):
        ring = ellipse_points(0, 0, 29, 24, 26)
        green = mix(self.mood.paper, self.foliage(), .5)
        self.ground(ring, green, None)
        self.lift(ring, 4)
        self.poly(ring, green, INK, .7)
        inner = ellipse_points(0, 0, 22, 17.5, 26)
        for x, y in ellipse_points(0, 0, 24.5, 19.8, 62):
            self.stacked = True
            self.lift(ellipse_points(x, y, 1.2, 1.2, 6), 6)
            self.stacked = False
            self.dot(x, y, 1.45, INK)
            self.dot(x, y, 1.05, WOOD)
        self.poly(inner, mix(self.mood.paper, "#c79f6a", .3), INK, .4)
        self.house(0, -2, 20, 9, .1, self.style.roofs[0], None, 11)
        for i in range(8):
            a = i*pi/4+.35
            self.house(15*cos(a), 11.5*sin(a), 7.4, 6.4, a, None, "round", 7)
        self.flag(-8, -3)
        self.crowd(0, 6, 7, 2, 8)

    def legation(self):
        self.pave()
        self.wall_round(42, 32, 4, 10)
        self.house(0, -7, 28, 10, 0, self.style.roofs[0], None, 10)
        self.columns([(x, .4) for x in range(-10, 11, 4)], 6, 1)
        for x in (-15, 15):
            self.flag(x, 10)
        self.beast(-9, 9, 0, .9)
        self.crowd(3, 9, 7, 3, 9)

    # -- output ---------------------------------------------------------------
    def cut(self):
        """Light the cutout and return it with a soft shadow outside its solid parts."""
        sheet = np.array(self.image)
        full = (sheet.shape[1], sheet.shape[0])
        shadow, contact = (cv2.resize(layer, full) for layer in self.cast_shadows())
        solid = np.maximum(np.array(self.solid), (np.array(self.heights) > 5).astype(np.uint8)*255)
        amount = cv2.merge([cv2.convertScaleAbs(shadow, alpha=.82)]*3)
        tint = np.empty_like(sheet)
        tint[:] = self.mood.shadow
        dark = cv2.multiply(sheet, tint, scale=1/255)
        sheet = cv2.add(cv2.multiply(sheet, 255-amount, scale=1/255), cv2.multiply(dark, amount, scale=1/255))
        sheet = cv2.subtract(sheet, cv2.merge([cv2.convertScaleAbs(contact, alpha=.7)]*3))
        grade = np.array(self.mood.grade, np.float32)/255*1.03
        sheet = np.clip(sheet*grade, 0, 255)
        inside = (solid > 0)[..., None]
        alpha = np.where(inside[..., 0], 1, shadow/255*.52).astype(np.float32)
        color = np.where(inside, sheet, np.array((26, 28, 58), np.float32)).astype(np.float32)
        return color, alpha

    def shrink(self, scale):
        color, alpha = self.cutout
        size = tuple(-(-round(n*scale)//4)*4 for n in self.size)
        # Shrink premultiplied, so pale paper never bleeds into the shadow's edge.
        soft = cv2.resize(alpha, size, interpolation=cv2.INTER_AREA)
        tone = cv2.resize(color*alpha[..., None], size, interpolation=cv2.INTER_AREA)/np.maximum(soft, 1e-3)[..., None]
        return Image.fromarray(np.dstack([np.clip(tone, 0, 255), soft*255]).astype(np.uint8), "RGBA")

    def draw_work(self):
        self.raise_work()
        self.cutout = self.cut()
        return self
