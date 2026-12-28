"""Everything a bird would notice: farms, ruins, ships, towers, herds and stranger things.

Each feature draws itself around a center point in local space. FEATURES gives
its footprint radius; LAND_FEATURES says which countryside it belongs to.
"""
from math import atan2, cos, hypot, pi, sin

from atlas_plots import inside
from sunlit_ink import INK, MOODS, ellipse_points, lit, mix, rect, rgb, road_distance

WOOD, STRAW, CANVAS, BONE = "#a98a62", "#e2c077", "#f2e6c6", "#efe6cf"

FEATURES = {
    "farmstead": 26, "windmill": 17, "watchtower": 15, "haystacks": 22, "paddock": 25, "camp": 25,
    "standing_stones": 23, "ruin": 28, "graveyard": 21, "lumber_camp": 25, "quarry": 27, "shrine": 18,
    "pond": 25, "wizard_tower": 21, "dragon_bones": 40, "inn": 28, "beehives": 15, "mushroom_ring": 21,
    "crystals": 19, "oasis": 36, "yurts": 28, "herd": 28, "barrow": 21, "vineyard": 33, "caravan": 27,
    "hermit_tree": 25, "tilt_yard": 28, "crags": 30, "lava_cracks": 34, "steam_vents": 19, "reed_pools": 30,
    "frozen_pond": 29, "giant_statue": 20, "charcoal_kilns": 18, "roadside_well": 14,
}
COMMON = ("farmstead", "windmill", "watchtower", "haystacks", "paddock", "camp", "ruin", "graveyard", "shrine",
          "inn", "beehives", "caravan", "wizard_tower", "standing_stones", "tilt_yard", "pond", "roadside_well")
LAND_FEATURES = {
    "plain": (*COMMON, "vineyard", "vineyard", "barrow", "giant_statue"),
    "grove": ("hermit_tree", "hermit_tree", "mushroom_ring", "standing_stones", "pond", "shrine", "ruin",
              "beehives", "wizard_tower", "camp", "watchtower", "roadside_well", "crystals"),
    "jungle": ("ruin", "ruin", "giant_statue", "reed_pools", "pond", "camp", "hermit_tree", "dragon_bones",
               "shrine", "mushroom_ring", "watchtower", "standing_stones"),
    "taiga": ("lumber_camp", "lumber_camp", "charcoal_kilns", "watchtower", "camp", "barrow", "standing_stones",
              "herd", "farmstead", "inn", "graveyard", "ruin", "pond"),
    "snow": ("frozen_pond", "lumber_camp", "camp", "barrow", "watchtower", "standing_stones", "herd", "farmstead",
             "charcoal_kilns", "ruin", "dragon_bones", "crystals"),
    "stone": ("quarry", "quarry", "crags", "crags", "watchtower", "ruin", "farmstead", "herd", "crystals", "shrine",
              "wizard_tower", "charcoal_kilns", "camp", "giant_statue", "barrow"),
    "dunes": ("oasis", "caravan", "caravan", "ruin", "giant_statue", "dragon_bones", "camp", "yurts", "shrine",
              "watchtower", "roadside_well", "crags"),
    "scrub": ("yurts", "herd", "herd", "barrow", "caravan", "camp", "paddock", "standing_stones", "tilt_yard",
              "watchtower", "haystacks", "roadside_well", "ruin", "pond"),
    "fungi": ("mushroom_ring", "mushroom_ring", "hermit_tree", "pond", "ruin", "shrine", "wizard_tower",
              "charcoal_kilns", "farmstead", "standing_stones", "crystals"),
    "marsh": ("reed_pools", "reed_pools", "reed_pools", "shrine", "ruin", "hermit_tree", "camp", "watchtower",
              "barrow", "mushroom_ring", "beehives"),
    "cavern": ("crystals", "crystals", "crystals", "mushroom_ring", "crags", "crags", "quarry", "camp", "ruin",
               "standing_stones", "giant_statue"),
    "caldera": ("lava_cracks", "lava_cracks", "steam_vents", "steam_vents", "crags", "quarry", "ruin",
                "dragon_bones", "charcoal_kilns", "watchtower"),
}
CROP_LANDS = {"fields": 5, "gardens": 5, "orchards": 5, "flood_fields": 5, "flood_plain": 5, "forest_harbor": 1, "river": 4, "canals": 4, "harbor": 3,
              "lake": 3, "salt_harbor": 4, "grassland": 1, "groves": 1, "scrub": 2, "conifers": 2,
              "taiga_harbor": 1, "outcrops": 2, "alpine": 1, "fungi": 2, "pass": 1, "mountain_harbor": 1, "dunes": 1}


ZOOM = 1.32               # countryside features are drawn a little larger than life
SINGULAR = {"wizard_tower", "dragon_bones", "giant_statue", "tilt_yard", "standing_stones", "inn", "hermit_tree",
            "windmill", "shrine", "graveyard", "oasis", "mushroom_ring", "barrow", "ruin", "pond"}


class Scenery:
    """Mixed into AtlasDrawing. Uses its wall, roads, shore and drawing pen."""

    # -- finding room -------------------------------------------------------
    def on_sheet(self, x, y, r):
        px, py = self.point(x, y)
        if not (r*.7 < px < 1200-r*.7 and r*.7 < py < 780-r*.7):
            return False
        return hypot(px-1095, py-82) > r+36 and not (px > 1020-r and py > 716-r)

    def open_ground(self, x, y, r):
        if not self.on_sheet(x, y, r) or self.inside(x, y):
            return False
        if any(hypot(x-a, y-b) < r+c for a, b, c in self.taken):
            return False
        border = self.wall_path() or self.wall
        if any(road_distance(x, y, a, b) < r+15 for a, b in zip(border, border[1:])):
            return False
        lane = self.approach()
        if any(road_distance(x, y, a, b) < r+10 for a, b in zip(lane, lane[1:])):
            return False
        return self.dry(x, y, r)

    def dry(self, x, y, r):
        landscape = self.style.landscape
        if self.inlet and (inside(x, y, self.inlet) or any(
                road_distance(x, y, a, b) < r+5 for a, b in zip(self.inlet, self.inlet[1:]) if a != b)):
            return False
        if self.harbor():
            return x-r > self.harbor_shore(y)+8
        if self.riverside():
            bank = self.river_bank(y)
            return x-r > bank+8 or x+r < bank-72
        if landscape == "canals":
            return not (y > 235 or x < -270 and y < -165 or abs(x+302) < r+14)
        return True

    def spot(self, r, tries=90):
        for _ in range(tries):
            x, y = self.fx.uniform(-600, 600), self.fx.uniform(-400, 400)
            if self.open_ground(x, y, r):
                self.taken.append((x, y, r))
                return x, y
        return None

    def farms(self):
        return CROP_LANDS.get(self.style.landscape, 0)

    def countryside(self):
        """Fields, then curiosities, then copses in whatever room remains."""
        landscape, f = self.style.landscape, self.fx
        self.ridges()
        for _ in range(self.farms()):
            place = self.spot(62) or self.spot(46)
            if place:
                self.fields(*place, 1 if self.taken[-1][2] > 50 else .72)
        pool = list(LAND_FEATURES[self.mood_name])
        f.shuffle(pool)
        drawn = 0
        for name in dict.fromkeys(pool + pool[:4]):
            if self.feature(name):
                drawn += 1
            if drawn == 11:
                break
        for name in dict.fromkeys(pool):           # smaller gaps take repeats of the most local features
            if name not in SINGULAR and f.random() < .5:
                self.feature(name, 40)
        sizes = (3.5, 5, 7, 9, 11.5)
        for _ in range(self.mood.copses):
            cx, cy = f.uniform(-620, 620), f.uniform(-415, 415)
            for _ in range(f.choice((1, 2, 4, 7))):
                x, y, r = f.gauss(cx, 15), f.gauss(cy, 12), f.choice(sizes)
                if self.tree_room(x, y, r):
                    self.plant(x, y, r)
        for _ in range(260):
            x, y = f.uniform(-620, 620), f.uniform(-415, 415)
            if self.tree_room(x, y, 2):
                self.tuft(x, y)

    def feature(self, name, tries=90):
        place = self.spot(FEATURES[name]*ZOOM, tries)
        if place:
            self.zoom, self.focus = ZOOM, place
            getattr(self, name)(*place)
            self.zoom = 1
        return place

    def tree_room(self, x, y, r):
        if self.inside(x, y) or any(hypot(x-a, y-b) < r+c*.86 for a, b, c in self.taken):
            return False
        px, py = self.point(x, y)
        if hypot(px-1095, py-82) < r+46 or px > 1025-r and py > 720-r:
            return False
        border, lane = self.wall_path() or self.wall, self.approach()
        return (self.dry(x, y, r) and all(road_distance(x, y, a, b) > r+9 for a, b in zip(border, border[1:]))
                and all(road_distance(x, y, a, b) > r+8 for a, b in zip(lane, lane[1:])))

    def tuft(self, x, y):
        ink = mix(self.mood.paper, INK, .55)
        for d in (-1.6, 0, 1.6):
            self.line([(x+d*.5, y+1.4), (x+d, y-self.fx.uniform(1, 3))], ink, .32)

    # -- small parts --------------------------------------------------------
    def person(self, x, y):
        self.height_pen.polygon(self.pixels(rect(x, y, 1, 1)), fill=round((self.height_at(x, y)+2.4)*6))
        self.dot(x, y, .82, INK)
        self.dot(x, y, .55, self.fx.choice(("#b5533c", "#e9dcbb", "#56708a", "#8a9a5b", "#d1a04a", "#7a5a72", "#efe6d2")))

    def crowd(self, x, y, rx, ry, count):
        for _ in range(count):
            a, d = self.fx.uniform(0, 2*pi), self.fx.random()**.6
            self.person(x+rx*d*cos(a), y+ry*d*sin(a))

    def crates(self, x, y, count, spread=5):
        f = self.fx
        for _ in range(count):
            cx, cy = x+f.gauss(0, spread), y+f.gauss(0, spread*.7)
            if f.random() < .35:
                self.lift(ellipse_points(cx, cy, 1.1, 1.1, 8), 2)
                self.oval(cx, cy, 1.1, 1.1, mix(WOOD, INK, .1), INK, 9, .4)
                self.oval(cx, cy, .6, .6, mix(WOOD, CANVAS, .4), None, 8)
            else:
                size = f.uniform(1.6, 2.7)
                self.block(rect(cx, cy, size, size*.85, f.random()), mix(WOOD, CANVAS, f.uniform(0, .5)), 1.9, .4)

    def cart(self, x, y, a, load=None):
        self.block(rect(x, y, 6.2, 3.2, a), WOOD, 2, .5)
        self.poly(rect(x, y, 4.6, 2.0, a), load or self.fx.choice((STRAW, CANVAS, "#8e6a49", "#9fae73")))
        for u in (-1.5, 1.5):
            for v in (-2.1, 2.1):
                self.line([(x+(u-1)*cos(a)-v*sin(a), y+(u-1)*sin(a)+v*cos(a)),
                           (x+(u+1)*cos(a)-v*sin(a), y+(u+1)*sin(a)+v*cos(a))], INK, .7)

    def beast(self, x, y, a, size=1, color=None):
        color = color or self.fx.choice(("#8b6547", "#efe3cb", "#5f4c3e", "#b98f64"))
        body = [(x+u*cos(a)-v*sin(a), y+u*sin(a)+v*cos(a)) for u, v in ellipse_points(0, 0, 2.5*size, 1.25*size, 9)]
        self.block(body, color, 2.4*size, .4)
        self.dot(x+3*size*cos(a), y+3*size*sin(a), .85*size, INK)
        self.dot(x+3*size*cos(a), y+3*size*sin(a), .55*size, color)

    def tent(self, x, y, size, color, a=0):
        ring = rect(x, y, size, size*.8, a)
        self.cone(ring, mix(color, CANVAS, .25), size*.6, ribs=False)
        for corner in ring:
            self.line([(x, y), corner], INK, .3)

    def flag(self, x, y, color=None):
        top = self.height_at(x, y)
        color = rgb(color or self.style.roofs[0])
        vivid = mix(color, (214, 60, 48) if color[0] > color[2]+24 else (62, 84, 190), .45)
        self.height_pen.line(self.pixels([(x, y), (x+11, y-2.4)]), fill=min(255, round((top+5)*6)), width=10)
        self.poly([(x, y-2.1), (x+6, y-4), (x+13, y-3), (x+10.4, y-.7), (x+13, y+1.8), (x+6, y+.9), (x, y+1.7)], vivid, INK, .5)
        self.line([(x+.4, y-.2), (x+6, y-1.6), (x+10.2, y-.8)], CANVAS, .9)
        self.dot(x, y, 1, INK)

    def fence(self, points, closed=True):
        points = list(points) + ([points[0]] if closed else [])
        self.lift_line(points, 2, .8)
        self.line(points, mix(WOOD, INK, .35), .55)
        for a, b in zip(points, points[1:]):
            for i in range(max(1, int(hypot(b[0]-a[0], b[1]-a[1])/4))):
                t = i/max(1, int(hypot(b[0]-a[0], b[1]-a[1])/4))
                self.dot(a[0]+(b[0]-a[0])*t, a[1]+(b[1]-a[1])*t, .5, INK)

    def round_tower(self, x, y, r, height, roof=None, banner=False):
        stone = mix(self.style.stone, self.mood.paper, .25)
        self.block(ellipse_points(x, y, r, r, 16), stone, height, 1)
        if roof:
            base, self.stacked = self.stacked, True
            self.cone(ellipse_points(x, y, r*.86, r*.86, 14), self.fade(roof), r*.9)
            self.stacked = base
        else:
            for px, py in ellipse_points(x, y, r*.86, r*.86, 10):
                self.poly(rect(px, py, r*.26, r*.26, atan2(py-y, px-x)), lit(stone, .35), INK, .35)
            self.oval(x, y, r*.6, r*.6, lit(stone, -.18), INK, 14, .5)
        if banner:
            self.flag(x, y)

    def square_tower(self, x, y, size, height, angle=0, color=None, banner=False):
        stone = color or mix(self.style.stone, self.mood.paper, .25)
        self.block(rect(x, y, size, size, angle), stone, height, 1)
        self.poly(rect(x, y, size*.62, size*.62, angle), lit(stone, -.20), INK, .5)
        for i in range(4):
            for t in (-.4, 0, .4):
                u, v = ((t, -.43), (.43, t), (t, .43), (-.43, t))[i]
                px = x+(u*cos(angle)-v*sin(angle))*size
                py = y+(u*sin(angle)+v*cos(angle))*size
                self.poly(rect(px, py, size*.17, size*.17, angle), lit(stone, .35), INK, .3)
        if banner:
            self.flag(x, y)

    def boat(self, x, y, length, a, masts=None):
        f, beam = self.fx, length*(.27 if length > 16 else .33)

        def p(u, v):
            return x+u*length*cos(a)-v*beam*sin(a), y+u*length*sin(a)+v*beam*cos(a)

        hull = [(-.5, 0), (-.40, -.40), (-.05, -.5), (.25, -.36), (.5, 0), (.25, .36), (-.05, .5), (-.40, .40)]
        wake = mix(self.mood.shallow, (255, 255, 255), .45)
        for side in (-1, 1):
            self.line([p(-.45, side*.3), p(-.75, side*.55), p(-1.0, side*.95)], wake, .5)
        self.lift([p(*q) for q in hull], 2.6)
        self.poly([p(*q) for q in hull], "#c59d6b", INK, .7)
        self.poly([p(u*.8, v*.66) for u, v in hull], "#8d6a48", INK, .35)
        for u in (-.22, 0, .2):
            self.line([p(u, -.33), p(u, .33)], "#d8b888", .8)
        masts = masts if masts is not None else (0 if length < 18 else 1 if length < 34 else 2)
        cloth = f.choice((CANVAS, CANVAS, "#e8d2a8", "#c9785a", self.style.roofs[0]))
        for i in range(masts):
            u = 0 if masts == 1 else (-.20, .18)[i]
            sail = [p(u-.05, -1.15), p(u+.07, -.6), p(u+.10, 0), p(u+.07, .6), p(u-.05, 1.15)]
            self.lift(sail, 9)
            self.poly(sail, mix(cloth, CANVAS, .25), INK, .6)
            self.line([p(u-.05, -1.15), p(u-.05, 1.15)], INK, .8)
        if not masts and length > 10:
            self.person(*p(-.1, 0))

    # -- countryside features ----------------------------------------------
    def fields(self, x, y, size=1):
        f, landscape = self.fx, self.style.landscape
        ang = f.uniform(-.35, .45)
        kinds = {"orchards": ("trees", "trees", "trees", "crop", "wheat"), "flood_fields": ("paddy", "paddy", "paddy", "crop"),
                 "flood_plain": ("paddy", "paddy", "paddy", "crop"),
                 "salt_harbor": ("salt", "salt", "salt", "plough"), "dunes": ("crop", "plough")}.get(
                     landscape, ("plough", "crop", "crop", "wheat", "trees", "cabbage"))
        green = self.mood.green or self.style.green
        colors = {"plough": "#b98f62", "crop": "#8fa25e", "wheat": "#e8c25e", "trees": green, "cabbage": "#a3b56b",
                  "paddy": mix(self.mood.shallow, green, .3), "salt": (250, 244, 232)}

        def r(u, v):
            return x+(u*cos(ang)-v*sin(ang))*size, y+(u*sin(ang)+v*cos(ang))*size

        left = -58
        while left < 46:
            wide, high, shift = f.uniform(24, 44), f.uniform(58, 82), f.uniform(-6, 6)
            wide = min(wide, 62-left)
            q = [r(left, shift-high/2+f.uniform(-4, 4)), r(left+wide, shift-high/2+f.uniform(-4, 4)),
                 r(left+wide, shift+high/2+f.uniform(-4, 4)), r(left, shift+high/2+f.uniform(-4, 4))]
            left += wide+1.5
            kind = f.choice(kinds)
            tone = mix(self.mood.paper, colors[kind], f.uniform(.28, .48) if kind not in ("paddy", "salt") else .75)
            self.poly(q, tone)

            def at(s, t):
                a = (q[0][0]+(q[1][0]-q[0][0])*s, q[0][1]+(q[1][1]-q[0][1])*s)
                b = (q[3][0]+(q[2][0]-q[3][0])*s, q[3][1]+(q[2][1]-q[3][1])*s)
                return a[0]+(b[0]-a[0])*t, a[1]+(b[1]-a[1])*t

            if kind in ("paddy", "salt"):
                across, down = max(2, round(wide/13)), max(3, round(high/14))
                bank = mix(mix(self.mood.paper, "#a98a62", .45), INK, .06)
                for ink, thick in ((INK, 2.5), (bank, 1.8)):
                    for i in range(across+1):
                        self.line([at(i/across, 0), at(i/across, 1)], ink, thick)
                    for j in range(down+1):
                        self.line([at(0, j/down), at(1, j/down)], ink, thick)
                for i in range(across):
                    for j in range(down):
                        if kind == "salt" and f.random() < .6:
                            heap = at((i+.5)/across, (j+.5)/down)
                            self.cone(ellipse_points(*heap, 1.9, 1.7, 8), (252, 250, 244), 2.4, ribs=False)
                        elif kind == "paddy":
                            planted = f.random() < .7
                            for s in (.24, .41, .58, .75) if planted else ():
                                for t in (.24, .41, .58, .75):
                                    self.dot(*at((i+s)/across, (j+t)/down), .62, mix(green, INK, .25))
                            if f.random() < .16:
                                self.person(*at((i+.5)/across, (j+.5)/down))
                continue
            if kind == "trees":
                across, down = max(2, int(wide*size/10.5)), int(high*size/10.5)
                for i in range(across):
                    for j in range(down):
                        if f.random() < .9:
                            self.plant(*at((i+.5)/across+f.uniform(-.02, .02), (j+.5)/down+f.uniform(-.015, .015)),
                                       f.uniform(2.9, 4), "leafy")
            elif kind == "cabbage":
                across, down = int(wide*size/4), int(high*size/4)
                for i in range(1, across):
                    for j in range(1, down):
                        self.dot(*at(i/across, j/down), 1.0, mix(tone, INK, .55))
                        self.dot(*at(i/across, j/down), .72, lit(mix(tone, green, .5), .15))
            else:
                rows = int(wide*size/3.4)
                for i in range(1, rows):
                    t = .03
                    while t < .96:
                        end = min(.97, t+f.uniform(.03, .16))
                        self.line([at(i/rows, t), at(i/rows+f.uniform(-.006, .006), end)],
                                  mix(tone, INK, .52 if kind == "crop" else .32), .75 if kind == "crop" else .4)
                        t = end+f.uniform(.008, .03)
                if kind == "wheat" and f.random() < .5:
                    self.crowd(*at(.5, .5), wide*.3*size, high*.3*size, 5)
                if kind == "plough" and f.random() < .6:
                    a = atan2(q[3][1]-q[0][1], q[3][0]-q[0][0])
                    self.beast(*at(.4, .5), a)
                    self.beast(*at(.5, .5), a)
            for a, b in ((q[0], q[3]), (q[0], q[1]), (q[3], q[2])):
                count = int(hypot(b[0]-a[0], b[1]-a[1])/4)
                for i in range(count):
                    if f.random() < .58:
                        self.plant(a[0]+(b[0]-a[0])*i/count+f.uniform(-1, 1), a[1]+(b[1]-a[1])*i/count+f.uniform(-1, 1),
                                   f.uniform(1.7, 2.8), "leafy")

    def yard(self, x, y, rx, ry, a=0, amount=.35):
        self.poly(ellipse_points(x, y, rx, ry, 14, a), mix(self.mood.paper, (255, 248, 224), amount))

    def farmstead(self, x, y):
        f, a = self.fx, self.fx.uniform(-.5, .5)
        self.yard(x, y, 21, 16)
        self.house(x-6, y-7, 21, 11, a)
        self.house(x+11, y+3, 14, 9, a+pi/2)
        self.fence([(x-17, y+4), (x-2, y+3), (x-2, y+14), (x-16, y+15)])
        for _ in range(4):
            self.beast(x-10+f.uniform(-4, 4), y+9+f.uniform(-3, 3), f.uniform(0, 6), .72)
        self.haystack(x+4, y+14)
        self.cart(x+3, y+3, f.uniform(0, 3))
        self.crowd(x+2, y+7, 5, 4, 3)

    def haystack(self, x, y, r=3.4):
        self.cone(ellipse_points(x, y, r, r*.92, 11), STRAW, r*1.2, ribs=False)
        for i in range(7):
            a = i*.9
            self.line([(x+r*.25*cos(a), y+r*.25*sin(a)), (x+r*.8*cos(a+.2), y+r*.8*sin(a+.2))], mix(STRAW, INK, .45), .3)

    def haystacks(self, x, y):
        self.yard(x, y, 20, 15, amount=.2)
        for i in range(8):
            self.haystack(x-13+i % 4*8.6+self.fx.uniform(-1.5, 1.5), y-5+i//4*11+self.fx.uniform(-1.5, 1.5))
        self.cart(x+15, y+1, .8, STRAW)
        self.crowd(x+8, y+2, 5, 3, 3)

    def windmill(self, x, y):
        f = self.fx
        self.yard(x, y+3, 14, 11)
        self.block(ellipse_points(x, y, 7, 7, 12), mix(self.style.stone, self.mood.paper, .2), 13, 1)
        self.cone(ellipse_points(x, y, 5.6, 5.6, 10), self.fade(f.choice(self.style.roofs)), 18)
        turn = f.uniform(0, pi/2)
        for i in range(4):
            a = turn+i*pi/2
            tip = (x+15*cos(a), y+15*sin(a))
            blade = [(x+3*cos(a), y+3*sin(a)), tip, (tip[0]-3.6*sin(a), tip[1]+3.6*cos(a)),
                     (x+3.5*cos(a)-3.6*sin(a), y+3.5*sin(a)+3.6*cos(a))]
            self.lift(blade, 21, 0)
            self.poly(blade, CANVAS, INK, .45)
            for t in (5, 8, 11):
                self.line([(x+t*cos(a), y+t*sin(a)), (x+t*cos(a)-3.6*sin(a), y+t*sin(a)+3.6*cos(a))], INK, .28)
            self.line([(x, y), tip], INK, .8)
        self.crates(x+9, y+9, 4, 2)

    def watchtower(self, x, y):
        self.yard(x, y, 12, 11)
        self.fence(ellipse_points(x, y, 12, 11, 9)[:8], False)
        if self.style.wall == "palisade":
            self.square_tower(x, y, 9, 17, .2, WOOD, True)
        else:
            self.round_tower(x, y, 6, 20, banner=True)
        self.crowd(x+5, y+7, 3, 2, 2)

    def paddock(self, x, y):
        f = self.fx
        self.poly(rect(x, y, 42, 29, .12), mix(self.mood.paper, self.foliage(), .35))
        self.fence(rect(x, y, 42, 29, .12))
        self.house(x-12, y-7, 13, 8, .12)
        woolly = f.random() < .6
        for _ in range(13):
            self.beast(x+f.uniform(-15, 18), y+f.uniform(-3, 11), f.uniform(0, 6), .62 if woolly else .9,
                       "#f3ecda" if woolly else None)
        self.person(x+3, y-6)

    def camp(self, x, y):
        f = self.fx
        self.yard(x, y, 17, 14)
        for i in range(f.choice((5, 6, 7))):
            a = i*2*pi/7+.3
            self.tent(x+15*cos(a), y+12*sin(a), f.uniform(6.5, 8.5), f.choice((*self.style.roofs, CANVAS)), a)
        for i in range(5):
            a = i*2*pi/5
            self.line([(x, y), (x+1.8*cos(a), y+1.8*sin(a))], "#6b4a30", .8)
        self.dot(x, y, 1.2, "#e8913a")
        self.smoke.append(self.point(x, y))
        self.crowd(x, y, 6, 5, 7)
        self.cart(x-15, y+13, .3)

    def standing_stones(self, x, y):
        f = self.fx
        stone = mix(self.style.stone, "#8f8a80", .5)
        self.yard(x, y, 17, 14, amount=.25)
        for i, (px, py) in enumerate(ellipse_points(x, y, 17, 14, 11)):
            if i != 4:
                self.block(rect(px, py, 5.2, 2.8, i*2*pi/11+pi/2+f.uniform(-.2, .2)), lit(stone, f.uniform(-.1, .2)),
                           8 if i != 7 else 1.6, .8)
        self.block(rect(x, y, 6, 3.6, f.random()), lit(stone, .15), 2.2)
        for i in range(4):
            px, py = ellipse_points(x, y, 8, 6.5, 4, .5)[i]
            self.block(rect(px, py, 2.4, 2.2, i), stone, 4, .6)

    def ruin(self, x, y):
        f, stone = self.fx, mix(self.style.stone, self.mood.paper, .2)
        a = f.uniform(-.5, .5)

        def r(u, v):
            return x+u*cos(a)-v*sin(a), y+u*sin(a)+v*cos(a)

        self.poly([r(-20, -13), r(20, -13), r(20, 13), r(-20, 13)], mix(self.mood.paper, stone, .5), mix(self.mood.paper, INK, .35), .5)
        for i in range(-18, 20, 6):
            self.line([r(i, -12), r(i, 12)], mix(self.mood.paper, INK, .22), .3)
        for u, v, w, h in ((-20, -5, 3, 17), (-7, -13, 23, 3), (15, -13, 9, 3), (20, 3, 3, 12), (-13, 13, 11, 3), (4, 13, 8, 3)):
            self.block(rect(*r(u, v), w, h, a), lit(stone, f.uniform(0, .25)), f.uniform(4, 9))
        for u in (-10, -2, 6, 14):
            for v in (-6, 6):
                if f.random() < .7:
                    px, py = r(u, v)
                    self.block(ellipse_points(px, py, 1.7, 1.7, 9), lit(stone, .3), 8, .6)
                else:
                    self.block(rect(*r(u+3, v+1), 8, 2.4, a+f.uniform(-.6, .6)), lit(stone, .2), 2, .6)
        for _ in range(12):
            self.block(rect(*r(f.uniform(-24, 24), f.uniform(-17, 17)), f.uniform(1.2, 2.8), f.uniform(1, 2.2), f.random()*3),
                       lit(stone, f.uniform(-.1, .2)), 1.4, .4)
        for _ in range(4):
            self.plant(*r(f.uniform(-20, 20), f.uniform(-13, 13)), f.uniform(2.5, 5))

    def graveyard(self, x, y):
        f = self.fx
        self.poly(rect(x, y, 32, 23, -.1), mix(self.mood.paper, self.foliage(), .35))
        self.fence(rect(x, y, 32, 23, -.1))
        for i in range(6):
            for j in range(3):
                if f.random() < .85:
                    px, py = x-11+i*4.4+f.uniform(-.4, .4), y-6+j*6.5
                    self.poly(rect(px, py+1.7, 1.9, 3.1), mix(self.mood.paper, "#8c7657", .5), INK, .25)
                    self.block(rect(px, py, 2.1, .9), "#d8d0bd", 2.2, .4)
        self.house(x+12, y+6, 8, 6, 0, self.style.stone, "gable")
        self.plant(x-14, y+9, 5)

    def lumber_camp(self, x, y):
        f = self.fx
        self.yard(x, y, 20, 15)
        self.house(x-10, y-8, 17, 9, .1)
        for k in range(3):
            for i in range(5):
                ox, oy = x+4+k*2, y-7+k*9+i*1.6
                self.lift(rect(ox, oy, 13, 1.5, .1), 2+i*.4)
                self.poly(rect(ox, oy, 13, 1.5, .1), lit(WOOD, .1*(i % 3)), INK, .4)
        for _ in range(12):
            px, py = x+f.uniform(-23, 23), y+f.uniform(-19, 19)
            self.dot(px, py, 1.35, INK)
            self.dot(px, py, .95, mix(WOOD, CANVAS, .5))
        self.cart(x-10, y+9, .5, "#8e6a49")
        self.crowd(x-4, y+5, 9, 5, 5)

    def quarry(self, x, y):
        f, stone = self.fx, mix(self.style.stone, self.mood.paper, .35)
        rim = [(px+f.uniform(-2, 2), py+f.uniform(-2, 2)) for px, py in ellipse_points(x, y, 25, 18, 15)]
        self.lift(rim, 11)
        self.poly(rim, lit(stone, .15), INK, .9)
        for t, h in ((.82, 7.5), (.62, 4), (.42, 0)):
            ring = [(x+(px-x)*t, y+(py-y)*t+(1-t)*4) for px, py in rim]
            self.lift(ring, h)
            self.poly(ring, lit(stone, -.10-(1-t)*.25), INK, .7)
        for _ in range(9):
            self.block(rect(x+f.uniform(-8, 8), y+3+f.uniform(-4, 5), 2.6, 1.9, f.random()), lit(stone, .4), 2, .45)
        self.line([(x-4, y+7), (x+7, y-2)], WOOD, .9)
        self.crowd(x, y+2, 9, 5, 6)

    def shrine(self, x, y):
        self.yard(x, y, 14, 11)
        stone = mix(self.style.stone, CANVAS, .4)
        self.block(rect(x, y, 17, 13), stone, 2)
        self.stacked = True
        self.house(x, y, 12, 8, 0, self.style.roofs[0], "hip")
        self.stacked = False
        for dx in (-7, 7):
            for dy in (-5, 5):
                self.block(ellipse_points(x+dx, y+dy, 1, 1, 8), CANVAS, 6, .5)
        for i in range(4):
            self.poly(rect(x, y+9+i*2, 5, 1.4), stone, INK, .35)
        self.plant(x-13, y-6, 5)
        self.plant(x+13, y-6, 5)
        self.crowd(x, y+13, 4, 2, 3)

    def pool(self, x, y, rx, ry, ice=False):
        f = self.fx
        shore = [(px+f.uniform(-1.8, 1.8), py+f.uniform(-1.8, 1.8)) for px, py in ellipse_points(x, y, rx, ry, 18)]
        for t, k in ((1, 0), (.82, .35), (.6, .7)):
            tone = mix(self.mood.shallow, self.mood.deep, k)
            if ice:
                tone = mix(tone, (240, 248, 252), .62)
            self.poly([(x+(px-x)*t, y+(py-y)*t) for px, py in shore], tone, INK if t == 1 else None, .7)
        return shore

    def pond(self, x, y):
        f = self.fx
        for i, (px, py) in enumerate(self.pool(x, y, 21, 14)):
            if i % 2:
                self.tuft(px, py)
        for _ in range(6):
            self.dot(x+f.uniform(-13, 13), y+f.uniform(-8, 8), 1.1, mix(self.style.green, INK, .1))
        self.block(rect(x-17, y+4, 11, 2.6, .3), WOOD, 1.6, .5)
        self.boat(x+4, y, 8, f.uniform(0, 6))
        for _ in range(5):
            self.dot(x+f.uniform(-9, 9), y+f.uniform(-6, 6), .6, (255, 255, 250))

    def frozen_pond(self, x, y):
        f = self.fx
        self.pool(x, y, 25, 17, True)
        for _ in range(6):
            a = f.uniform(0, 2*pi)
            crack = [(x+f.uniform(-6, 6), y+f.uniform(-4, 4))]
            for _ in range(3):
                crack.append((crack[-1][0]+5*cos(a+f.uniform(-.6, .6)), crack[-1][1]+4*sin(a+f.uniform(-.6, .6))))
            self.line(crack, (250, 253, 255), .4)
        for dx, dy in ((-9, 2), (7, -4), (10, 5)):
            self.dot(x+dx, y+dy, 1.6, self.mood.deep)
            self.person(x+dx+2.6, y+dy+.6)
        self.tent(x+17, y-15, 8, self.style.roofs[1], .4)

    def wizard_tower(self, x, y):
        glow = "#7f6fb0"
        for r in (19, 16.5):
            self.oval(x, y, r, r*.96, None, mix(self.mood.paper, glow, .75), 40, .6)
        star = ellipse_points(x, y, 16.5, 15.8, 7, -.3)
        self.poly([star[i*3 % 7] for i in range(7)], None, mix(self.mood.paper, glow, .75), .5)
        for px, py in star:
            self.block(ellipse_points(px, py, 1.4, 1.4, 6), "#a99bd0", 3, .5)
        self.round_tower(x, y, 7.5, 25, "#5b5f96")
        self.round_tower(x+7, y+5, 3.6, 15, "#5b5f96")
        self.dot(x, y, 1.2, "#f2d77c")

    def dragon_bones(self, x, y):
        a0 = self.fx.uniform(-.4, .4)
        spine = [(x+u*cos(a0)-v*sin(a0), y+u*sin(a0)+v*cos(a0))
                 for u, v in ((-36, 9), (-27, 11), (-18, 7), (-9, 1), (0, -2), (9, -1), (17, 4), (24, 5), (30, 0))]
        for i, (p, q) in enumerate(zip(spine, spine[1:])):
            a = atan2(q[1]-p[1], q[0]-p[0])
            mid = ((p[0]+q[0])/2, (p[1]+q[1])/2)
            reach = (3, 6, 11, 14, 13, 9, 3, 2)[i]
            for t in (.2, .7):
                bx, by = p[0]+(q[0]-p[0])*t, p[1]+(q[1]-p[1])*t
                for side in (-1, 1):
                    rib = [(bx, by), (bx-side*reach*.6*sin(a)-reach*.10*cos(a), by+side*reach*.6*cos(a)-reach*.10*sin(a)),
                           (bx-side*reach*sin(a)-reach*.45*cos(a), by+side*reach*cos(a)-reach*.45*sin(a))]
                    self.lift_line(rib, 5, 1.2)
                    self.line(rib, INK, 1.7)
                    self.line(rib, BONE, 1.0)
            self.block(rect(*mid, 5, 3.4, a), BONE, 4, .5)
        hx, hy = spine[-1]
        a = a0-.35
        skull = [(hx+u*cos(a)-v*sin(a), hy+u*sin(a)+v*cos(a)) for u, v in
                 ((-4, -3), (0, -5), (5, -3), (13, -1.6), (14.5, 0), (13, 1.6), (5, 3), (0, 5), (-4, 3))]
        self.block(skull, BONE, 5, .8)
        for side in (-1, 1):
            self.dot(hx+2*cos(a)-side*2*sin(a), hy+2*sin(a)+side*2*cos(a), 1.1, INK)
            horn = [(hx-3*cos(a)-side*3*sin(a), hy-3*sin(a)+side*3*cos(a)),
                    (hx-10*cos(a)-side*7*sin(a), hy-10*sin(a)+side*7*cos(a))]
            self.line(horn, INK, 1.7)
            self.line(horn, BONE, .9)
        # A fallen wing: three long fingers from one shoulder.
        sx, sy = spine[4]
        for turn in (1.25, 1.65, 2.1):
            finger = [(sx, sy), (sx+13*cos(a0+turn), sy+13*sin(a0+turn)), (sx+30*cos(a0+turn+.2), sy+25*sin(a0+turn+.2))]
            self.lift_line(finger, 3, 1)
            self.line(finger, INK, 1.5)
            self.line(finger, BONE, .8)
        self.crowd(x-6, y-13, 5, 3, 3)

    def inn(self, x, y):
        self.yard(x, y, 23, 17)
        self.house(x-3, y-10, 32, 11, 0, self.style.roofs[0])
        self.house(x-14, y+4, 18, 10, pi/2, self.style.roofs[0])
        self.block(ellipse_points(x+2, y+5, 2.4, 2.4, 10), self.style.stone, 2.5, .7)
        self.dot(x+2, y+5, 1.4, self.mood.deep)
        self.cart(x+12, y+2, .3)
        self.cart(x+14, y+10, -.2)
        for i in range(3):
            self.beast(x+20, y-2+i*4, 0, .9)
        self.crates(x-3, y-1, 5, 2.5)
        self.crowd(x+5, y+7, 8, 5, 7)

    def beehives(self, x, y):
        for _ in range(14):
            self.dot(x+self.fx.uniform(-12, 12), y+self.fx.uniform(-9, 9), .55, self.fx.choice(("#c96f7f", "#e8c75a", "#8d79b5")))
        for i in range(8):
            px, py = x-7+i % 4*5, y-3+i//4*7
            self.block(rect(px, py, 4, 3.6), WOOD, 1, .4)
            self.cone(ellipse_points(px, py, 1.7, 1.7, 10), STRAW, 3.6, ribs=False)
        self.person(x+9, y+7)

    def mushroom_ring(self, x, y):
        f = self.fx
        self.yard(x, y, 15, 12, amount=.2)
        for px, py in ellipse_points(x, y, 15, 12.5, 11, f.random()):
            color, r = f.choice(("#b4574a", "#9a6b8c", "#c08a52", "#7f8f9e")), f.uniform(2.6, 5.4)
            self.cone(ellipse_points(px, py, r, r*.94, 14), mix(color, self.mood.paper, .15), r*1.4, ribs=False)
            for _ in range(round(r*1.6)):
                a, d = f.uniform(0, 6.3), f.uniform(.2, .75)*r
                self.dot(px+d*cos(a), py+d*sin(a), f.uniform(.35, .7), (252, 246, 228))
        for i in range(7):
            self.dot(x+f.uniform(-7, 7), y+f.uniform(-5, 5), .7, "#e9d98a")

    def crystals(self, x, y):
        f = self.fx
        color = f.choice(("#8f86c9", "#79b3bd", "#b783ad"))
        for _ in range(9):
            a, d = f.uniform(0, 2*pi), f.uniform(0, 13)
            cx, cy, r, tilt = x+d*cos(a), y+d*sin(a)*.8, f.uniform(2.4, 5.6), f.uniform(0, 2*pi)
            ring = ellipse_points(cx, cy, r, r*.72, 6, tilt)
            self.cone(ring, color, r*2.4, ribs=False, peak=(cx+r*.35*cos(tilt), cy+r*.35*sin(tilt)))
            for corner in ring:
                self.line([(cx+r*.35*cos(tilt), cy+r*.35*sin(tilt)), corner], INK, .35)
        for _ in range(10):
            self.dot(x+f.uniform(-16, 16), y+f.uniform(-13, 13), .6, lit(color, .3))

    def oasis(self, x, y):
        f = self.fx
        self.poly(ellipse_points(x, y, 33, 23, 24), mix(self.mood.paper, "#9fae5e", .45))
        self.pool(x, y, 20, 12)
        for a in range(13):
            angle = a*2*pi/13+f.uniform(-.1, .1)
            d = f.uniform(1.25, 1.55)
            self.plant(x+20*d*cos(angle), y+13*d*sin(angle), f.uniform(5, 7.5), "palm")
        self.tent(x-25, y+15, 9, self.style.roofs[0], .2)
        self.tent(x-15, y+21, 8, CANVAS, -.2)
        for i in range(4):
            self.beast(x+18+i*4, y+17+f.uniform(-1, 1), f.uniform(0, 6), 1, "#c9a26c")
        self.crowd(x-15, y+13, 5, 2, 4)

    def yurts(self, x, y):
        f = self.fx
        self.yard(x, y, 23, 17)
        for dx, dy, r in ((-14, -7, 7), (3, -11, 8), (17, -2, 6.5), (-8, 9, 6.5), (10, 11, 7)):
            felt = mix(f.choice(("#efe3c8", "#e2cda4", *self.style.roofs[:1])), CANVAS, .3)
            self.cone(ellipse_points(x+dx, y+dy, r, r, 14), felt, 6)
            self.oval(x+dx, y+dy, r*.24, r*.24, "#5a4636", INK, 9, .5)
        self.smoke.append(self.point(x+3, y-11))
        self.fence([(x-24, y+5), (x-18, y+1), (x-17, y+13), (x-24, y+15)])
        for _ in range(3):
            self.beast(x-20+f.uniform(-2, 2), y+8+f.uniform(-4, 4), f.uniform(0, 6), .9)
        self.crowd(x, y, 9, 4, 6)

    def herd(self, x, y):
        f = self.fx
        a, color = f.uniform(0, 2*pi), f.choice((None, "#7a5a40", "#efe3cb"))
        for _ in range(17):
            self.beast(x+f.gauss(0, 10.5), y+f.gauss(0, 7), a+f.uniform(-.5, .5), f.uniform(.85, 1.1), color)
        for d in (-17, 17):
            self.beast(x+d, y+11, a, 1.1, "#5f4c3e")
            self.person(x+d, y+11)

    def barrow(self, x, y):
        green, stone = mix(self.mood.paper, self.foliage(), .85), mix(self.style.stone, "#8f8a80", .4)
        ring = ellipse_points(x, y, 19, 14, 24)
        self.cone(ring, green, 9, ribs=False)
        for px, py in ring[::2]:
            self.block(rect(px, py, 2.6, 2, px), stone, 2.4, .5)
        self.block(rect(x, y+12, 7, 5), stone, 5)
        self.poly(rect(x, y+13, 3.2, 3.6), INK)
        for _ in range(8):
            self.tuft(x+self.fx.uniform(-12, 12), y+self.fx.uniform(-8, 6))

    def vineyard(self, x, y):
        f, a = self.fx, self.fx.uniform(-.3, .3)
        self.poly(rect(x, y, 56, 34, a), mix(self.mood.paper, "#b98f62", .2))
        for i in range(-6, 7):
            for u in range(-26, 27, 3):
                if f.random() < .9:
                    px, py = x+u*cos(a)-i*2.6*sin(a), y+u*sin(a)+i*2.6*cos(a)
                    self.lift(ellipse_points(px, py, 1.3, .95, 6), 1.8)
                    self.oval(px, py, 1.45, 1.0, mix(self.style.green, "#5f7a3e", .5), INK, 7, .3)
        self.house(x-22*cos(a)+23*sin(a), y-22*sin(a)-23*cos(a), 15, 9, a)
        self.crowd(x, y, 22, 12, 4)

    def caravan(self, x, y):
        f, a = self.fx, self.fx.uniform(-.5, .5)
        track = mix(self.mood.paper, (255, 248, 224), .45)
        path = [(x+u*cos(a)-4*sin(u*.12)*sin(a), y+u*sin(a)+4*sin(u*.12)*cos(a)) for u in range(-25, 26, 5)]
        self.line(path, track, 4)
        for i, (px, py) in enumerate(path[1:-1]):
            if i % 3 == 1:
                self.cart(px, py, a)
            else:
                self.beast(px, py, a, 1.05, f.choice(("#c9a26c", "#8b6547")))
                if f.random() < .6:
                    self.dot(px, py, .95, f.choice(("#b5533c", "#56708a", "#d1a04a")))
            if f.random() < .5:
                self.person(px, py+4)

    def hermit_tree(self, x, y):
        """One enormous elder tree with a door in its roots."""
        for i in range(9):
            a = i*2*pi/9
            self.line([(x, y), (x+17*cos(a+.15), y+14*sin(a+.15)), (x+23*cos(a), y+19*sin(a))], INK, 2.1)
            self.line([(x, y), (x+17*cos(a+.15), y+14*sin(a+.15)), (x+23*cos(a), y+19*sin(a))], "#8b7355", 1.3)
        self._leafy(x, y, 17)
        self._leafy(x-6, y+4, 9)
        self._leafy(x+7, y-3, 8)
        self.house(x+16, y+13, 8, 7, .5, roof="round")
        for i in range(5):
            self.dot(x+self.fx.uniform(-12, 12), y+self.fx.uniform(-12, 12), .9, "#f0cf6a")

    def tilt_yard(self, x, y):
        f = self.fx
        self.poly(rect(x, y, 47, 23), mix(self.mood.paper, (255, 248, 224), .45))
        self.fence(rect(x, y, 47, 23))
        self.lift_line([(x-17, y), (x+17, y)], 3, 1)
        self.line([(x-17, y), (x+17, y)], f.choice(self.style.roofs), 1.4)
        self.beast(x-13, y-4, 0, 1.15)
        self.beast(x+13, y+4, pi, 1.15)
        for dx in (-13, 0, 13):
            self.tent(x+dx, y-17, 8, f.choice(self.style.roofs))
        self.crowd(x, y+15, 20, 2.2, 22)
        for dx in (-23, 23):
            self.flag(x+dx, y+11)

    def giant_statue(self, x, y):
        """A toppled colossus, half claimed by the ground."""
        stone, a = mix(self.style.stone, CANVAS, .25), self.fx.uniform(-.6, .6)

        def r(u, v):
            return x+u*cos(a)-v*sin(a), y+u*sin(a)+v*cos(a)

        self.block([r(*q) for q in ellipse_points(-13, 0, 5, 4.4, 14)], stone, 6, .9)
        for u, v in ((-15, -1.8), (-15, 1.8)):
            self.dot(*r(u, v), .7, INK)
        self.line([r(-12.6, -.6), r(-11, 0), r(-12.6, .6)], INK, .5)
        self.block([r(-7, -5.5), r(6, -4), r(6, 4), r(-7, 5.5)], stone, 6, .9)
        for v in (-3, 0, 3):
            self.line([r(-5, v), r(5, v*.7)], mix(stone, INK, .45), .4)
        self.block([r(-6, 6.5), r(4, 11), r(2.4, 13.4), r(-8, 9)], stone, 4, .8)
        self.block([r(9, -4), r(18, -5), r(18, -1.6), r(9, -1)], stone, 5, .8)
        self.block([r(10.5, 1.4), r(17, 4), r(16, 6.8), r(10, 4.2)], stone, 3, .8)
        for _ in range(5):
            self.plant(*r(self.fx.uniform(-17, 17), self.fx.uniform(-12, 12)), self.fx.uniform(1.8, 3.4), "leafy")
        self.crowd(*r(0, -10), 5, 2, 3)

    def charcoal_kilns(self, x, y):
        self.yard(x, y, 15, 12, amount=.1)
        for dx, dy in ((-9, -4), (3, -7), (10, 3), (-3, 6)):
            self.cone(ellipse_points(x+dx, y+dy, 4.6, 4.4, 12), "#7c6654", 5.5, ribs=False)
            self.dot(x+dx, y+dy, 1.1, INK)
        self.smoke[:0] = [self.point(x-9, y-4), self.point(x+3, y-7)]
        self.crates(x-12, y+8, 5, 2)
        self.crowd(x+1, y, 7, 4, 3)

    def roadside_well(self, x, y):
        self.yard(x, y, 10, 8)
        self.block(ellipse_points(x, y, 4, 4, 12), mix(self.style.stone, CANVAS, .3), 3)
        self.dot(x, y, 2.4, self.mood.deep)
        self.line([(x-4, y), (x+4, y)], WOOD, 1)
        self.beast(x+8, y+2, pi, .9)
        self.crowd(x-1, y+6, 5, 1.6, 3)

    def reed_pools(self, x, y):
        f = self.fx
        for dx, dy, rx, ry in ((-11, -5, 13, 9), (11, 3, 14, 10), (-6, 13, 9, 6)):
            for px, py in self.pool(x+dx, y+dy, rx, ry):
                if f.random() < .75:
                    self.tuft(px, py)
        self.boat(x+11, y+3, 9, f.uniform(0, 6))
        self.block(rect(x-1, y+1, 13, 2.2, -.5), WOOD, 1.6, .5)

    def lava_cracks(self, x, y):
        f = self.fx
        for _ in range(5):
            a = f.uniform(0, 2*pi)
            path = [(x+f.uniform(-6, 6), y+f.uniform(-5, 5))]
            for _ in range(5):
                a += f.uniform(-.7, .7)
                path.append((path[-1][0]+6*cos(a), path[-1][1]+5*sin(a)))
            for color, width in (("#3a2420", 3.6), ("#b8462a", 2.2), ("#f0a24a", 1.0)):
                self.line(path, color, width)
        for _ in range(7):
            self.crag(x+f.uniform(-22, 22), y+f.uniform(-17, 17), f.uniform(2.5, 5), 4)

    def steam_vents(self, x, y):
        for dx, dy in ((-7, -3), (6, -5), (1, 7)):
            self.block(ellipse_points(x+dx, y+dy, 4.6, 3.8, 11), "#9c8578", 3)
            self.oval(x+dx, y+dy, 2.4, 1.9, "#54616a", INK, 9, .5)
            self.smoke[:0] = [self.point(x+dx, y+dy)]*2

    def crag(self, x, y, r, height, long=0):
        """A broken ridge with spurs and gullies, lit facet by facet."""
        f = self.fx
        stone = mix(self.style.stone, self.mood.paper, .22)
        if self.mood is MOODS["snow"]:
            stone = mix(stone, (246, 250, 252), .5)
        turn = f.uniform(-.5, .5) if long else f.uniform(0, pi)
        reach = r*(long or .35)
        spine = [(x+reach*t*cos(turn)-f.uniform(-.13, .13)*r*sin(turn), y+reach*t*sin(turn)+f.uniform(-.13, .13)*r*cos(turn))
                 for t in (-1, -.5, 0, .5, 1)]
        count = max(9, round(r*.38))+(5 if long else 0)
        ring, feet = [], []
        for i in range(count):
            a = 2*pi*i/count
            k = f.uniform(.96, 1.14) if i % 2 else f.uniform(.82, .95)
            u, v = (r*.72+reach)*cos(a)*k, r*.80*sin(a)*k
            ring.append((x+u*cos(turn)-v*sin(turn), y+u*sin(turn)+v*cos(turn)))
            along = min(3.999, max(0, (cos(a)*1.02+1)*2))     # each spur meets its own stretch of ridge
            p, q, t = spine[int(along)], spine[int(along)+1], along % 1
            feet.append((p[0]+(q[0]-p[0])*t, p[1]+(q[1]-p[1])*t))
        base = self.height_at(x, y) if self.stacked else 0
        steps = max(5, round(height*1.4))
        for i in range(steps):
            t = i/steps
            level = [(px+(qx-px)*t, py+(qy-py)*t) for (px, py), (qx, qy) in zip(ring, feet)]
            self.height_pen.polygon(self.pixels(level), fill=min(255, round((base+height*(.2+.8*t))*6)))
        self.poly(ring, stone)
        for i, (p, q) in enumerate(zip(ring, ring[1:]+ring[:1])):
            a, b = feet[i], feet[(i+1) % count]
            middle, top = ((p[0]+q[0])/2, (p[1]+q[1])/2), ((a[0]+b[0])/2, (a[1]+b[1])/2)
            k = self.facing(*top, *middle)
            tone = lit(stone, k*(.50 if k > 0 else .46)+f.uniform(-.06, .06))
            self.poly([a, p, q, b], tone)
            if r > 7 and k < .1:            # hatching gathers on the dark faces
                for t in (.25, .5, .75):
                    s0 = (p[0]+(q[0]-p[0])*t, p[1]+(q[1]-p[1])*t)
                    s1 = (a[0]+(b[0]-a[0])*t, a[1]+(b[1]-a[1])*t)
                    lo, hi = f.uniform(.05, .2), f.uniform(.45, .75)
                    self.line([(s0[0]+(s1[0]-s0[0])*lo, s0[1]+(s1[1]-s0[1])*lo),
                               (s0[0]+(s1[0]-s0[0])*hi, s0[1]+(s1[1]-s0[1])*hi)], mix(tone, INK, .45), .32)
        for i, (p, q) in enumerate(zip(ring, feet)):
            if i % 2:                       # spurs carry the ink, gullies stay soft
                bend = ((p[0]+q[0])/2+f.uniform(-.06, .06)*r, (p[1]+q[1])/2+f.uniform(-.06, .06)*r)
                self.line([q, bend, p], mix(stone, INK, .72), .38)
        self.line(spine, INK, .75)
        self.poly(ring, None, INK, .6)

    def crags(self, x, y):
        for dx, dy, r in ((-12, -6, 12), (9, -9, 9), (4, 8, 13), (-14, 11, 7), (19, 7, 6)):
            self.crag(x+dx, y+dy, r, r*.95)

    def ridges(self):
        """Mountains and cliffs that hem in the sheet, drawn from above with real height."""
        landscape, f = self.style.landscape, self.fx
        if landscape in ("dunes", "snow", "snow_harbor"):
            self.drifts()
        if landscape not in ("pass", "forest_pass", "cliffs", "mountain_harbor", "caldera", "marble_pass", "alpine", "cavern"):
            return
        peaks, reserved = [], list(self.taken)
        for side in (-1, 1):
            for x in range(-620, 640, 26):
                y = side*(352+20*sin(x*.017)+22*cos(x*.008))
                if f.random() < .72:
                    peaks.append((x+f.uniform(-14, 14), y+f.uniform(-6, 12)*side, f.uniform(17, 27)))
                if f.random() < .62:
                    peaks.append((x+f.uniform(-14, 14), y+side*f.uniform(28, 50), f.uniform(30, 52)))
        if landscape in ("pass", "forest_pass", "marble_pass", "cavern"):
            for x, reach in ((-1, 455), (1, 500)):
                for y in range(-330, 340, 31):
                    if abs(y) > 62:
                        peaks.append((x*(reach+f.uniform(0, 80)), y+f.uniform(-9, 9), f.uniform(18, 42)))
        for x, y, r in sorted(peaks, key=lambda p: p[2]):
            if self.inside(x, y) or not self.dry(x, y, r*.8) or any(hypot(x-a, y-b) < r*1.3+c for a, b, c in reserved):
                continue
            border, lane = self.wall_path() or self.wall, self.approach()
            if any(road_distance(x, y, a, b) < r*1.35+14 for a, b in zip(border, border[1:])):
                continue
            if any(road_distance(x, y, a, b) < r*1.35+12 for a, b in zip(lane, lane[1:])):
                continue
            px, py = self.point(x, y)
            if hypot(px-1095, py-82) < r*1.4+40 or px > 1025-r and py > 720-r or not (-r < px < 1200+r and -r < py < 780+r):
                continue
            self.crag(x, y, r, min(34, r*f.uniform(.62, .85)), f.uniform(.55, 1.1))
            self.taken.append((x, y, r))
            self.peaks.append((x, y, r))

    def drifts(self):
        """Long wind-carved crests of sand or snow, all leaning the same way."""
        f, paper = self.fx, self.mood.paper
        bearing = f.uniform(-.35, .1)
        sandy = self.mood_name == "dunes"
        for _ in range(75 if sandy else 34):
            x, y, r = f.uniform(-620, 620), f.uniform(-410, 410), f.uniform(30, 78)
            if not self.open_ground(x, y, r*.62):
                continue
            wave, lag, drop = f.uniform(3, 7), f.uniform(0, 6), r*f.uniform(.13, .20)

            def at(t, down):
                u, v = r*t, wave*sin(t*4+lag)+down
                return x+u*cos(bearing)-v*sin(bearing), y+u*sin(bearing)+v*cos(bearing)

            ticks = [i/12-1 for i in range(25)]
            crest = [at(t, 0) for t in ticks]
            for k, depth in ((1, .10), (.68, .20), (.36, .31)):
                lee = [at(t, drop*k*(1-t*t)) for t in ticks]
                self.poly(crest+lee[::-1], mix(paper, self.mood.shadow, depth))
            for k in (.30, .62, .95, 1.3):  # ripples up the windward side
                reach = [at(t, -drop*k*(1-t*t)) for t in ticks[3:-3]]
                self.line(reach, lit(paper, .45) if k < .5 else mix(paper, INK, .11), 1.4 if k < .5 else .32)
            self.line(crest, mix(paper, INK, .34), .42)

    # -- waterfront ---------------------------------------------------------
    def harbor(self):
        return self.style.landscape.endswith("harbor") or self.style.landscape == "lake"

    def riverside(self):
        return self.style.landscape in ("river", "flood_plain")

    def river_bank(self, y):
        return -465 + 24*sin(y*.011) + 9*cos(y*.021)

    def waterfront(self):
        river = self.riverside()
        if not self.harbor() and not river:
            return
        ys = list(range(-650, 651, 8))
        bank = self.river_bank if river else self.harbor_shore

        def edge(y):
            return bank(y) + 2.2*sin(y*.31) + 1.6*sin(y*.83)

        far = [(bank(y)-64 if river else -900, y) for y in reversed(ys)]
        ragged = []
        for a, b in zip(self.inlet, self.inlet[1:]+self.inlet[:1]):
            steps = max(1, round(hypot(b[0]-a[0], b[1]-a[1])/9))
            ragged += [(a[0]+(b[0]-a[0])*i/steps+1.6*sin(a[0]+i), a[1]+(b[1]-a[1])*i/steps+1.6*sin(a[1]+i*1.7))
                       for i in range(steps)]
        self.flood([(edge(y), y) for y in ys] + far, *([ragged] if ragged else []))
        shore = [y for y in ys if -460 < y < 460 and not inside(edge(y)-4, y, self.inlet or [(0, 0)])
                 and not inside(edge(y)+4, y, self.inlet or [(0, 0)])]
        for y in shore:                 # broken wherever an inlet opens off the harbor
            if y+8 in shore:
                self.line([(edge(y), y), (edge(y+8), y+8)], INK, .8)
        for a, b in zip(ragged, ragged[1:]+ragged[:1]):
            if a[0] > self.harbor_shore(a[1])+3:
                self.line([a, b], INK, .8)
        if river:
            self.line(far, INK, .8)
        f, ripple = self.fx, mix(self.mood.shallow, (255, 255, 255), .25)
        for _ in range(260):
            y = f.uniform(-420, 420)
            x, w = edge(y)-f.uniform(14, 52 if river else 270), f.uniform(4, 13)
            self.line([(x+i*w/4, y+.9*sin(i*1.6)) for i in range(5)], ripple, .35)
        if river:
            x = bank(-5)-31
            stone = mix(self.style.stone, self.mood.paper, .3)
            self.block(rect(x, -5, 86, 17, -.09), stone, 6, 1)
            for side in (-1, 1):
                self.block(rect(x+side*.7, -5+side*7.6, 86, 2.2, -.09), lit(stone, .3), 7.6, .5)
            for dx in range(-36, 40, 7):
                self.line([(x+dx, -11-dx*.09), (x+dx, 1-dx*.09)], mix(stone, INK, .35), .3)
            for y in (-210, 130, 250, -330):
                self.boat(bank(y)-32, y, f.uniform(11, 21), pi/2+f.uniform(-.2, .2))
            return
        self.quay(bank)
        self.shipping(bank)
        if self.inlet:
            self.roadstead(bank)

    def quay(self, bank):
        f = self.fx
        stone = mix(self.style.stone, self.mood.paper, .30)
        inner = [(bank(y)+9, y) for y in range(-124, 125, 8)]
        outer = [(bank(y)-3, y) for y in range(-124, 125, 8)]
        self.block(outer+inner[::-1], stone, 2.4, .9)
        for (x, y), (u, v) in zip(outer, inner):
            self.line([(x, y), (u, v)], mix(stone, INK, .35), .3)
        for y, length in self.harbor_piers():
            x, deck = bank(y)+4, mix(WOOD, self.mood.paper, .25)
            self.block(rect(x-length/2, y, length+8, 8.6), deck, 3.2)
            dx = 0
            while dx < length+3:
                self.line([(x+3-dx, y-4.2), (x+3-dx, y+4.2)], mix(deck, INK, .55), .32)
                dx += f.uniform(2, 3)
            for dx in range(8, int(length), 11):
                for side in (-1, 1):
                    self.dot(x-dx, y+side*4.6, .8, INK)
            if f.random() < .7:
                self.block(rect(x-length, y, 7, 17), deck, 3.2)
            self.crates(x-length*.55, y, 4, 4)
            self.crowd(x-length*.4, y, length*.35, 2.4, 6)
            for side in (-1, 1):
                if f.random() < .85:
                    size = f.choice((14, 20, 27, 34))
                    self.boat(x-min(length*.95, f.uniform(.5, .9)*length), y+side*(6+size*.17), size, f.uniform(-.08, .08))
        self.warehouses(bank)

    def warehouses(self, bank):
        """Long sheds, timber and a treadwheel crane between the water and the wall."""
        f = self.fx
        for y in (-108, -82, -56, 34, 60, 86, 112):
            x = bank(y)+27
            room = min(road_distance(x, y, a, b) for a, b in zip(self.wall, self.wall[1:]))
            if room < 21 or self.inside(x, y) or any(hypot(x-a, y-b) < r+10 for a, b, r in self.taken):
                continue
            self.house(x, y, 27, 14, f.uniform(-.05, .05), f.choice(self.style.roofs), height=11)
            self.crates(x-17, y+f.uniform(-7, 7), 5, 2.2)
        y = f.choice((-38, 20))
        x = bank(y)+4
        self.block(ellipse_points(x, y, 4.2, 4.2, 10), WOOD, 9)
        self.height_pen.line(self.pixels([(x+4, y), (x-15, y-4)]), fill=90, width=7)
        self.line([(x+5, y+.6), (x-15, y-4)], INK, 1.7)
        self.line([(x+5, y+.6), (x-15, y-4)], WOOD, .9)
        self.crates(x-15, y-4, 1, .1)
        self.crowd(x+5, y+4, 6, 9, 7)

    def shipping(self, bank):
        f, lane = self.fx, self.sailing_lane()

        def in_lane(x, y, size):        # one ship in the window sails here
            across = self.point(x, y)[0]
            return lane and (across if lane == 1 else 1200-across) < 56+size*.5

        placed = []
        for size in (44, 36, 30, 26, 22, 18, 15, 13, 12, 11, 11):
            for _ in range(40):
                y = f.uniform(-360, 360)
                x = bank(y)-f.uniform(34, 200)
                if abs(y) < 125 and x > bank(y)-125 or not self.on_sheet(x, y, size*.6) or in_lane(x, y, size):
                    continue
                if any(hypot(x-a, y-b) < r+size*.4 for a, b, r in self.taken):
                    continue
                if all(hypot(x-a, y-b) > (size+c)*.75 for a, b, c in placed):
                    self.boat(x, y, size, f.uniform(0, 2*pi))
                    placed.append((x, y, size))
                    break
        for _ in range(3):              # wave-washed rocks near the shore
            y = f.choice((-1, 1))*f.uniform(150, 330)
            x = bank(y)-f.uniform(16, 40)
            for _ in range(4):
                rx, ry = x+f.uniform(-8, 8), y+f.uniform(-7, 7)
                self.oval(rx, ry, 5.6, 4.6, mix(self.mood.shallow, (255, 255, 255), .5), None, 10)
                self.crag(rx, ry, f.uniform(2.4, 4.4), 4)
        if f.random() < .45:
            self.sea_serpent(bank)
        elif f.random() < .7:
            self.beacon(bank)

    def roadstead(self, bank):
        """Ships sheltering under the sea walls, and the boom chain that guards them."""
        f, placed = self.fx, []
        for size in (46, 40, 34, 30, 27, 24, 21, 18, 16, 14, 13, 12, 12, 11, 11, 11):
            for _ in range(80):
                x, y = f.uniform(-380, 600), f.uniform(-390, 390)
                if not inside(x, y, self.inlet) or not self.on_sheet(x, y, size*.7):
                    continue
                if any(road_distance(x, y, a, b) < size*.62 for a, b in zip(self.inlet, self.inlet[1:]) if a != b):
                    continue
                if all(hypot(x-a, y-b) > (size+c)*.8 for a, b, c in placed):
                    self.boat(x, y, size, f.uniform(0, 2*pi))
                    placed.append((x, y, size))
                    break
        shore = [y for y in range(-385, -150) if inside(-250, y, self.inlet)]
        if shore:
            top, low = shore[0], shore[-1]+3
            for i in range(round((low-top)/6)):
                y = top+i*6
                self.lift(rect(-250+5*sin(i*.45), y, 2.4, 5), 1.6)
                self.poly(rect(-250+5*sin(i*.45), y, 2.4, 5), WOOD, INK, .45)

    def sea_serpent(self, bank):
        """Coils breaking the surface, far enough out to be dismissed as a sailor's story."""
        f = self.fx
        for _ in range(60):
            y = f.choice((-1, 1))*f.uniform(170, 330)
            x = bank(y)-f.uniform(75, 125)
            if self.on_sheet(x, y, 26):
                break
        else:
            return
        scale, foam = mix("#4f7a6a", self.mood.deep, .25), mix(self.mood.shallow, (255, 255, 255), .55)
        for i, (dx, r) in enumerate(((-21, 3.4), (-9, 5.2), (5, 5.8))):
            cy = y+2.5*sin(i*2.1)
            self.oval(x+dx, cy, r*1.7, r*.95, None, foam, 18, .7)
            coil = [(x+dx+r*1.25*cos(a), cy-r*.9*sin(a)) for a in (pi*t/10 for t in range(11))]
            self.lift_line(coil, 5, 3.4)
            self.line(coil, INK, 4.4)
            self.line(coil, scale, 3.2)
            for px, py in coil[2:-1:2]:
                self.poly([(px-1.2, py-1.2), (px, py-3.6), (px+1.2, py-1.2)], lit(scale, .25), INK, .3)
        head = [(x+16, y+2), (x+20, y-2.6), (x+26, y-2), (x+30, y+.4), (x+26, y+2.6), (x+20, y+3.4)]
        self.oval(x+20, y+1, 9, 5, None, foam, 18, .7)
        self.block(head, lit(scale, .1), 6, .8)
        self.dot(x+22.5, y-.4, .7, "#f0d060")

    def beacon(self, bank):
        """A lighthouse on a mole beyond the last pier."""
        y = -178*self.yard_side
        x, stone = bank(y), mix(self.style.stone, self.mood.paper, .3)
        self.block([(x+4, y-5), (x-36, y-4), (x-50, y-9), (x-58, y), (x-50, y+9), (x-36, y+4), (x+4, y+5)], stone, 2.6, .9)
        self.round_tower(x-49, y, 6.4, 24)
        self.dot(x-49, y, 2.8, INK)
        self.dot(x-49, y, 2.1, "#f6c552")

    # -- inside the walls ---------------------------------------------------
    def city_spot(self, r, roads, margin=.72, tries=150):
        for _ in range(tries):
            x, y = self.fx.uniform(-330, 330), self.fx.uniform(-250, 250)
            if not self.inside(x, y) or self.near_site(x, y, r+5):
                continue
            if any(road_distance(x, y, a, b) < r+9 for a, b in zip(self.wall, self.wall[1:]+self.wall[:1])):
                continue
            if all(road_distance(x, y, a, b) > r*margin+w/2 for w, a, b in roads):
                self.fixtures.append((x, y, r))
                return x, y
        return None

    def city_life(self, roads):
        """Claim small plots for towers, stores, squares and workshops before houses fill in."""
        works = [("spire", 7), ("keep", 9), ("fountain", 11), ("store_yard", 14), ("walled_garden", 12), ("smithy", 11),
                 ("stable", 13), ("tower_house", 6), ("tower_house", 6), ("tower_house", 6), ("rotunda", 9), ("well_green", 9),
                 ("spire", 6), ("washing_lines", 9), ("washing_lines", 9), ("scaffold", 10), ("store_yard", 12), ("tower_house", 5)]
        roads = [(w, a, b) for w, path in roads for a, b in zip(path, path[1:]) if a != b]
        head, tail = works[:6], works[6:]
        self.fx.shuffle(tail)
        for name, r in head+tail[:9]:
            place = self.city_spot(r, roads)
            if place:
                getattr(self, name)(*place, r)

    def spire(self, x, y, r):
        self.round_tower(x, y, r*.8, 24, self.fx.choice(self.style.roofs), True)

    def tower_house(self, x, y, r):
        self.square_tower(x, y, r*1.55, self.fx.uniform(15, 21), self.fx.uniform(-.4, .4), banner=self.fx.random() < .3)

    def keep(self, x, y, r):
        a = self.fx.uniform(-.3, .3)
        self.square_tower(x, y, r*1.45, 16, a, banner=True)
        for i in range(4):
            px, py = rect(x, y, r*1.45, r*1.45, a)[i]
            self.round_tower(px, py, r*.27, 20, self.style.roofs[0])

    def fountain(self, x, y, r):
        paving = mix(self.style.stone, self.mood.paper, .5)
        self.oval(x, y, r, r*.95, paving, INK, 18, .6)
        for k in (.75, .55):
            self.oval(x, y, r*k, r*k*.95, None, mix(paving, INK, .3), 18, .35)
        self.block(ellipse_points(x, y, r*.38, r*.38, 10), lit(paving, .3), 2.4)
        self.oval(x, y, r*.29, r*.29, self.mood.shallow, INK, 10, .4)
        self.block(ellipse_points(x, y, r*.09, r*.09, 8), lit(paving, .4), 8, .5)
        self.crowd(x, y, r*.85, r*.8, 11)

    def store_yard(self, x, y, r):
        """A long warehouse with a cobbled loading yard."""
        a = self.fx.choice((0, pi/2))+self.fx.uniform(-.15, .15)
        ux, uy = -sin(a), cos(a)
        self.poly(rect(x+ux*r*.4, y+uy*r*.4, r*1.7, r*.95, a), mix(self.mood.paper, self.style.stone, .45), mix(self.mood.paper, INK, .4), .5)
        self.house(x-ux*r*.36, y-uy*r*.36, r*1.75, r*.72, a, height=11)
        self.crates(x+ux*r*.5, y+uy*r*.5, 11, r*.32)
        self.cart(x+ux*r*.62+cos(a)*r*.55, y+uy*r*.62+sin(a)*r*.55, a)
        self.crowd(x+ux*r*.5, y+uy*r*.5, r*.6, r*.3, 4)

    def walled_garden(self, x, y, r):
        green = mix(self.mood.paper, self.foliage(), .5)
        self.block(rect(x, y, r*1.7, r*1.45), mix(self.style.stone, self.mood.paper, .3), 3.4)
        self.lift(rect(x, y, r*1.5, r*1.25), 0)
        self.poly(rect(x, y, r*1.5, r*1.25), green, INK, .5)
        self.line([(x-r*.75, y), (x+r*.75, y)], lit(self.mood.paper, .3), 1.8)
        self.line([(x, y-r*.62), (x, y+r*.62)], lit(self.mood.paper, .3), 1.8)
        for dx in (-.42, .42):
            for dy in (-.34, .34):
                self.plant(x+dx*r, y+dy*r, r*.24)
        self.oval(x, y, 2.2, 2.2, self.mood.shallow, INK, 9, .5)

    def smithy(self, x, y, r):
        self.house(x-r*.2, y-r*.25, r*1.15, r*.8, 0)
        self.block(rect(x+r*.55, y-r*.3, r*.42, r*.42), "#8b7364", 12)
        self.dot(x+r*.55, y-r*.3, r*.13, "#e8823a")
        self.smoke[:0] = [self.point(x+r*.55, y-r*.3)]
        self.crates(x, y+r*.55, 5, r*.2)
        self.crowd(x+r*.4, y+r*.5, 3, 2, 3)

    def stable(self, x, y, r):
        self.poly(rect(x, y+r*.25, r*1.7, r*.95), mix(self.mood.paper, "#b98f62", .25))
        self.house(x, y-r*.42, r*1.7, r*.55, 0)
        self.fence(rect(x, y+r*.30, r*1.7, r*.85))
        for i in range(5):
            self.beast(x-r*.6+i*r*.3, y+r*.3+self.fx.uniform(-2, 2), self.fx.uniform(0, 6), .85)

    def rotunda(self, x, y, r):
        stone = mix(self.style.stone, CANVAS, .3)
        self.block(ellipse_points(x, y, r, r*.95, 20), stone, 2.5)
        for px, py in ellipse_points(x, y, r*.84, r*.80, 12):
            self.block(ellipse_points(px, py, 1, 1, 8), CANVAS, 8, .4)
        self.stacked = True
        self.cone(ellipse_points(x, y, r*.70, r*.67, 16), self.fade(self.style.roofs[0]), 9)
        self.stacked = False
        self.dot(x, y, 1, "#f0d27a")

    def well_green(self, x, y, r):
        self.oval(x, y, r, r*.85, mix(self.mood.paper, self.foliage(), .4), None, 14)
        self.plant(x-r*.3, y-r*.2, r*.42)
        self.block(ellipse_points(x+r*.4, y+r*.25, 1.9, 1.9, 9), mix(self.style.stone, CANVAS, .3), 2.4, .6)
        self.dot(x+r*.4, y+r*.25, 1.1, self.mood.deep)
        self.crowd(x+r*.2, y+r*.4, r*.5, r*.3, 4)

    def washing_lines(self, x, y, r):
        f = self.fx
        self.house(x-r*.6, y, r*.9, r*.6, pi/2)
        self.house(x+r*.6, y, r*.9, r*.6, pi/2)
        for dy in (-.35, .0, .35):
            self.line([(x-r*.45, y+dy*r), (x+r*.45, y+dy*r)], INK, .3)
            for i in range(4):
                cloth = rect(x-r*.26+i*r*.17, y+dy*r+.6, r*.12, 1.7)
                self.lift(cloth, 5)
                self.poly(cloth, f.choice(("#efe6d2", "#b5533c", "#56708a", "#d1a04a", "#efe6d2")), INK, .25)

    def scaffold(self, x, y, r):
        """Something is always half built."""
        stone = mix(self.style.stone, CANVAS, .2)
        for u, v, w, h in ((-.55, 0, .16, 1.2), (.55, .12, .16, .95), (0, -.55, 1.1, .16)):
            self.block(rect(x+u*r, y+v*r, w*r, h*r), stone, self.fx.uniform(5, 9), .7)
        for t in (-.3, 0, .3):
            self.lift_line([(x-r*.7, y+t*r), (x+r*.7, y+t*r)], 9, .8)
            self.line([(x-r*.7, y+t*r), (x+r*.7, y+t*r)], WOOD, .9)
            self.line([(x+t*r, y-r*.7), (x+t*r, y+r*.6)], WOOD, .7)
        self.crates(x, y+r*.55, 6, r*.25)
        self.crowd(x, y, r*.6, r*.5, 5)
