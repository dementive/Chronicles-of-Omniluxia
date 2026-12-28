"""City plans for Visit City, painted with the sunlit ink renderer."""
from dataclasses import replace
from math import atan2, cos, hypot, pi, sin
from random import Random

from PIL import Image, ImageDraw

from atlas_plots import inside, neighborhood_plots, softened
from cultural_styles import STREET_ANGLES
from frontage import build_town
from outlines import CITY_PLANS, PLANS, SAME_WALLS, irregular_wall, shoreline
from scenery import CANVAS, WOOD, Scenery
from sunlit_ink import (INK, LANDSCAPE_MOODS, SunlitInk, ellipse_points, lit, mix, rect,
                        road_distance, shade)

# Landmark footprints and proposed label bearing in the plan's local space.
SITES = {
    "library": (-147, -150, 44, 34, 0, -62),
    "market": (6, -18, 49, 35, 0, -57),
    "arena": (198, 91, 63, 44, 20, -66),
    "tavern": (85, 197, 37, 28, 0, 55),
    "guild": (-89, 112, 36, 27, 0, 52),
    "tower": (175, -159, 22, 24, 48, -39),
    "folk": (-243, 90, 31, 25, -63, 44),
    "academy": (67, -149, 47, 33, 1, -59),
    "gate": (-346, -18, 29, 22, -14, -48),
}


def crossings(lane, path):
    """Points where a street passes through an old wall."""
    found = []
    for a, b in zip(lane, lane[1:]):
        for c, d in zip(path, path[1:]):
            ux, uy, vx, vy = b[0]-a[0], b[1]-a[1], d[0]-c[0], d[1]-c[1]
            cross = ux*vy-uy*vx
            if cross:
                t = ((c[0]-a[0])*vy-(c[1]-a[1])*vx)/cross
                s = ((c[0]-a[0])*uy-(c[1]-a[1])*ux)/cross
                if 0 <= t <= 1 and 0 <= s <= 1:
                    found.append((a[0]+ux*t, a[1]+uy*t))
    return found


class AtlasDrawing(Scenery, SunlitInk):
    def __init__(self, style, seed, regular=False):
        super().__init__(replace(style, angle=STREET_ANGLES[style.roof]), seed)
        self.rng = Random(seed)
        self.mood_name = LANDSCAPE_MOODS.get(style.landscape, "plain")
        self.taken = []         # countryside already in use: x, y, radius
        self.peaks = []         # the part of it that is mountain
        self.fixtures = []      # towers, yards and squares inside the walls
        self.sites = dict(SITES)
        self.outline = None if regular else PLANS.get(CITY_PLANS.get(SAME_WALLS.get(style.key, style.key)))
        self.inlet = []
        self.cliffs = []        # rock faces inside the town, which no house may cross
        self.grown = False
        self.lots = {}          # plots kept for buildings the territory may raise
        self.lot_boxes = []     # the ones in town, in plan coordinates: x, y, width, height
        self.lot_shapes = []    # and their outlines
        self.road_boxes = []    # the ones astride the main street, which stays open between them
        self.yard_side = 1 if seed % 2 else -1
        self.wall = self.boundary()
        self.roads = self.street_plan()

    def boundary(self):
        plan = self.style.plan
        if plan in ("grid", "terraces", "blocks"):
            return [(-346, -18), (-346, -182), (-278, -257), (231, -257),
                    (343, -189), (353, 160), (270, 265), (-239, 265), (-346, 162)]
        if plan in ("diamond", "angled"):
            return [(-346, -18), (-313, -167), (-163, -252), (75, -261), (250, -218),
                    (359, -87), (334, 138), (217, 247), (-48, 271), (-263, 229), (-338, 126)]
        rings = ellipse_points(0, -4, 351, 275, 24, pi)
        rings[0] = (-346, -18)
        if plan in ("winding", "lanes", "fan"):
            for i in range(1, len(rings)):
                x, y = rings[i]
                rings[i] = (x + self.rng.uniform(-15, 15), y + self.rng.uniform(-13, 13))
        return rings

    def street_plan(self):
        plan = self.style.plan
        main = [(-346, -18), (-246, -30), (-123, -19), (6, -18), (336, -18)]
        roads = [(17, main)]
        if plan in ("rings", "radial"):
            for rx, ry in ((113, 83), (242, 175)):
                ring = ellipse_points(6, -18, rx, ry, 32)
                roads.append((10, ring + ring[:1]))
            for bearing in (30, 62, 97, 128, 150, 210, 232, 263, 298, 330):
                a = bearing*pi/180
                roads.append((9, [(6+30*cos(a), -18+30*sin(a)), (6+480*cos(a), -18+480*sin(a))]))
        elif plan == "fan":
            # Avenues spread from the gate like the ribs of a fan, crossed by curving streets.
            gx, gy = -294, -18
            for bearing in (-62, -36, -15, 15, 36, 62):
                a = bearing*pi/180
                roads.append((9, [(gx+r*cos(a), gy+r*sin(a)) for r in (46 if abs(bearing) > 20 else 118, 380, 760)]))
            for r in (118, 214, 312, 414, 522):
                roads.append((10, [(gx+r*cos(a), gy+r*sin(a)) for a in (i*pi/30 for i in range(-14, 15))]))
        else:
            offsets = {
                "grid": (0, 0, 0), "diamond": (22, -20, 21), "winding": (27, -16, 33),
                "terraces": (5, 2, -7), "lanes": (13, -8, 13),
                "angled": (-24, 11, -22), "blocks": (8, 15, -8),
            }[plan]
            a, b, c = offsets
            for y in (-204, -92, 59, 151, 225):
                roads.append((10 if plan != "terraces" else 13,
                              [(-356, y+a*.4), (-188, y+b*.4), (-18, y),
                               (150, y+c*.5), (360, y+a*.6)]))
            columns = (-284, -208, -108, -42, 53, 125, 252, 306)
            if plan == "lanes":
                columns = (-260, -100, 105, 264)
            for x in columns:
                roads.append((10, [(x+a, -270), (x+b, -134), (x, -18),
                                   (x+c, 105), (x-b, 265)]))
        return roads

    def footprints(self):
        """Ellipses the wall must enclose: x, y, rx, ry with room for a street behind the rampart."""
        return [(x, y, rx+26, ry+26) for key, (x, y, rx, ry, _, _) in self.sites.items() if key != "gate"]

    def grow(self):
        """Swap the ideal circuit for one with history. Landmarks, and so their buttons, stay put."""
        plan = self.outline
        if not plan or self.grown:
            return
        self.grown = True
        self.wall = irregular_wall(plan, self.wall, self.footprints(), self.style.key)
        self.roads = self.street_plan() + [(width, list(path)) for width, path in plan.lanes]
        if plan.water:
            self.inlet = shoreline(plan.water, self.wall)

    def inside(self, x, y):
        return inside(x, y, self.wall)

    def near_site(self, x, y, margin=0):
        pad = margin*.58
        if any(abs(x-cx) < w/2+pad and abs(y-cy) < h/2+pad for cx, cy, w, h in (*self.lot_boxes, *self.road_boxes)):
            return True
        return (any(((x-cx)/(rx+margin))**2 + ((y-cy)/(ry+margin))**2 < 1
                    for key, (cx, cy, rx, ry, _, _) in self.sites.items() if key not in self.lots)
                or any(hypot(x-cx, y-cy) < r + margin*.55 for cx, cy, r in self.fixtures))

    def harbor_shore(self, y):
        return -427 + 24*cos(y*.009) + 10*sin(y*.027)

    def harbor_piers(self):
        return ((-76, 59), (0, 76), (76, 64))

    # -- landmarks ----------------------------------------------------------
    def plaza(self, x, y, rx, ry, wash):
        """Each people paves its public ground differently."""
        roof = self.style.roof
        seam = mix(wash, INK, .30)
        if roof in ("round", "cap", "leaf", "nurago", "hearth"):
            edges = 12 if roof == "leaf" else 24
            self.block(ellipse_points(x, y, rx*.90, ry*.89, edges), wash, 1.2)
            self.oval(x, y, rx*.79, ry*.77, None, seam, edges, .4)
            return
        self.block(rect(x, y, rx*1.68, ry*1.67), wash, 1.2)
        if roof in ("step", "gable", "barrel", "jetty", "cupola", "hull"):
            for offset in range(-int(ry*.70), int(ry*.76), 4):
                self.line([(x-rx*.80, y+offset), (x+rx*.80, y+offset)], seam, .28)
                for u in range(-int(rx*.76), int(rx*.76), 6):
                    dx = u + (3 if offset // 4 % 2 else 0)
                    self.line([(x+dx, y+offset), (x+dx, min(y+offset+4, y+ry*.8))], seam, .24)
        elif roof in ("hip", "swept"):
            for sign in (-1, 1):
                self.poly(rect(x+sign*rx*.34, y+ry*.26, rx*.34, ry*.44), mix(wash, self.foliage(), .7), seam, .5)
            self.line([(x, y-ry*.70), (x, y+ry*.73)], seam, .8)

    def district(self, key):
        x, y, rx, ry, _, _ = self.sites[key]
        wash = mix(shade(self.style.stone, 27), self.mood.paper, .25)
        f = self.fx
        if key == "arena":
            for r, height in ((1, 15), (.9, 12), (.8, 8.5), (.68, 0)):
                self.lift(ellipse_points(x, y, rx*r*.94, ry*r*.93, 40), height)
                self.oval(x, y, rx*r*.94, ry*r*.93, lit(wash, .15) if r > .7 else mix("#d3b27c", self.mood.paper, .2), INK, 40)
            for a in range(32):
                angle = a*pi/16
                self.line([(x+rx*r*cos(angle), y+ry*r*sin(angle)) for r in (.64, .93)], INK, .5)
            for _ in range(130):
                a, r = f.uniform(0, 2*pi), f.uniform(.69, .90)
                self.dot(x+rx*r*cos(a), y+ry*r*sin(a), .62, f.choice(("#b5533c", "#56708a", "#8a9a5b", "#d1a04a", "#7a5a72", "#6b4f3c")))
            for dx, dy in ((-7, 1), (-2, -1), (9, 5), (13, 3)):
                self.person(x+dx, y+dy)
            for sign in (-1, 1):
                self.house(x+sign*58, y, 15, 14, 0, height=17)
                self.flag(x+sign*58, y)
            return
        if key == "gate":
            stone = mix(self.style.stone, self.mood.paper, .25)
            self.block(rect(x, y, 15, 30), stone, 14, 1)
            self.poly(rect(x, y, 9, 13), lit(stone, -.15), INK, .5)
            for offset in (-16, 16):
                if self.style.wall in ("bastion", "brick", "earth", "palisade"):
                    self.square_tower(x, y+offset, 17, 20, color=WOOD if self.style.wall == "palisade" else None, banner=True)
                else:
                    self.round_tower(x, y+offset, 9.5, 20, self.style.roofs[0], True)
            self.crowd(x-19, y, 6, 4, 6)
            self.cart(x-27, y+1, 0)
            return
        self.plaza(x, y, rx, ry, wash)
        self.stacked = True
        if key == "market":
            for dy in (-23, 23):
                for dx in (-34, -17, 0, 17, 34):
                    self.house(x+dx, y+dy, 12, 8, 0, roof="gable" if self.style.roof != "flat" else "flat")
            self.stacked = False
            for _ in range(15):
                sx, sy = x+f.uniform(-29, 29), y+f.uniform(-13, 13)
                if hypot(sx-x, sy-y) > 11:
                    self.stall(sx, sy, f.choice((0, 0, pi/2)))
            self.block(ellipse_points(x, y, 6.5, 5.5, 8), lit(wash, .2), 3)
            self.block(ellipse_points(x, y, 1.6, 1.6, 8), CANVAS, 11, .6)
            self.crowd(x, y, 33, 16, 46)
        elif key == "tower":
            for r, height, fill in ((17, 1, wash), (13, 9, self.style.stone)):
                self.block(ellipse_points(x, y, r, r, 8), mix(fill, self.mood.paper, .2), height)
            self.cone(ellipse_points(x, y, 9.5, 9.5, 8), self.fade(self.style.roofs[0], -.1), 20)
            for a, b in ellipse_points(x, y, 14.5, 14.5, 8, pi/8):
                self.block(ellipse_points(a, b, 1.2, 1.2, 6), "#a99bd0", 4, .4)
        elif key == "folk":
            for dx, dy in ((-14, -7), (12, -8), (0, 13)):
                self.house(x+dx, y+dy, 17, 14, dx*.03, roof="round")
            self.smoke.append(self.point(x+12, y-8))
            self.stacked = False
            self.crowd(x, y, 6, 4, 4)
        elif key in ("library", "academy"):
            self.house(x, y-ry*.48, rx*1.42, 15, 0)
            for dx in (-rx*.60, rx*.60):
                self.house(x+dx, y+4, ry*1.15, 12, pi/2)
            self.stacked = False
            for dx in (-13, 13):
                self.plant(x+dx, y+9, 5, "leafy")
            if key == "academy":
                self.stacked = True
                self.block(ellipse_points(x, y+11, 5.5, 5.5, 8), lit(wash, .2), 2)
                self.oval(x, y+11, 3.2, 3.2, "#a99bd0", INK, 8, .5)
                self.stacked = False
                self.round_tower(x+rx*.60, y-ry*.48, 6, 23, self.style.roofs[0], True)
            else:
                self.block(rect(x, y+6, 7, 5), CANVAS, 3, .5)
            self.crowd(x, y+ry*.62, rx*.5, 3, 7)
        else:
            self.house(x-7, y-7, rx*1.12, ry*.73, 0)
            self.house(x+rx*.52, y+6, ry*.83, 11, pi/2)
            self.stacked = False
            if key == "tavern":
                for i in range(5):
                    tx, ty = x-20+i*7, y+ry*.42+(i % 2)*4
                    self.block(ellipse_points(tx, ty, 1.7, 1.7, 9), WOOD, 2.2, .45)
                    for side in (-1, 1):
                        self.person(tx+side*2.8, ty+.6)
                self.crates(x-24, y+3, 6, 1.8)
                self.smoke.append(self.point(x-7, y-7))
            else:
                self.block(rect(x-7, y+ry*.47, 7, 4.5), WOOD, 3, .6)
                self.flag(x-19, y-9)
                self.crowd(x-6, y+ry*.55, 12, 3, 8)
        self.stacked = False

    def stall(self, x, y, a):
        """Striped market awning."""
        color = self.fx.choice((*self.style.roofs, "#b5533c", "#56708a", "#c99a3f"))
        self.lift(rect(x, y, 6.4, 4.4, a), 4)
        for i in range(5):
            u = -2.56+i*1.28
            self.poly(rect(x+u*cos(a), y+u*sin(a), 1.3, 4.4, a), CANVAS if i % 2 else mix(color, self.mood.paper, .1))
        self.poly(rect(x, y, 6.4, 4.4, a), None, INK, .5)

    def civic_works(self):
        """Draw fixed infrastructure between the streets and buildings."""

    def plots(self):
        return neighborhood_plots(self.wall, self.style, self.rng)

    def wall_path(self):
        return self.wall + self.wall[:1]

    def road_clip(self):
        return self.wall

    def approach(self):
        return [(-650, 7), (-490, -8), self.wall[0]]

    def road_curves(self):
        bend = {"grid": 2, "terraces": 2, "winding": 9, "fan": 0,
                "radial": 5, "rings": 6, "lanes": 4}.get(self.style.plan, 4)
        return [(width, softened([
            path[0],
            *((x+bend*sin(y*.018)*cos(x*.008), y+bend*sin(x*.015)*cos(y*.006)) for x,y in path[1:-1]),
            path[-1],
        ])) for width, path in self.roads]

    # -- composition --------------------------------------------------------
    def paper_and_landscape(self):
        self.lay_paper(self.fx.randrange(1 << 30))

    def lane(self, path, width):
        """Trodden ground with wheel ruts."""
        pale = mix(self.mood.paper, (255, 248, 224), .42)
        self.line(path, pale, width)
        for offset in (-width*.19, width*.19):
            self.line([(x, y+offset) for x, y in path], mix(pale, INK, .18), .38)

    def streets(self, roads, clip):
        f = self.fx
        pale = mix(self.mood.paper, (255, 248, 224), .42)
        town = mix(self.mood.paper, self.style.stone, .36)
        base, layer = self.image, self.image.copy()
        self.image, self.draw = layer, ImageDraw.Draw(layer)
        if clip:
            self.poly(clip, town)
        segments = [(w, a, b) for w, path in roads for a, b in zip(path, path[1:]) if a != b]
        closed = self.lot_boxes
        for width, path in sorted(roads):
            self.line(path, pale, width+1)
        for shape in self.lot_shapes:
            self.poly(shape, town)
        pebble, rut = mix(self.mood.paper, INK, .42), mix(pale, INK, .18)
        for width, a, b in segments:
            length = hypot(b[0]-a[0], b[1]-a[1])
            nx, ny = -(b[1]-a[1])/length, (b[0]-a[0])/length
            for _ in range(int(length*.42)):
                t, side = f.random(), f.choice((-1, 1))*(width/2+f.gauss(.3, 1.2))
                x, y = a[0]+(b[0]-a[0])*t+nx*side, a[1]+(b[1]-a[1])*t+ny*side
                if any(abs(x-cx) < w/2 and abs(y-cy) < h/2 for cx, cy, w, h in closed):
                    continue
                if not any(road_distance(x, y, p, q) < w/2-1 for w, p, q in segments):
                    self.dot(x, y, f.choice((.25, .4, .6)), pebble)
            if width > 7 and not any(abs((a[0]+b[0])/2-cx) < w/2+8 and abs((a[1]+b[1])/2-cy) < h/2+8 for cx, cy, w, h in closed):
                for side in (-width*.17, width*.17):
                    if f.random() < .75:
                        self.line([(a[0]+nx*side, a[1]+ny*side), (b[0]+nx*side, b[1]+ny*side)], rut, .35)
        if clip:
            mask = Image.new("1", layer.size)
            ImageDraw.Draw(mask).polygon(self.pixels(clip), fill=1)
            base.paste(layer, mask=mask)
            self.image = base
        self.draw = ImageDraw.Draw(self.image)

    def passersby(self, roads):
        f = self.fx
        for width, path in roads:
            for a, b in zip(path, path[1:]):
                if f.random() < .55:
                    t = f.random()
                    x, y = a[0]+(b[0]-a[0])*t, a[1]+(b[1]-a[1])*t
                    if self.inside(x, y) and not any(abs(x-cx) < w/2+4 and abs(y-cy) < h/2+4
                                                     for cx, cy, w, h in self.lot_boxes):
                        self.crowd(x, y, width*.4, width*.3, f.choice((1, 2, 3)))
                        if width > 9 and f.random() < .16:
                            self.cart(x, y, atan2(b[1]-a[1], b[0]-a[0]))

    def ramparts(self, border):
        s, f = self.style, self.fx
        kind = s.wall
        width = {"hedge": 9, "palisade": 6.5, "earth": 11, "bastion": 13, "cyclopean": 13}.get(kind, 10)
        tone = {"palisade": WOOD, "hedge": self.foliage()}.get(kind, s.stone)
        stone = mix(tone, self.mood.paper, .28 if kind != "hedge" else 0)
        self.lift_line(border, {"hedge": 7, "earth": 8}.get(kind, 11), width+2)
        self.line(border, INK, width+2)
        self.line(border, stone, width)
        self.line(border, lit(stone, .25), width*.52)
        if kind == "glazed":                            # a band of blue tile the whole way round
            self.line(border, INK, width*.30)
            self.line(border, "#5f9aa0", width*.19)
        for a, b in zip(border, border[1:]):
            length = hypot(b[0]-a[0], b[1]-a[1])
            dx, dy = (b[0]-a[0])/length, (b[1]-a[1])/length
            angle, t = atan2(dy, dx), 2.0
            step = {"palisade": 2.6, "hedge": 4.6}.get(kind, 4.1)
            while t < length-1:
                x, y = a[0]+dx*t, a[1]+dy*t
                if kind == "palisade":
                    self.dot(x, y, 1.75, INK)
                    self.dot(x, y, 1.35, lit(stone, f.uniform(-.1, .3)))
                elif kind == "hedge":
                    self.stacked = True
                    for side in (-width*.28, width*.28):
                        self.plant(x-dy*side, y+dx*side, 2.9, "leafy")
                    self.stacked = False
                elif kind == "cyclopean":               # fitted boulders, no two alike
                    for side in (-width*.27, width*.27):
                        spot = x-dy*side+f.uniform(-.5, .5), y+dx*side+f.uniform(-.5, .5)
                        ring = [(spot[0]+(u-spot[0])*f.uniform(.8, 1.1), spot[1]+(v-spot[1])*f.uniform(.8, 1.1))
                                for u, v in ellipse_points(*spot, 3.1, 3.1, 6, f.uniform(0, 1))]
                        self.poly(ring, lit(stone, f.uniform(-.12, .30)), INK, .42)
                    if f.random() < .03:
                        self.person(x, y)
                else:
                    for side in (-width*.40, width*.40):
                        self.poly(rect(x-dy*side, y+dx*side, 2.5, 2.1, angle), lit(stone, f.uniform(.1, .4)), INK, .4)
                    if f.random() < .035:
                        self.person(x, y)
                t += step
        for index, (x, y) in enumerate(self.tower_posts(border)):
            banner = index % 3 == 0
            if kind in ("bastion", "brick"):
                self.square_tower(x, y, 21, 17, .1, banner=banner)
            elif kind == "glazed":
                self.square_tower(x, y, 16, 17, .1, banner=False)
                self.stacked = True
                self.dome(x, y, 6.2, 6, "#4d8791", 6, 8)
                self.stacked = False
            elif kind == "cyclopean":
                self._tower_of_stones(x, y, 11.5 if banner else 9.5, 17, stone, s.roofs[0])
            elif kind == "earth":
                self.square_tower(x, y, 17, 14, .1, banner=banner)
            elif kind == "palisade":
                self.square_tower(x, y, 14, 17, .1, WOOD, banner)
            elif kind == "hedge":
                self.plant(x, y, 13, "leafy")
            else:
                self.round_tower(x, y, 10.5, 19, s.roofs[0], banner)

    def tower_posts(self, border):
        """Towers at the corners, and along any curtain too long to watch from them."""
        posts = []
        for a, b in zip(border, border[1:]):
            length = hypot(b[0]-a[0], b[1]-a[1])
            count = max(1, round(length/115))
            posts += [(a[0]+(b[0]-a[0])*i/count, a[1]+(b[1]-a[1])*i/count) for i in range(count)]
        kept = []
        for x, y in posts[1:]:
            if hypot(x-border[0][0], y-border[0][1]) > 46 and all(hypot(x-u, y-v) > 48 for u, v in kept):
                kept.append((x, y))
        return kept

    def old_rampart(self, path):
        """An inner wall the city outgrew: lower, breached, with houses crowding it."""
        stone = mix(self.style.stone, self.mood.paper, .34)
        gates = [(x, y) for width, lane in self.roads if width > 7 for x, y in crossings(lane, path)]
        for a, b in zip(path, path[1:]):
            steps = max(1, round(hypot(b[0]-a[0], b[1]-a[1])/4))
            for i in range(steps):
                x, y = a[0]+(b[0]-a[0])*(i+.5)/steps, a[1]+(b[1]-a[1])*(i+.5)/steps
                if any(hypot(x-u, y-v) < 11 for u, v in gates) or not self.inside(x, y):
                    continue
                angle = atan2(b[1]-a[1], b[0]-a[0])
                self.lift(rect(x, y, 4.6, 6, angle), 8)
                self.poly(rect(x, y, 4.4, 6.6, angle), INK)
                self.poly(rect(x, y, 4.4, 5, angle), lit(stone, .12 if i % 2 else 0))
        for u, v in gates:
            if self.inside(u, v):
                for side in (-13, 13):
                    self.square_tower(u, v+side, 9.5, 13)
        for x, y in path:
            if self.inside(x, y):
                self.round_tower(x, y, 6, 12)

    def wards(self):
        """Fort, citadel or headland fane that gives an irregular plan its reason."""
        plan, f = self.outline, self.fx
        if not plan:
            return
        if plan.castra:
            x, y, angle = plan.castra
            self.fixtures.append((x, y, 40))
            self.poly(rect(x, y, 84, 66, angle), mix(self.mood.paper, self.style.stone, .45), mix(self.mood.paper, INK, .5), .5)
            for v in (-24, -8, 12, 27):
                for u in (-21, 21):
                    self.house(x+u*cos(angle)-v*sin(angle), y+u*sin(angle)+v*cos(angle), 33, 9, angle, self.style.roofs[0])
            for i in range(24):
                u, v = -27+i % 12*5, 1.5+i//12*2.6
                self.person(x+u*cos(angle)-v*sin(angle), y+u*sin(angle)+v*cos(angle))
            self.flag(x, y+2)
        if plan.citadel:
            cx, cy = plan.citadel
            for _ in range(260):
                x, y, r = cx+f.uniform(-170, 190), f.uniform(-350, -205), f.uniform(11, 23)
                if hypot(x-cx, y-cy) < r+27 or not self.inside(x, y) or self.near_site(x, y, r+6):
                    continue
                if any(road_distance(x, y, a, b) < r+12 for a, b in zip(self.wall, self.wall[1:]+self.wall[:1])):
                    continue
                if any(road_distance(x, y, a, b) < r*.8+w/2 for w, path in self.roads for a, b in zip(path, path[1:])
                       if a != b and w < 9):
                    continue
                self.crag(x, y, r, r*.8, .5)
                self.fixtures.append((x, y, r*.9))
            self.fixtures.append((cx, cy, 24))
            self.yard(cx, cy, 25, 22)
        if plan.dome:
            self.fixtures.append((*plan.dome, 33))

    def crown_wards(self):
        """Tall works drawn after the walls so they stand clear of them."""
        plan = self.outline
        if plan and plan.citadel:
            x, y = plan.citadel
            self.keep(x, y, 19)
            self.house(x-23, y+17, 17, 9, .4)
            self.crowd(x+4, y+22, 9, 4, 6)
        if plan and plan.dome:
            x, y = plan.dome
            stone = mix(self.style.stone, CANVAS, .35)
            self.stacked = True
            self.block(rect(x, y, 62, 52), stone, 1.6)
            self.paving(rect(x, y, 62, 52), stone)
            self.block(rect(x, y, 42, 36), lit(stone, .15), 8)
            for dx, dy, rx, ry in ((-19, 0, 9, 12), (19, 0, 9, 12), (0, -16, 11, 7), (0, 16, 11, 7)):
                self.dome(x+dx, y+dy, rx, ry, "#8aa0a6", 5, 8, None)
            self.block(ellipse_points(x, y, 16.5, 15.5, 20), lit(stone, .25), 4)
            self.dome(x, y, 14.5, 13.6, "#7f98ae", 12, 16)
            self.stacked = False
            for dx in (-28, 28):
                for dy in (-23, 23):
                    self.round_tower(x+dx, y+dy, 3.2, 19, self.style.roofs[0])
            self.crowd(x, y+30, 20, 3, 14)

    def draw_city(self):
        self.grow()
        self.paper_and_landscape()
        self.lane(softened(self.approach()), 13)
        plots = self.plots()
        self.waterfront()
        self.countryside()
        roads = self.road_curves()
        self.streets(roads, self.road_clip())
        self.civic_works()
        self.wards()
        self.city_life(roads)
        border = self.wall_path()
        denser = [replace(p, spacing=p.spacing*.86, max_frontage=60) if p.spacing > 12 else p for p in plots]
        old = self.outline.inner_wall if self.outline else ()
        self.stacked = bool(self.cliffs)        # houses on a shelf of rock stand as high as the shelf
        build_town(self, denser, roads, [border, old, *self.cliffs])
        self.street_trees()
        self.passersby(roads)
        self.stacked = False
        self.old_rampart(old)
        self.ramparts(border)
        self.crown_wards()
        for key in self.sites:
            if key == "gate" or not self.lots or key == "library" and key not in self.lots:
                self.district(key)

    def unturn(self, x, y):
        """The plan point drawn at a sheet position; the reverse of point()."""
        ox, oy = self.point(0, 0)
        (ux, uy), (vx, vy) = self.point(1, 0), self.point(0, 1)
        a, b, c, d = ux-ox, vx-ox, uy-oy, vy-oy
        det = a*d-b*c
        return (d*(x-ox)-b*(y-oy))/det, (a*(y-oy)-c*(x-ox))/det

    def sailing_lane(self):
        """1 or 2 when open sea runs the whole left or right edge of the sheet, else 0."""
        if not self.harbor():
            return 0
        side = 1 if self.style.mirror > 0 else 2
        edge = [self.unturn(60 if side == 1 else 1140, y) for y in range(0, 781, 20)]
        return side if all(x < self.harbor_shore(y)-6 for x, y in edge) else 0

    def reserve(self, lots, kinds):
        """Keep plots clear: houses fill the ones in town, and nothing at all grows on those outside."""
        self.lots = lots
        for lot in lots.values():
            kind, (x, y) = kinds[lot.key], lot.center
            w, h = kind.lot
            if kind.where == "city":
                # Plots turn with the streets, so they are square in the plan.
                cx, cy = self.unturn(x, y)
                self.lot_boxes.append((cx, cy, w, h))
                self.lot_shapes.append(ellipse_points(cx, cy, w/2, h/2, 40) if kind.round else rect(cx, cy, w, h))
                continue
            if kind.where == "road":
                self.road_boxes.append((*self.unturn(x, y), w, h))
            steps = max(1, round(max(w, h)/20))
            for i in range(steps):
                t = (i+.5)/steps-.5
                spot = self.unturn(x+(w-h)*t*(w > h), y+(h-w)*t*(h > w))
                self.taken.append((*spot, min(w, h)*.62+5))

    def street_trees(self):
        """Shade along the avenue, planted where the statues of a greater city would leave room for it."""
        for x, y, w, h in self.road_boxes:
            if w > 60:
                for dx in (-20, 0, 20):
                    for side in (-1, 1):
                        self.plant(x+dx, y+side*13.4, 3.4, "leafy")

    def flights(self):
        """Gulls over water, doves over town, and a pair of kites hanging above the fields."""
        f = self.fx
        self.flocks = [(f.uniform(420, 780), f.uniform(230, 560), 9, 17, 3.0, "#f7f3e6"),
                       (f.uniform(120, 1050), f.choice((70, 700)), 2, 26, 6.5, "#6b5340")]
        if self.harbor():
            for y in (-90, 120):
                self.flocks.append((*self.point(self.harbor_shore(y)-55, y), 8, 26, 3.6, "#fbfaf4"))
        elif self.mood_name in ("dunes", "caldera"):
            self.flocks.append((f.uniform(150, 1000), f.uniform(80, 200), 4, 22, 5.5, "#3b302a"))

    def render(self):
        self.draw_city()
        self.flights()
        return self.finish(self.wall)
