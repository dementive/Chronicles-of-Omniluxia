"""Pen, paper and sunlight for the Visit City atlases.

Everything is drawn twice: once in color, and once as a height into a gray map.
finish() lights the sheet from that height map, so each wall, roof and tree
casts one consistent shadow, including onto its neighbors.
"""
from dataclasses import dataclass
from math import cos, hypot, pi, sin
from random import Random

import cv2
import numpy as np
from PIL import Image, ImageColor, ImageDraw

SIZE = (1200, 780)
SCALE = 4                 # master pixels per pace
INK = "#2c211a"
SUN = (-.76, -.65)        # direction toward the light, upper left
SHADOW_LENGTH = 1.65      # paces of shadow per pace of height
HEIGHT_STEP = 6           # gray levels per pace of height, so 42 paces is the ceiling
SUNLIGHT, SHADE = (255, 244, 214), (58, 54, 80)


@dataclass(frozen=True)
class Mood:
    paper: tuple
    shadow: tuple         # multiplied into everything the sun misses
    wash: float           # how far roofs fade toward the paper
    green: tuple | None
    deep: tuple = (46, 110, 114)
    shallow: tuple = (150, 188, 164)
    grade: tuple = (255, 255, 255)
    trees: tuple = ("leafy",)
    copses: int = 60


MOODS = {
    "plain": Mood((246, 227, 176), (116, 126, 178), .24, None),
    "grove": Mood((222, 212, 166), (92, 108, 134), .12, (112, 138, 84), copses=170),
    "jungle": Mood((216, 210, 150), (80, 104, 118), .16, (92, 130, 70), (30, 100, 100), (128, 176, 140),
                   trees=("leafy", "palm", "leafy"), copses=190),
    "taiga": Mood((226, 218, 184), (102, 116, 150), .24, (104, 126, 104), (40, 88, 106), (138, 170, 166),
                  trees=("conifer", "conifer", "leafy"), copses=130),
    "snow": Mood((236, 240, 240), (120, 150, 196), .50, (168, 190, 188), (36, 92, 122), (150, 194, 206),
                 (250, 253, 255), ("conifer",), 90),
    "stone": Mood((228, 217, 188), (104, 114, 152), .30, (132, 144, 106), (40, 88, 104), (140, 174, 170),
                  trees=("conifer", "leafy"), copses=60),
    "dunes": Mood((248, 216, 154), (134, 116, 160), .22, (142, 150, 88), (50, 120, 116), (156, 190, 150),
                  (255, 252, 244), ("palm", "scrub", "scrub"), 26),
    "scrub": Mood((244, 220, 168), (124, 120, 168), .22, (150, 152, 96), trees=("scrub", "leafy", "scrub"), copses=54),
    "fungi": Mood((228, 212, 184), (106, 98, 146), .18, (140, 146, 104), (54, 92, 112), (160, 172, 170),
                  trees=("cap", "cap", "leafy"), copses=95),
    "marsh": Mood((220, 210, 160), (96, 108, 134), .20, (122, 134, 82), (64, 100, 86), (146, 162, 122),
                  trees=("leafy", "scrub"), copses=95),
    "cavern": Mood((198, 194, 196), (82, 84, 132), .30, (124, 140, 140), (30, 66, 96), (106, 140, 158),
                   (240, 244, 255), ("cap", "scrub"), 30),
    "caldera": Mood((214, 192, 172), (92, 78, 112), .22, (132, 126, 92), trees=("scrub", "bare", "bare"), copses=46),
}
LANDSCAPE_MOODS = {
    "groves": "grove", "deep_groves": "grove", "jungle": "jungle", "jungle_harbor": "jungle",
    "conifers": "taiga", "taiga_harbor": "taiga", "forest_pass": "taiga", "snow": "snow",
    "outcrops": "stone", "alpine": "stone", "pass": "stone", "cliffs": "stone",
    "mountain_harbor": "stone", "marble_pass": "stone", "dunes": "dunes", "scrub": "scrub",
    "grassland": "scrub", "salt_harbor": "dunes", "fungi": "fungi", "fungi_harbor": "fungi",
    "marsh_harbor": "marsh", "cavern": "cavern", "caldera": "caldera",
}


def ellipse_points(x, y, rx, ry, count, start=0):
    return [(x + rx * cos(start + i * 2*pi/count), y + ry * sin(start + i * 2*pi/count))
            for i in range(count)]


def rect(x, y, w, h, angle=0):
    return [(x + u*cos(angle) - v*sin(angle), y + u*sin(angle) + v*cos(angle))
            for u, v in ((-w/2, -h/2), (w/2, -h/2), (w/2, h/2), (-w/2, h/2))]


def rgb(color):
    return ImageColor.getrgb(color) if isinstance(color, str) else tuple(color)


def shade(color, amount):
    return tuple(max(0, min(255, c + amount)) for c in rgb(color))


def mix(a, b, t):
    return tuple(round(x + (y-x)*t) for x, y in zip(rgb(a), rgb(b)))


def lit(color, amount):
    """Warm toward sunlight for positive amounts, cool toward shade for negative."""
    return mix(color, SUNLIGHT, amount) if amount > 0 else mix(color, SHADE, -amount)


def road_distance(x, y, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    t = min(1, max(0, ((x-a[0])*dx + (y-a[1])*dy) / (dx*dx + dy*dy)))
    return hypot(x-a[0]-t*dx, y-a[1]-t*dy)


def noise(seed, shape, blur):
    h, w = shape
    grain = np.random.default_rng(seed).random((max(2, h//blur), max(2, w//blur)), dtype=np.float32)
    return cv2.resize(grain, (w, h), interpolation=cv2.INTER_CUBIC)


class SunlitInk:
    """Drawing primitives in the plan's local space, before rotation and mirroring."""

    def __init__(self, style, seed):
        self.style = style
        self.fx = Random(seed + 5)      # ornament only, so the city plan keeps its own sequence
        self.mood = MOODS[LANDSCAPE_MOODS.get(style.landscape, "plain")]
        size = tuple(n * SCALE for n in SIZE)
        self.image = Image.new("RGB", size, self.mood.paper)
        self.draw = ImageDraw.Draw(self.image)
        self.heights = Image.new("L", size)
        self.height_pen = ImageDraw.Draw(self.heights)
        self.zoom, self.focus = 1, (0, 0)   # lets a small feature be drawn larger in place
        self.stacked = False            # landmarks build upward from what is under them
        self.smoke = []
        self.flocks = []

    # -- geometry -----------------------------------------------------------
    def point(self, x, y):
        s = self.style
        if self.zoom != 1:
            fx, fy = self.focus
            x, y = fx+(x-fx)*self.zoom, fy+(y-fy)*self.zoom
        x *= s.mirror
        return 600 + x*cos(s.angle) - y*sin(s.angle), 390 + x*sin(s.angle) + y*cos(s.angle)

    def pixels(self, points):
        return [(round(x*SCALE), round(y*SCALE)) for x, y in (self.point(*p) for p in points)]

    def facing(self, x, y, u, v):
        """How squarely the slope running from (x, y) down to (u, v) meets the sun, -1 to 1."""
        (ax, ay), (bx, by) = self.point(x, y), self.point(u, v)
        length = hypot(bx-ax, by-ay) or 1
        return ((bx-ax)*SUN[0] + (by-ay)*SUN[1]) / length

    # -- color --------------------------------------------------------------
    def fade(self, color, extra=0):
        return mix(color, self.mood.paper, min(1, self.mood.wash + extra))

    def poly(self, points, fill, edge=None, width=1):
        points = self.pixels(points)
        if fill is not None:
            self.draw.polygon(points, fill=fill)
        if edge:
            self.draw.line(points + points[:1], fill=edge, width=max(1, round(width*SCALE*.9)), joint="curve")

    def line(self, points, color, width=1):
        self.draw.line(self.pixels(points), fill=color, width=max(1, round(width*SCALE)), joint="curve")

    def oval(self, x, y, rx, ry, fill, edge=None, count=28, width=1):
        self.poly(ellipse_points(x, y, rx, ry, count), fill, edge, width)

    def dot(self, x, y, r, color):
        px, py = self.point(x, y)
        px, py, r = px*SCALE, py*SCALE, r*SCALE*self.zoom
        self.draw.ellipse((px-r, py-r, px+r, py+r), fill=color)

    # -- height -------------------------------------------------------------
    def height_at(self, x, y):
        px, py = self.point(x, y)
        px, py = round(px*SCALE), round(py*SCALE)
        if 0 <= px < self.heights.width and 0 <= py < self.heights.height:
            return self.heights.getpixel((px, py)) / HEIGHT_STEP
        return 0

    def lift(self, points, height, base=None):
        if self.stacked:
            if base is None:
                base = self.height_at(sum(x for x, _ in points)/len(points), sum(y for _, y in points)/len(points))
            height += base
        self.height_pen.polygon(self.pixels(points), fill=min(255, round(height*HEIGHT_STEP)))
        return height

    def lift_line(self, points, height, width):
        self.height_pen.line(self.pixels(points), fill=min(255, round(height*HEIGHT_STEP)),
                             width=round(width*SCALE), joint="curve")

    def lift_cone(self, points, height, peak=None):
        cx, cy = peak or (sum(x for x, _ in points)/len(points), sum(y for _, y in points)/len(points))
        base = self.height_at(cx, cy) if self.stacked else 0
        steps = max(6, round(height*1.5))
        for i in range(steps):
            t = i/steps
            ring = [(x+(cx-x)*t, y+(cy-y)*t) for x, y in points]
            self.height_pen.polygon(self.pixels(ring), fill=min(255, round((base+height*(.35+.65*(i+1)/steps))*HEIGHT_STEP)))

    def block(self, points, color, height, width=.8):
        """A flat-topped solid: the workhorse for plinths, crates and parapets."""
        self.lift(points, height)
        self.poly(points, color, INK, width)

    def dome(self, x, y, rx, ry, color, height, ribs=12, finial="#e8c25e"):
        """A ribbed dome with a soft highlight on its sunward shoulder."""
        base = self.height_at(x, y) if self.stacked else 0
        mirror, a = self.style.mirror, self.style.angle
        sx, sy = SUN[0]*cos(a)+SUN[1]*sin(a), -SUN[0]*sin(a)+SUN[1]*cos(a)     # sun in local space
        sx *= mirror
        for i in range(10):
            t = i/10
            self.height_pen.polygon(self.pixels(ellipse_points(x, y, rx*(1-t), ry*(1-t), 28)),
                                    fill=min(255, round((base+height*(1-(1-t)**2)**.5*.8+height*.2)*HEIGHT_STEP)))
            self.oval(x+sx*rx*.42*t, y+sy*ry*.42*t, rx*(1-t*.94), ry*(1-t*.94), lit(color, -.34+.88*t))
        for px, py in ellipse_points(x, y, rx, ry, ribs):
            mid = (x+(px-x)*.55+sx*rx*.10, y+(py-y)*.55+sy*ry*.10)
            self.line([(x+sx*rx*.12, y+sy*ry*.12), mid, (px, py)], mix(color, INK, .42), .3)
        self.oval(x, y, rx, ry, None, INK, 28, .85)
        if finial:
            self.dot(x+sx*rx*.12, y+sy*ry*.12, max(.9, rx*.10), INK)
            self.dot(x+sx*rx*.12, y+sy*ry*.12, max(.6, rx*.07), finial)

    def paving(self, corners, color, size=4.6):
        """Staggered flagstones over a four-cornered court."""
        a, b, c, d = corners
        seam = mix(color, INK, .20)

        def at(s, t):
            top = (a[0]+(b[0]-a[0])*s, a[1]+(b[1]-a[1])*s)
            low = (d[0]+(c[0]-d[0])*s, d[1]+(c[1]-d[1])*s)
            return top[0]+(low[0]-top[0])*t, top[1]+(low[1]-top[1])*t

        across = max(2, round(hypot(b[0]-a[0], b[1]-a[1])/size))
        down = max(2, round(hypot(d[0]-a[0], d[1]-a[1])/size))
        for j in range(down):
            if j:
                self.line([at(0, j/down), at(1, j/down)], seam, .26)
            for i in range(across):
                s = (i+(.5 if j % 2 else 0))/across
                if s and self.fx.random() < .88:
                    self.line([at(s, j/down), at(s, (j+1)/down)], seam, .24)

    # -- plants -------------------------------------------------------------
    def foliage(self):
        green = self.mood.green or mix(self.style.green, (116, 142, 72), .45)
        return mix(green, self.mood.paper, self.fx.uniform(.03, .28))

    def plant(self, x, y, r, kind=None):
        kind = kind or self.fx.choice(self.mood.trees)
        if r < 3.2 and kind in ("conifer", "palm", "cap", "bare"):
            kind = "leafy"
        getattr(self, f"_{kind}")(x, y, max(r*1.12, 2))

    def _leafy(self, x, y, r):
        green, f = self.foliage(), self.fx
        self.lift(ellipse_points(x, y, r*1.05, r*1.05, 12), r*.95)
        for layer, (reach, light) in enumerate(((1, -.16), (.66, .06), (.32, .30))):
            if r < 4 and layer == 1:
                continue
            count = max(5, round(6 + r*.75*reach))
            start, bump = f.random()*6, max(.8, r*reach*2.4/count)
            lobes = [(px+f.uniform(-.1, .1)*r - layer*r*.05, py - layer*r*.05)
                     for px, py in ellipse_points(x, y, r*reach-bump*.55, r*reach-bump*.55, count, start)]
            for px, py in lobes:
                self.dot(px, py, bump+min(.40, .10+r*.05), INK)
            for px, py in lobes:
                self.dot(px, py, bump, lit(green, light))
            self.dot(x, y, max(.1, r*reach-bump*.6), lit(green, light))

    def _conifer(self, x, y, r):
        green, f = lit(self.foliage(), -.10), self.fx
        ring = ellipse_points(x, y, r, r, 12)
        self.lift_cone(ring, r*1.9)
        snowy = self.mood is MOODS["snow"]
        for layer, reach in enumerate((1, .70, .40)):
            tips, start = [], f.random()
            for i in range(11):
                a = start + i*2*pi/11
                tips += [(x+r*reach*cos(a), y+r*reach*sin(a)),
                         (x+r*reach*.66*cos(a+pi/11), y+r*reach*.66*sin(a+pi/11))]
            top = mix(green, (252, 252, 250), .28+layer*.26) if snowy else lit(green, layer*.15)
            self.poly(tips, top, INK, .38)

    def _palm(self, x, y, r):
        green, f = self.foliage(), self.fx
        start = f.random()*3
        for i in range(8):
            a = start + i*pi/4 + f.uniform(-.15, .15)
            reach = r*f.uniform(.85, 1.15)
            tip = (x+reach*cos(a), y+reach*sin(a))
            blade = [(x, y), (x+reach*.55*cos(a+.34), y+reach*.55*sin(a+.34)), tip,
                     (x+reach*.55*cos(a-.34), y+reach*.55*sin(a-.34))]
            self.lift(blade, r*1.25, 0)
            self.poly(blade, lit(green, .22*self.facing(x, y, *tip)), INK, .30)
            self.line([(x, y), tip], mix(green, INK, .55), .25)

    def _cap(self, x, y, r):
        color = self.fade(self.fx.choice(self.style.roofs), -.05)
        self.cone(ellipse_points(x, y, r*.95, r*.90, 16), color, r*1.25, ribs=False)
        for _ in range(round(r)):
            a, d = self.fx.uniform(0, 2*pi), self.fx.uniform(.2, .78)*r
            self.dot(x+d*cos(a), y+d*sin(a)*.95, r*self.fx.uniform(.05, .12), mix(color, (255, 250, 232), .7))

    def _scrub(self, x, y, r):
        for _ in range(3):
            self._leafy(x+self.fx.uniform(-r, r)*.7, y+self.fx.uniform(-r, r)*.7, max(1.7, r*.36))

    def _bare(self, x, y, r):
        for i in range(7):
            a = i*.9 + self.fx.uniform(-.25, .25)
            mid = (x+r*.5*cos(a), y+r*.5*sin(a))
            self.lift_line([(x, y), mid], r*.45, .5)
            for turn in (-.35, .3):
                tip = (x+r*cos(a+turn), y+r*sin(a+turn))
                self.line([(x, y), mid, tip], mix(self.mood.paper, INK, .72), .36)

    # -- roofs --------------------------------------------------------------
    def cone(self, ring, color, height, ribs=True, peak=None):
        cx, cy = peak or (sum(x for x, _ in ring)/len(ring), sum(y for _, y in ring)/len(ring))
        self.lift_cone(ring, height, (cx, cy))
        for a, b in zip(ring, ring[1:] + ring[:1]):
            k = self.facing(cx, cy, (a[0]+b[0])/2, (a[1]+b[1])/2)
            self.poly([(cx, cy), a, b], lit(color, k*(.55 if k > 0 else .52)))
        if ribs:
            small = hypot(ring[0][0]-cx, ring[0][1]-cy)*self.zoom < 11
            for a in ring[::2 if small else 1]:
                self.line([(cx+(a[0]-cx)*.12, cy+(a[1]-cy)*.12), a], mix(color, INK, .38), .28)
            for t in (.6,) if small else (.45, .75):
                self.poly([(cx+(x-cx)*t, cy+(y-cy)*t) for x, y in ring], None, mix(color, INK, .36), .26)
        self.poly(ring, None, INK, .8)

    def house(self, x, y, w, h, angle, color=None, roof=None, height=None):
        s, f = self.style, self.fx
        base = self.fade(color or f.choice(s.roofs))
        roof = roof or s.roof
        large = w*h > 330

        def p(u, v):
            return x + u*cos(angle) - v*sin(angle), y + u*sin(angle) + v*cos(angle)

        tall = height or {"steep": 9.5, "flat": 6, "step": 8}.get(roof, 7.5)*(1.5 if large else f.uniform(.85, 1.2))
        if roof == "leaf":
            self._leaf_roof(p, w, h, base, tall)
            return
        if roof in ("round", "cap"):
            ring = [p(*q) for q in ellipse_points(0, 0, w*.56, h*.60, 12 if roof == "round" else 14)]
            self.cone(ring, base, tall)
            if roof == "cap":
                for _ in range(5):
                    a, d = f.uniform(0, 2*pi), f.uniform(.35, .8)
                    self.dot(*p(w*.5*d*cos(a), h*.52*d*sin(a)), min(w, h)*.05, mix(base, (255, 250, 232), .6))
            return
        a, b, c, d = ((u+f.uniform(-.25, .25), v+f.uniform(-.25, .25))
                      for u, v in ((-w/2, -h/2), (w/2, -h/2), (w/2, h/2), (-w/2, h/2)))
        outline = [p(*q) for q in (a, b, c, d)]
        top = self.lift(outline, tall)
        if roof in ("flat", "step"):
            self._flat_roof(p, (a, b, c, d), w, h, base, roof, tall)
            return

        def slope(points, down):
            k = self.facing(x, y, *p(*down))
            tone = lit(base, k*(.60 if k > 0 else .58))
            self.poly([p(*q) for q in points], tone)
            return tone

        reach = w*.5
        if roof in ("hip", "swept"):
            reach = max(w*.08, w*.5 - h*.42)
        left, right = (-reach, 0), (reach, 0)
        upper, lower = slope([a, b, right, left], (0, -h)), slope([d, c, right, left], (0, h))
        if reach < w*.49:
            slope([a, d, left], (-w, 0))
            slope([b, c, right], (w, 0))
        # Broken shingle courses first, then heavy ridges and eaves over them.
        courses = max(2, int(h*.5/1.55))
        for side, tone in ((-1, upper), (1, lower)):
            seam = mix(tone, INK, .40)
            for i in range(1, courses):
                v = side*h*.5*i/courses
                span = w*.5 - (w*.5-reach)*(1-i/courses) - .4
                u = -span + f.uniform(0, 1.5)
                while u < span:
                    end = min(span, u+f.uniform(1.6, 4.4))
                    self.line([p(u, v), p(end, v)], seam, .30)
                    if f.random() < .55:
                        self.line([p(end, v), p(end, v-side*h*.5/courses)], seam, .25)
                    u = end + f.uniform(.2, 1.1)
        if reach < w*.49:
            for corner, ridge in ((a, left), (d, left), (b, right), (c, right)):
                self.line([p(*corner), p(*ridge)], INK, .45)
        self.line([p(*left), p(*right)], INK, .85)
        self.poly(outline, None, INK, .85)
        if roof == "swept":
            for corner in (a, b, c, d):
                self.line([p(corner[0]*.92, corner[1]*.92), p(corner[0]*1.17, corner[1]*1.2)], INK, 1)
        if w > 9 and f.random() < .42:
            u, v = f.uniform(-reach, reach)*.7, h*.17*f.choice((-1, 1))
            stack = rect(*p(u, v), 1.9, 1.9, angle)
            self.height_pen.polygon(self.pixels(stack), fill=min(255, round((top+4.5)*HEIGHT_STEP)))
            self.poly(stack, mix(s.stone, self.mood.paper, .4), INK, .5)
            if f.random() < .16:
                self.smoke.append(self.point(*p(u, v)))

    def _flat_roof(self, p, corners, w, h, base, roof, tall):
        f = self.fx

        def inset(k):
            return [p(u*k, v*k) for u, v in corners]

        self.poly(inset(1), lit(base, .24), INK, .85)
        self.poly(inset(.72), lit(base, -.12), mix(base, INK, .6), .5)
        if roof == "step":
            if self.stacked:
                self.lift(inset(.46), tall*.45)
            else:
                self.lift(inset(.46), tall*1.5)
            self.poly(inset(.46), lit(base, .36), INK, .6)
            return
        # Rooftop life: awnings, stairs and jars.
        choice = f.random()
        if choice < .20 and w > 8:
            cloth = f.choice(self.style.roofs)
            for i in range(4):
                self.poly([p(-w*.30+i*w*.09, -h*.28), p(-w*.21+i*w*.09, -h*.28),
                           p(-w*.21+i*w*.09, h*.10), p(-w*.30+i*w*.09, h*.10)],
                          (244, 230, 198) if i % 2 else rgb(cloth))
        elif choice < .45:
            for i in range(3):
                self.dot(*p(f.uniform(-.28, .28)*w, f.uniform(-.28, .28)*h), .55, mix(base, INK, .5))
        elif choice < .60 and w > 8:
            shed = [p(u, v) for u, v in ((w*.08, -h*.3), (w*.32, -h*.3), (w*.32, 0), (w*.08, 0))]
            self.lift(shed, 3 if self.stacked else tall+3)
            self.poly(shed, lit(base, .3), INK, .45)

    def _leaf_roof(self, p, w, h, base, tall):
        """Fanned leaf blades for a house; a long ribbed blade with leaf dormers for a hall."""
        f = self.fx

        def blade(ox, oy, a, length, width, height):
            def q(t, side):
                along, across = t*length, side*width*.5*sin(pi*min(1, t*1.04))**.75
                return ox+along*cos(a)-across*sin(a), oy+along*sin(a)+across*cos(a)

            steps = [i/7 for i in range(8)]
            outline = [q(t, 1) for t in steps] + [q(t, -1) for t in reversed(steps)]
            self.lift([p(*v) for v in outline], height)
            tone = mix(base, self.foliage(), f.uniform(0, .35))
            for side in (1, -1):
                half = [q(t, side) for t in steps]
                k = self.facing(*p(*q(.5, 0)), *p(*q(.5, side*3)))
                self.poly([p(*v) for v in half], lit(tone, k*(.5 if k > 0 else .5)))
                for t in (.25, .42, .59, .76) if length > 9 else (.38, .62):
                    self.line([p(*q(t-.10, 0)), p(*q(t, side*.9))], mix(tone, INK, .30), .22)
            self.line([p(*q(0, 0)), p(*q(1, 0))], mix(tone, INK, .75), .36)
            self.poly([p(*v) for v in outline], None, INK, .62 if length > 9 else .46)

        if w < h*1.75:
            size, start = (w+h)*.38, f.uniform(0, 2*pi)
            base = lit(base, f.uniform(0, .22))
            for i in range(4):
                blade(0, 0, start+i*pi/2, size*(1.12 if i % 2 else .94), size*.98, tall)
            self.dot(*p(0, 0), size*.17+.35, INK)
            self.dot(*p(0, 0), size*.17, lit(base, .35))
            return
        dormers = max(2, round(w/11))
        for i in range(dormers):
            u = -w*.36 + w*.72*i/(dormers-1)
            for side in (-1, 1):
                blade(u, 0, side*pi/2, h*.80, h*.62, tall*.82)
        blade(-w*.60, 0, 0, w*1.20, h*.72, tall*1.15)

    # -- paper and light ----------------------------------------------------
    def lay_paper(self, seed):
        width, height = self.image.size
        self.grain = noise(seed, (height//4, width//4), 70)*.6 + noise(seed+1, (height//4, width//4), 16)*.4
        ground = np.array(self.mood.paper, np.float32)[None, None]*(1 - .13*(self.grain[..., None]-.35))
        ground = cv2.resize(ground.clip(0, 255).astype(np.uint8), (width, height), interpolation=cv2.INTER_LINEAR)
        self.image = Image.fromarray(ground)
        self.draw = ImageDraw.Draw(self.image)
        # Ink stipple gathers in the darker patches of ground.
        rng = np.random.default_rng(seed+2)
        xs, ys = rng.integers(0, width, 190000), rng.integers(0, height, 190000)
        keep = rng.random(190000) < np.clip((self.grain[ys//4, xs//4]-.50)*2, .03, .8)
        speck = mix(self.mood.paper, INK, .34)
        sizes = rng.choice((1, 1, 2, 3), 190000)
        for x, y, z in zip(xs[keep].tolist(), ys[keep].tolist(), sizes[keep].tolist()):
            self.draw.ellipse((x, y, x+z, y+z), fill=speck)

    def flood(self, *outlines):
        """Fill local-space polygons with shallow-to-deep water and a foam line."""
        mask = Image.new("L", self.image.size)
        for outline in outlines:
            ImageDraw.Draw(mask).polygon(self.pixels(outline), fill=255)
        wet = np.array(mask)
        small = cv2.resize(wet, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)
        # Pad so the sheet edge does not read as a second shore.
        depth = cv2.distanceTransform(cv2.copyMakeBorder((small > 127).astype(np.uint8), 200, 200, 200, 200,
                                      cv2.BORDER_REPLICATE), cv2.DIST_L2, 5)[200:-200, 200:-200]
        t = np.clip((depth + (self.grain-.5)*34)/105, 0, 1)[..., None]**.75
        color = np.array(self.mood.shallow, np.float32)*(1-t) + np.array(self.mood.deep, np.float32)*t
        foam = ((depth > 2) & (depth < 4.2)) | ((np.abs(depth-10-6*self.grain) < .8) & (self.grain > .42))
        color = np.where(foam[..., None], color*.45 + np.array((250, 246, 226))*.55, color).astype(np.uint8)
        sheet = np.array(self.image)
        color = cv2.resize(color, (sheet.shape[1], sheet.shape[0]))
        cv2.copyTo(color, wet, sheet)
        self.image = Image.fromarray(sheet)
        self.draw = ImageDraw.Draw(self.image)
        self.height_pen.bitmap((0, 0), mask, fill=0)

    def cast_shadows(self):
        """March the height map away from the sun and keep whatever overshadows each spot."""
        heights = np.array(self.heights)[::2, ::2]
        rows, columns = heights.shape
        reach = np.zeros_like(heights)
        step = SCALE/2
        for t in range(1, int(255/HEIGHT_STEP*SHADOW_LENGTH*step)):
            drop = round(t/step/SHADOW_LENGTH*HEIGHT_STEP)
            if drop >= 255:
                break
            dx, dy = round(-SUN[0]*t), round(-SUN[1]*t)
            view = heights[:rows-dy, :columns-dx]
            fallen = cv2.subtract(view, np.full_like(view, drop))
            reach[dy:, dx:] = cv2.max(reach[dy:, dx:], fallen)
        shadow = ((reach.astype(np.int16)-heights) > 4).astype(np.uint8)*255
        blurred = cv2.GaussianBlur(heights, (0, 0), 5)
        contact = np.clip(blurred.astype(np.int16)-heights, 0, 60).astype(np.uint8)
        return cv2.GaussianBlur(shadow, (0, 0), 1), contact

    def finish(self, clear=None):
        """Light the drawing. Mist stays outside the clear polygon, normally the city wall."""
        sheet = np.array(self.image)
        full = (sheet.shape[1], sheet.shape[0])
        shadow, contact = (cv2.resize(layer, full) for layer in self.cast_shadows())
        amount = cv2.merge([cv2.convertScaleAbs(shadow, alpha=.82)]*3)
        tint = np.empty_like(sheet)
        tint[:] = self.mood.shadow
        dark = cv2.multiply(sheet, tint, scale=1/255)
        sheet = cv2.add(cv2.multiply(sheet, 255-amount, scale=1/255), cv2.multiply(dark, amount, scale=1/255))
        sheet = cv2.subtract(sheet, cv2.merge([cv2.convertScaleAbs(contact, alpha=.7)]*3))

        quarter = (full[1]//4, full[0]//4)
        haze = noise(77, quarter, 190)*.7 + noise(78, quarter, 60)*.3
        haze = np.clip((haze-.60)*1.4, 0, .30)
        if clear:
            inside = Image.new("L", (quarter[1], quarter[0]))
            cx, cy = sum(x for x, _ in clear)/len(clear), sum(y for _, y in clear)/len(clear)
            ring = [((x-cx)*1.10+cx, (y-cy)*1.10+cy) for x, y in clear]
            ImageDraw.Draw(inside).polygon([(x*SCALE/4, y*SCALE/4) for x, y in (self.point(*q) for q in ring)], fill=255)
            haze *= 1 - cv2.GaussianBlur(np.array(inside), (0, 0), 22).astype(np.float32)/255
        plumes = np.zeros(quarter, np.float32)
        for x, y in self.smoke[:18]:
            for i in range(14):
                center = (int(x*SCALE/4+i*2.2+2*sin(i*.7)), int(y*SCALE/4-i*1.4))
                cv2.circle(plumes, center, int(1.4+i*.45), .34*(1-i/14), -1)
        haze = np.maximum(haze, cv2.GaussianBlur(plumes, (0, 0), 1.8))
        rows, columns = np.mgrid[0:quarter[0], 0:quarter[1]].astype(np.float32)
        edge = np.minimum(np.minimum(columns, quarter[1]-columns), np.minimum(rows, quarter[0]-rows))
        sun = 1.10 - .15*(columns/quarter[1]*.6 + rows/quarter[0]*.4)
        sun *= .86 + .14*np.clip(edge/90, 0, 1)
        haze, sun = cv2.resize(haze, full), cv2.resize(sun, full)
        out = np.empty_like(sheet)
        for channel, white in enumerate((255, 255, 246)):
            gain = sun*(self.mood.grade[channel]/255)
            out[..., channel] = np.clip((sheet[..., channel]*(1-haze) + white*haze)*gain, 0, 255)
        self.image = Image.fromarray(out)
        self.draw = ImageDraw.Draw(self.image)
        for flock in self.flocks:
            self._birds(*flock)
        self._cartouche()
        return self.image

    def _birds(self, x, y, count, spread, wing, color):
        """Birds fly above the light, so they carry their own offset shadows."""
        f = self.fx
        heading = f.uniform(0, 2*pi)
        for _ in range(count):
            bx, by = x+f.gauss(0, spread), y+f.gauss(0, spread*.7)
            a, flap, size = heading+f.uniform(-.3, .3), f.uniform(.6, 1.0), wing*f.uniform(.8, 1.15)

            def shape(ox, oy):
                # Arched, swept-back wings much longer than the body.
                half = ((.46, 0), (.26, .11), (.36, .45*flap), (.16, .95*flap), (-.30, 1.45*flap),
                        (-.02, .85*flap), (.06, .42*flap), (-.12, .12), (-.50, .15))
                spots = half + tuple((u, -v) for u, v in reversed(half[1:]))
                return [((bx+ox+(u*cos(a)-v*sin(a))*size)*SCALE, (by+oy+(u*sin(a)+v*cos(a))*size)*SCALE) for u, v in spots]

            under = shape(11, 9.4)
            left, top = (int(min(q[i] for q in under))-2 for i in (0, 1))
            right, bottom = (int(max(q[i] for q in under))+2 for i in (0, 1))
            if left < 0 or top < 0 or right >= self.image.width or bottom >= self.image.height:
                continue
            patch = self.image.crop((left, top, right, bottom))
            tinted = Image.fromarray(cv2.multiply(np.array(patch), np.full((bottom-top, right-left, 3), self.mood.shadow, np.uint8), scale=1/255))
            mask = Image.new("L", patch.size)
            ImageDraw.Draw(mask).polygon([(u-left, v-top) for u, v in under], fill=150)
            self.image.paste(Image.composite(tinted, patch, mask), (left, top))
            body = shape(0, 0)
            self.draw.polygon(body, fill=color)
            self.draw.line(body+body[:1], fill=mix(color, INK, .6), width=1)

    def _cartouche(self):
        """Compass and scale bar stay upright on the sheet as the town changes bearing."""
        d, k = self.draw, SCALE/2
        x, y = 2190*k, 165*k
        paper, soft = lit(self.mood.paper, .25), mix(self.mood.paper, INK, .5)
        plate = Image.new("RGBA", self.image.size)
        backing = ImageDraw.Draw(plate)
        backing.ellipse((x-88*k, y-92*k, x+88*k, y+84*k), fill=(*paper, 205), outline=(*soft, 255), width=round(3*k))
        backing.rounded_rectangle((2050*k, 1444*k, 2260*k, 1504*k), round(8*k), fill=(*paper, 205), outline=(*soft, 255), width=round(3*k))
        self.image.paste(plate, mask=plate)
        d.ellipse((x-46*k, y-46*k, x+46*k, y+46*k), outline=soft, width=round(2*k))
        d.text((x, y-68*k), "N", anchor="mm", fill=INK, font_size=round(24*k))
        for i in range(8):
            a = i*pi/4
            r = (58 if i % 2 == 0 else 37)*k
            tip = (x+r*sin(a), y-r*cos(a))
            left = (x+12*k*sin(a-.8), y-12*k*cos(a-.8))
            right = (x+12*k*sin(a+.8), y-12*k*cos(a+.8))
            d.polygon([(x, y), left, tip], fill=INK)
            d.polygon([(x, y), right, tip], fill=paper, outline=INK)
        for i in range(4):
            d.rectangle(((2070+i*42)*k, 1460*k, (2112+i*42)*k, 1468*k), fill=INK if i % 2 == 0 else paper, outline=INK)
        d.text((2070*k, 1476*k), "0", fill=INK, font_size=round(20*k))
        d.text((2238*k, 1476*k), "200 paces", anchor="ra", fill=INK, font_size=round(20*k))
