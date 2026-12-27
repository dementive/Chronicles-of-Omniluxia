"""Deterministic, two-pixel-per-pace ink-and-wash drawings for Visit City."""
from math import cos, dist, hypot, pi, sin
from random import Random

from PIL import Image, ImageColor, ImageDraw
from atlas_plots import fill_plots, neighborhood_plots, softened


SIZE = (1200, 780)
INK = "#604a37"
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


def ellipse_points(x, y, rx, ry, count, start=0):
    return [(x + rx * cos(start + i * 2*pi/count), y + ry * sin(start + i * 2*pi/count))
            for i in range(count)]


def rect(x, y, w, h, angle=0):
    return [(x + u*cos(angle) - v*sin(angle), y + u*sin(angle) + v*cos(angle))
            for u, v in ((-w/2, -h/2), (w/2, -h/2), (w/2, h/2), (-w/2, h/2))]


def shade(color, amount):
    return tuple(max(0, min(255, c + amount)) for c in ImageColor.getrgb(color))


def road_distance(x, y, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    t = min(1, max(0, ((x-a[0])*dx + (y-a[1])*dy) / (dx*dx + dy*dy)))
    return hypot(x-a[0]-t*dx, y-a[1]-t*dy)


class AtlasDrawing:
    def __init__(self, style, seed):
        self.style = style
        self.rng = Random(seed)
        self.image = Image.new("RGB", tuple(n * 2 for n in SIZE))
        self.draw = ImageDraw.Draw(self.image)
        self.sites = dict(SITES)
        self.wall = self.boundary()
        self.roads = self.street_plan()

    def point(self, x, y):
        s = self.style
        x *= s.mirror
        return 600 + x*cos(s.angle) - y*sin(s.angle), 390 + x*sin(s.angle) + y*cos(s.angle)

    def pixels(self, points):
        return [(round(x*2), round(y*2)) for x, y in (self.point(*p) for p in points)]

    def poly(self, points, fill, edge=None, width=1):
        points = self.pixels(points)
        if fill is not None:
            self.draw.polygon(points, fill=fill)
        if edge:
            self.draw.line(points + points[:1], fill=edge, width=max(1, round(width*2)), joint="curve")

    def line(self, points, color, width=1):
        self.draw.line(self.pixels(points), fill=color, width=max(1, round(width*2)), joint="curve")

    def oval(self, x, y, rx, ry, fill, edge=None, count=28):
        self.poly(ellipse_points(x, y, rx, ry, count), fill, edge)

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
            for x, y in self.wall[::3]:
                roads.append((9, [(6, -18), (x, y)]))
        elif plan == "fan":
            for x, y in self.wall[1::2]:
                roads.append((9, [(-294, -18), (x*.45-22, y*.48), (x, y)]))
            for x in (-178, -44, 104, 232):
                roads.append((11, [(x+44, -260), (x-25, -98), (x-48, 0), (x+25, 240)]))
        else:
            offsets = {
                "grid": (0, 0, 0), "diamond": (65, -60, 62), "winding": (60, -35, 73),
                "terraces": (9, 4, -13), "lanes": (31, -19, 30),
                "angled": (-66, 31, -62), "blocks": (18, 36, -18),
            }[plan]
            a, b, c = offsets
            for y in (-204, -92, 59, 151, 225):
                roads.append((10 if plan != "terraces" else 15,
                              [(-356, y+a*.4), (-188, y+b*.4), (-18, y),
                               (150, y+c*.5), (360, y+a*.6)]))
            columns = (-284, -208, -108, -42, 53, 125, 252, 306)
            if plan == "lanes":
                columns = (-260, -100, 105, 264)
            for x in columns:
                roads.append((10, [(x+a, -270), (x+b, -134), (x, -18),
                                   (x+c, 105), (x-b, 265)]))
        return roads

    def inside(self, x, y):
        inside = False
        for (ax, ay), (bx, by) in zip(self.wall, self.wall[1:] + self.wall[:1]):
            if (ay > y) != (by > y) and x < ax + (bx-ax)*(y-ay)/(by-ay):
                inside = not inside
        return inside

    def near_site(self, x, y, margin=0):
        return any(((x-cx)/(rx+margin))**2 + ((y-cy)/(ry+margin))**2 < 1
                   for cx, cy, rx, ry, _, _ in self.sites.values())

    def plant(self, x, y, r):
        s = self.style
        self.oval(x+2, y+3, r+1, r*.7, "#b4a17d")
        count = 7 if s.landscape == "conifers" else 11
        pos = ellipse_points(x, y, r, r*.89, count)
        pos = [(x+(a-x)*self.rng.uniform(.72, 1.16), y+(b-y)*self.rng.uniform(.72, 1.16))
               for a, b in pos]
        self.poly(pos, shade(s.green, self.rng.randint(-14, 14)), "#777450", .65)
        for j in range(3):
            dx = (j-1)*r*.32
            self.line([(x+dx-r*.22, y+r*.33), (x+dx+r*.2, y-r*.23)], "#72704f", .5)

    def paper_and_landscape(self):
        d, rng, s = self.draw, self.rng, self.style
        paper = {"snow": "#e1e1d2", "dunes": "#e9c798", "alpine": "#ddccaa",
                 "deep_groves": "#d7c99b"}.get(s.landscape, "#ebd8ad")
        d.rectangle((0, 0, 2400, 1560), fill=paper)
        for inset in range(186):
            tint = round(19 * (1-inset/186)**2)
            d.rectangle((inset*2, inset*2, 2399-inset*2, 1559-inset*2),
                        outline=shade(paper, -tint), width=2)
        for _ in range(43000):
            x, y = rng.randrange(2400), rng.randrange(1560)
            d.point((x, y), fill=shade(paper, rng.randint(-26, 10)))
        for x, y in [(-475, -190), (-470, 180), (465, -179), (471, 162), (-208, -314), (194, 317)]:
            if s.landscape in ("fields", "gardens", "orchards"):
                self.poly(rect(x, y, 127, 65, .19), shade(s.green, 38), "#a19770")
                for k in range(-53, 57, 10):
                    self.line([(x+k-5, y-32+k*.19), (x+k-14, y+28+k*.19)], "#a59b72", .75)
                    if s.landscape == "orchards":
                        for j in (-19, 0, 19):
                            self.plant(x+k-8, y+j+k*.19, 4)
            else:
                for i in range(6):
                    self.line([(x+j*20, y+i*6+9*sin(j*.8)) for j in range(-4, 5)], "#baa681", .65)
        count = {"groves": 720, "deep_groves": 960, "conifers": 440, "fungi": 350, "scrub": 140,
                 "grassland": 190, "snow": 390, "dunes": 120, "alpine": 390}.get(s.landscape, 270)
        for _ in range(count):
            x, y = rng.uniform(-625, 625), rng.uniform(-445, 445)
            if self.inside(x, y) or abs(y+18) < 14:
                continue
            if s.landscape in ("scrub", "grassland", "dunes"):
                for j in range(3):
                    self.line([(x+j*2, y+2), (x+j*2-2, y-rng.uniform(1, 5))], s.green, .65)
            elif s.landscape in ("outcrops", "alpine"):
                self.poly(ellipse_points(x, y, rng.uniform(3, 12), 4, 5), s.stone, INK, .65)
                self.line([(x-4,y+2), (x+1,y-3), (x+4,y)], "#8d8170", .65)
            elif s.landscape == "fungi":
                self.oval(x+1, y+2, 5, 3, "#b6a080")
                self.oval(x, y, rng.uniform(2, 6), 3, rng.choice(s.roofs), INK, 12)
            else:
                self.plant(x, y, rng.uniform(3, 11))
        if s.landscape in ("alpine", "dunes", "snow"):
            for x, y in ((-462, -168), (457, 126), (430, -244), (-451, 184)):
                for j in range(13):
                    if s.landscape == "alpine":
                        crest = [(x-90+j*5, y+59), (x-51+j*3, y+21),
                                 (x-12, y-52+j*7), (x+28-j*3, y-21+j*5), (x+75-j*3, y+37)]
                    else:
                        crest = [(x+t*12, y+j*5+17*sin(t*.34+j*.12)) for t in range(-7, 8)]
                    self.line(crest, shade(paper, -34), 1.05 if j % 4 == 0 else .6)

    def waterfront(self):
        harbor = self.style.landscape.endswith("harbor") or self.style.landscape == "lake"
        if not harbor and self.style.landscape != "river":
            return
        ys = list(range(-650, 651, 13))

        def shore(y):
            if harbor:
                return self.harbor_shore(y)
            return -465 + 24*sin(y*.011) + 9*cos(y*.021)

        edge = [(shore(y), y) for y in ys]
        far = [(-850 if harbor else shore(y)-64, y) for y in reversed(ys)]
        water = {"lake": "#718781", "marsh_harbor": "#85977a", "salt_harbor": "#9bb8ad"}
        self.poly(edge+far, water.get(self.style.landscape, "#94ada0"), "#6b8279", 1.3)
        for shift in ((8, 18, 35, 58, 86, 119, 155, 197) if harbor else (8, 16, 32, 52)):
            self.line([(shore(y)-shift+2*sin(y*.04), y) for y in ys], "#a9bdb0", .75)
        if harbor:
            self.line([(shore(y)+1, y) for y in range(-118, 120, 5)], INK, 6)
            self.line([(shore(y)+1, y) for y in range(-118, 120, 5)], self.style.stone, 4)
            for y, length in self.harbor_piers():
                x = shore(y)
                self.poly(rect(x-length/2+3, y, length, 11), self.style.stone, INK)
                for dx in range(7, length, 6):
                    self.line([(x-dx, y-5), (x-dx, y+5)], INK, .55)
                boat = [(x-length+5, y+12), (x-length+30, y+13), (x-length+36, y+17),
                        (x-length+30, y+21), (x-length+7, y+20), (x-length+1, y+16)]
                self.poly(boat, "#a47758", INK, .8)
                self.line([(x-length+8, y+16), (x-length+28, y+17)], "#e3cd9f")
        else:
            x = shore(-5)-31
            self.poly(rect(x, -5, 77, 18, -.09), "#c1a881", INK, 1.2)
            for dx in range(-34, 36, 5):
                self.line([(x+dx, -13-dx*.09), (x+dx, 3-dx*.09)], "#967a59", .65)

    def harbor_shore(self, y):
        return -427 + 24*cos(y*.009) + 10*sin(y*.027)

    def harbor_piers(self):
        return ((-76, 59), (0, 76), (76, 64))

    def house(self, x, y, w, h, angle, color=None, roof=None):
        s, rng = self.style, self.rng
        color = color or rng.choice(s.roofs)
        roof = roof or s.roof

        def p(u, v):
            return x + u*cos(angle) - v*sin(angle), y + u*sin(angle) + v*cos(angle)

        self.poly(rect(x+3, y+4, w+2, h+2, angle), "#b09a75")
        self.poly(rect(x, y, w+1.6, h+2.4, angle), s.stone, INK, .65)
        a, b, c, d = rect(x, y-.8, w, h, angle)
        left, right = p(-w/2, -.8), p(w/2, -.8)
        if roof in ("round", "cap", "leaf"):
            count = {"round": 14, "cap": 19, "leaf": 7}[roof]
            self.oval(x, y, w*.54, h*.56, color, INK, count)
            self.oval(x-1, y-1, w*.40, h*.41, shade(color, 14), None, count)
            for xx, yy in ellipse_points(x, y, w*.48, h*.49, 8):
                end = (xx*.45+x*.55, yy*.45+y*.55)
                self.line([(xx, yy), end], shade(color, -34), .55)
            self.oval(x, y, max(1, w*.075), max(1, h*.075), shade(color, -31))
            return
        self.poly([a, b, c, d], color, INK, .75)
        if roof in ("flat", "step"):
            self.poly(rect(x, y-.8, w*.76, h*.71, angle), shade(color, 16), shade(color, -27), .6)
            if roof == "step":
                self.poly(rect(x, y-.8, w*.48, h*.44, angle), shade(color, -14), INK, .6)
            return
        if roof in ("hip", "swept"):
            left, right = p(-w*.28, -.8), p(w*.28, -.8)
        self.poly([a, b, right, left], shade(color, 26 if roof != "barrel" else 12), None)
        self.line([left, right], INK, .75 if roof != "steep" else 1.25)
        if roof in ("hip", "swept"):
            for corner, ridge in ((a, left), (d, left), (b, right), (c, right)):
                self.line([corner, ridge], shade(color, -30), .65)
        if roof == "swept":
            self.line([p(-w*.54, -h*.62), a, b, p(w*.54, -h*.62)], INK, .9)
            self.line([p(-w*.54, h*.53), d, c, p(w*.54, h*.53)], INK, .9)
        for u in range(int(-w/2)+3, int(w/2)-1, 3):
            v = h*.30 if roof in ("hip", "swept") else h*.47
            self.line([p(u, -v), p(u, v)], shade(color, -22), .5)

    def district(self, key):
        x, y, rx, ry, _, _ = self.sites[key]
        wash = shade(self.style.stone, 27)
        if key == "arena":
            self.oval(x+3, y+4, 61, 43, "#ad9671")
            for r in (1, .9, .8, .68):
                self.oval(x, y, rx*r*.94, ry*r*.93, wash if r > .7 else "#c6a979", INK)
            for a in range(32):
                angle = a*pi/16
                self.line([(x+rx*r*cos(angle), y+ry*r*sin(angle)) for r in (.65, .92)], INK, .55)
            self.house(x+58, y, 15, 14, 0)
            self.house(x-58, y, 15, 14, 0)
            return
        if key == "gate":
            self.poly(rect(x, y, 19, 39), wash, INK)
            for offset in (-17, 17):
                self.house(x, y+offset, 27, 15, 0)
            return
        roof = self.style.roof
        if roof in ("round", "cap", "leaf"):
            edges = 12 if roof == "leaf" else 24
            self.oval(x, y, rx*.90, ry*.89, wash, INK, edges)
            self.oval(x, y, rx*.79, ry*.77, None, "#a08a66", edges)
        else:
            self.poly(rect(x, y, rx*1.68, ry*1.67), wash, INK, .85)
            if roof in ("step", "gable", "barrel"):
                for offset in range(-int(ry*.65), int(ry*.72), 6):
                    self.line([(x-rx*.78, y+offset), (x+rx*.78, y+offset)], "#b19b77", .55)
            elif roof in ("hip", "swept"):
                for sign in (-1, 1):
                    self.poly(rect(x+sign*rx*.34, y+ry*.26, rx*.34, ry*.44),
                              shade(self.style.green, 30), "#a59373", .65)
                self.line([(x, y-ry*.70), (x, y+ry*.73)], "#a79370", 1.2)
            elif roof in ("flat", "steep"):
                for sign in (-1, 1):
                    self.house(x+sign*rx*.69, y+ry*.28, ry*.57, 5, pi/2)
        if key == "market":
            for dy in (-23, 23):
                for dx in (-34, -17, 0, 17, 34):
                    self.house(x+dx, y+dy, 12, 8, 0, roof="gable")
            self.oval(x, y, 9, 7, self.style.stone, INK, 8)
        elif key == "tower":
            for r, fill in ((17, wash), (13, self.style.stone), (9, self.style.roofs[0])):
                self.oval(x, y, r, r, fill, INK, 8)
            for a, b in ellipse_points(x, y, 9, 9, 8):
                self.line([(x, y), (a,b)], INK, .65)
        elif key == "folk":
            for dx, dy in ((-14, -7), (12, -8), (0, 13)):
                self.house(x+dx, y+dy, 17, 14, dx*.03, roof="round")
        elif key in ("library", "academy"):
            self.house(x, y-ry*.48, rx*1.42, 15, 0)
            for dx in (-rx*.60, rx*.60):
                self.house(x+dx, y+4, ry*1.15, 12, pi/2)
            for dx in (-13, 13):
                self.plant(x+dx, y+9, 5)
            if key == "academy":
                self.oval(x, y+11, 6, 6, self.style.stone, INK, 8)
        else:
            self.house(x-7, y-7, rx*1.12, ry*.73, 0)
            self.house(x+rx*.52, y+6, ry*.83, 11, pi/2)
            self.oval(x-7, y+ry*.47, 5, 4, self.style.stone, INK)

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
        bend = {"grid": 5, "terraces": 7, "winding": 19, "fan": 15,
                "radial": 12, "rings": 13, "lanes": 9}.get(self.style.plan, 10)
        return [(width, softened([
            path[0],
            *((x+bend*sin(y*.018)*cos(x*.008), y+bend*sin(x*.015)*cos(y*.006)) for x,y in path[1:-1]),
            path[-1],
        ])) for width, path in self.roads]

    def render(self):
        self.paper_and_landscape()
        self.line(softened(self.approach()), "#b8a27a", 16)
        self.line(softened(self.approach()), "#ead7ad", 13)
        plots = self.plots()
        for plot in plots:
            self.poly(plot.edge, plot.wash)
        self.waterfront()
        roads = self.road_curves()
        clip = self.road_clip()
        if clip:
            mask = Image.new("1", self.image.size)
            ImageDraw.Draw(mask).polygon(self.pixels(clip), fill=1)
            street_layer = self.image.copy()
            self.draw = ImageDraw.Draw(street_layer)
        for width, path in sorted(roads):
            self.line(path, "#c2a982", width+2)
        for width, path in sorted(roads):
            self.line(path, "#ebd8b0", width)
        if clip:
            self.image.paste(street_layer, mask=mask)
            self.draw = ImageDraw.Draw(self.image)
        self.civic_works()
        border = self.wall_path()
        fill_plots(self, plots, roads, list(zip(border, border[1:])), road_distance)
        wall_width = {"hedge": 7, "palisade": 6, "earth": 11, "bastion": 13}.get(self.style.wall, 9)
        self.line([(x+3, y+4) for x, y in border], "#ab9570", wall_width+4)
        self.line(border, INK, wall_width+2)
        self.line(border, self.style.green if self.style.wall == "hedge" else self.style.stone, wall_width)
        for a, b in zip(border, border[1:]):
            length = dist(a, b)
            dx, dy = (b[0]-a[0])/length, (b[1]-a[1])/length
            spacing = 4 if self.style.wall == "palisade" else 9
            for t in range(7, int(length)-4, spacing):
                x, y = a[0]+dx*t, a[1]+dy*t
                r = wall_width*.42
                self.line([(x-dy*r, y+dx*r), (x+dy*r, y-dx*r)], INK, .55)
        for index, (x, y) in enumerate(border[1:]):
            if self.style.wall in ("bastion", "brick"):
                self.poly(rect(x, y, 19, 19, .1), self.style.stone, INK, 1.2)
                self.poly(rect(x, y, 12, 12, .1), shade(self.style.stone, -13), INK, .6)
            elif index % 2 == 0:
                self.oval(x, y, 8, 8, self.style.stone, INK, 10)
                self.oval(x, y, 5, 5, shade(self.style.stone, -10), INK, 10)
        for key in self.sites:
            self.district(key)

        # Cartouche stays upright on the sheet as the town changes bearing.
        d = self.draw
        x, y = 2190, 165
        d.ellipse((x-46, y-46, x+46, y+46), outline="#9a8361", width=2)
        d.text((x,y-64), "N", anchor="mm", fill=INK, font_size=24)
        for i in range(8):
            a = i*pi/4
            r = 58 if i % 2 == 0 else 37
            v = (x+r*sin(a), y-r*cos(a))
            left = (x+12*sin(a-.8), y-12*cos(a-.8))
            right = (x+12*sin(a+.8), y-12*cos(a+.8))
            d.polygon([(x,y), left, v], fill=INK)
            d.polygon([(x,y), right, v], fill="#ead8b2", outline=INK)
        for i in range(4):
            d.rectangle((2070+i*42, 1460, 2112+i*42, 1468),
                        fill=INK if i % 2 == 0 else "#ead8b2", outline=INK)
        d.text((2070, 1474), "0", fill=INK, font_size=20)
        d.text((2160, 1474), "200 paces", fill=INK, font_size=20)
        return self.image

