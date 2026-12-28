"""Pictures of armies and holidays. No two of them share a shape, since they often lie in sight of one another."""
from dataclasses import replace
from math import atan2, cos, hypot, pi, sin
from random import Random

from cultural_styles import STYLES
from scenery import CANVAS, STRAW, WOOD
from sunlit_ink import INK, ellipse_points, lit, mix, rect
from works import Cutout, Work

FIELD, BATTERY, STREET, SAIL = (112, 80), (62, 40), (26, 44), (64, 64)
GROUND_ART = ("camp", "horde", "park", "fair", "horses", "players", "harvest", "games", "threshing", "feast", "picnic", "vigil")
ART = {**{key: (FIELD, 26) for key in GROUND_ART},
       **{f"battery_{way}": (BATTERY if way in "ns" else BATTERY[::-1], 24) for way in "nsew"},
       "bunting": (STREET, 24), "drapes": (STREET, 24), "warship": (SAIL, 26)}
WORKS = {key: Work(key, "", lot, "road" if lot is STREET else "outside", fall=fall) for key, (lot, fall) in ART.items()}
TURNS = {"n": 0, "e": pi/2, "s": pi, "w": -pi/2}     # which way a battery throws
CLOTHS = ("#b5533c", "#e2b04a", "#56708a", "#f2e6c6", "#6f8a55")
DRAB = (CANVAS, CANVAS, "#d8c39a", "#c9b18a", "#b9a98c", "#a99472")


class Scene(Cutout):
    """`turn` is the second version of a picture, laid out afresh from other dice."""
    def __init__(self, key, turn=0):
        super().__init__(next(s for s in STYLES if s.key == "arteonian"), WORKS[key])
        name, _, way = key.partition("_")
        self.style = replace(self.style, angle=TURNS.get(way, 0))
        self.fx, self.turn = Random(sum(map(ord, key))*31+turn*977), turn
        self.side = -1 if turn else 1       # swaps left and right in the plan; the sun stays where it is
        getattr(self, name)()
        self.cutout = self.cut()

    # -- ground ---------------------------------------------------------------
    def worn(self, color="#b99a6b", strength=.36, reach=1.0):
        """Trampled ground in patches, so its edge follows where people went."""
        f, tone = self.fx, mix(self.mood.paper, color, strength)
        spots = [(f.uniform(-30, 30)*reach, f.uniform(-19, 19)*reach, f.uniform(13, 22)*reach) for _ in range(11)]
        for x, y, r in [(0, 0, 25*reach), *spots]:
            r = min(r, 53-abs(x), 37-abs(y)*.9)
            if r < 5:
                continue
            ring = [(u*f.uniform(.9, 1.06), v*f.uniform(.9, 1.06)) for u, v in ellipse_points(x, y, r*1.15, r*.85, 22)]
            self.ground(ring, tone, None)
        for _ in range(150):
            x, y = f.gauss(0, 24)*reach, f.gauss(0, 15)*reach
            if abs(x) < 52 and abs(y) < 36:
                self.dot(x, y, f.uniform(.2, .45), mix(tone, INK, .35))

    def path(self, points, width=5):
        for a, b in zip(points, points[1:]):
            self.solid_pen.line(self.pixels([a, b]), fill=255, width=width*4)
        self.line(points, mix(self.mood.paper, (255, 248, 224), .45), width)

    def scatter(self, count, gap, spots, rx=50, ry=33, inner=0):
        """Places that keep their distance from one another and from `spots` already used."""
        f, found = self.fx, []
        for _ in range(count*60):
            x, y = f.uniform(-rx, rx), f.uniform(-ry, ry)
            if (x/rx)**2+(y/ry)**2 > 1 or hypot(x, y*1.4) < inner:
                continue
            if all(hypot(x-a, y-b) > r+gap*.5 for a, b, r in spots) and all(hypot(x-a, y-b) > gap for a, b in found):
                found.append((x, y))
                if len(found) == count:
                    break
        return found

    # -- small things ---------------------------------------------------------
    def fire(self, x, y, r=1.6):
        for i in range(7):
            a = i*2*pi/7
            self.block(ellipse_points(x+r*1.25*cos(a), y+r*1.25*sin(a), .8, .8, 6), "#8d867c", 1, .3)
        for k, tone in ((1, "#8a2f16"), (.78, "#ee8230"), (.42, "#ffe08a")):
            self.oval(x, y, r*k, r*k, tone, None, 10)

    def stripes(self, x, y, r, color, count=14):
        ring = ellipse_points(x, y, r, r, count)
        self.cone(ring, CANVAS, r*1.2, ribs=False)
        for i in range(0, count, 2):
            self.poly([(x, y), ring[i], ring[(i+1) % count]], mix(color, CANVAS, .12))
        self.poly(ring, None, INK, .5)
        self.dot(x, y, .8, "#e8c25e")

    def table(self, x, y, length, a=0):
        f, c, s = self.fx, cos(a), sin(a)
        self.block(rect(x, y, length, 2.8, a), lit(WOOD, .2), 2.4, .5)
        for i in range(int(length/3)):
            u = -length/2+1.6+i*3
            for v in (-2.6, 2.6):
                if f.random() < .82:
                    self.person(x+u*c-v*s+f.uniform(-.4, .4), y+u*s+v*c)
            self.dot(x+u*c, y+u*s, .6, f.choice(("#b5533c", "#e6cf8c", "#efe6d2", "#7e9a4c")))

    def wagon(self, x, y, a, load=CANVAS):
        self.block(rect(x, y, 8.4, 4.4, a), WOOD, 3, .6)
        self.block(rect(x, y, 6.8, 4, a), load, 5, .5)
        for i in range(3):
            u = -2.2+i*2.2
            self.line([(x+u*cos(a)-2*-sin(a)*-1, y+u*sin(a)-2*cos(a)), (x+u*cos(a)-2*sin(a), y+u*sin(a)+2*cos(a))], mix(load, INK, .4), .3)

    def ring_of(self, count, rx, ry, start=0):
        return [(rx*cos(start+i*2*pi/count), ry*sin(start+i*2*pi/count), start+i*2*pi/count) for i in range(count)]

    # -- war ------------------------------------------------------------------
    def camp(self):
        """Headquarters: a crooked earthwork with a gate, straight tent lines and the commander's pavilion."""
        f, s = self.fx, self.side
        self.worn("#a0825a", .46)
        fort = [(-46, -14), (-33, -31), (6, -33), (38, -26), (47, -4), (41, 24), (12, 31), (-20, 33), (-44, 21)]
        fort = [(x*s+f.uniform(-2, 2), y+f.uniform(-2, 2)) for x, y in fort]
        self.ground(fort, mix(self.mood.paper, "#a0825a", .46), None)
        gate = 7 if self.turn else 3
        for i, (a, b) in enumerate(zip(fort, fort[1:]+fort[:1])):
            if i == gate:
                m = (a[0]*.36+b[0]*.64, a[1]*.36+b[1]*.64)
                for x, y in (b, m):
                    self.square_tower(x, y, 5, 12, .1, WOOD, False)
                b = (a[0]*.64+b[0]*.36, a[1]*.64+b[1]*.36)
            self.line([(a[0]*1.07, a[1]*1.08), (b[0]*1.07, b[1]*1.08)], mix(self.mood.paper, INK, .5), 2.4)
            steps = int(hypot(b[0]-a[0], b[1]-a[1])/1.75)
            for j in range(steps):
                x, y = a[0]+(b[0]-a[0])*j/steps, a[1]+(b[1]-a[1])*j/steps
                self.lift(ellipse_points(x, y, .9, .9, 6), 5)
                self.dot(x, y, 1.1, INK)
                self.dot(x, y, .75, lit(WOOD, f.uniform(-.15, .2)))
        for x0, x1, y, a in ((-32, -8, -22, .05), (-35, -12, -14, .05), (10, 34, -19, -.04), (12, 36, -11, -.04), (-32, -10, 15, -.06), (-26, -6, 23, -.06)):
            x = x0
            while x < x1:
                self.tent(x*s, y+(x-x0)*a, 6, f.choice(DRAB), a*s)
                x += 7.2
        px = 14*s
        self.block(rect(px, 8, 23, 17), "#8c2f2a", .5, .5)
        self.cone(rect(px-2, 8, 13, 11), "#a3352c", 9, ribs=False)
        self.cone(ellipse_points(px-9.5, 8, 4.2, 4.2, 10), "#d9b45c", 7, ribs=False)
        self.cone(ellipse_points(px+7, 3, 3.4, 3.4, 10), "#d9b45c", 6, ribs=False)
        for row in range(4):
            for file in range(8):
                self.person((-6+file*2)*s-4, -4+row*1.8)
        for x, y in ((-24*s, 2), (30*s, 18), (-2*s, -27)):
            self.fire(x, y)
            self.crowd(x, y, 4, 3, 6)
        self.crowd(px, 19, 11, 2, 11)

    def horde(self):
        """Everybody else: tents wherever there was room, cooking fires, washing, and tracks between them."""
        f, s = self.fx, self.side
        self.worn("#a68a60", .40)
        hearths = [(-31*s, -13), (-9*s, 15), (17*s, -17), (35*s, 9), (-37*s, 19), (4*s, -4)]
        for a, b in zip(hearths, hearths[1:]):
            m = ((a[0]+b[0])/2+f.uniform(-6, 6), (a[1]+b[1])/2+f.uniform(-5, 5))
            self.path([a, m, b], 2)
        placed = []
        for i, (x, y) in enumerate(hearths):
            color = f.choice(("#b5533c", "#6b7f8c", "#8a9a5b", "#c9a45a", CANVAS, "#8d6f5a"))
            for j in range(f.choice((6, 7, 9))):
                a, d = f.uniform(0, 2*pi), f.uniform(6.5, 13)
                u, v = x+d*1.2*cos(a), y+d*.9*sin(a)
                if abs(u) > 50 or abs(v) > 34 or any(hypot(u-p, v-q) < 5.6 for p, q in placed) or any(hypot(u-p, v-q) < 4.6 for p, q in hearths):
                    continue
                placed.append((u, v))
                if f.random() < .3:
                    self.cone(ellipse_points(u, v, 3.1, 3, 9), mix(color, CANVAS, .3), 4.4, ribs=False)
                else:
                    self.tent(u, v, f.uniform(4.4, 6.4), mix(f.choice(DRAB), color, f.uniform(0, .45)), f.uniform(-.8, .8))
            self.fire(x, y, 1.5)
            self.crowd(x, y, 4.4, 3.4, 8)
        for x, y in self.scatter(5, 14, [(p, q, 4) for p, q in placed]):
            self.line([(x-4, y-1), (x+4, y+1)], INK, .3)
            for i in range(4):
                self.poly(rect(x-3+i*2, y-.4+i*.5, 1.2, 1.7), f.choice(("#efe6d2", "#b5533c", "#56708a")), INK, .22)
        for x, y in self.scatter(9, 7, [(p, q, 4) for p, q in placed]):
            self.crates(x, y, 3, 1.4) if f.random() < .5 else self.crowd(x, y, 2.4, 1.6, 4)

    def park(self):
        """Wagons drawn up in a loop, the horse lines, and a siege tower that is still being argued over."""
        f, s = self.fx, self.side
        self.worn("#9c8057", .44)
        loop = [(-44, 6), (-41, -9), (-30, -20), (-15, -25), (0, -22), (9, -13)]
        for i, (x, y) in enumerate(loop):
            u, v = loop[(i+1) % len(loop)] if i < len(loop)-1 else (12, -4)
            self.wagon(x*s, y, atan2(v-y, (u-x)*s)+f.uniform(-.12, .12), f.choice((CANVAS, "#c9b18a", STRAW, "#a08a6a")))
        for x, y in ((-28, -5), (-17, -11), (-9, -2), (-24, 4)):
            self.crates(x*s, y, 9, 2.4)
        self.fire(-15*s, 3)
        self.crowd(-15*s, 3, 5, 3.6, 8)
        # The tower lies in its timbers: a square frame, a half-planked roof, ladders and shavings.
        tx, ty = 27*s, -9
        self.block(rect(tx, ty, 19, 17), lit(WOOD, .05), 15, .9)
        self.poly(rect(tx, ty, 13.5, 11.5), "#5e4a38", INK, .6)
        for i in range(-2, 3):
            self.line([(tx+i*3.4, ty-8.4), (tx+i*3.4, ty+8.4)], mix(WOOD, INK, .25), 1.1)
            if i < 1:
                self.poly(rect(tx, ty+i*3.1, 18, 2.5), lit(WOOD, .25+.04*i), INK, .35)
        for side in (-1, 1):
            for v in (-6, 6):
                self.block(ellipse_points(tx+side*10.6, ty+v, 1.4, 2.3, 9), mix(WOOD, INK, .3), 4, .5)
        for i in range(5):
            self.block(rect(tx-3*s+i*.8, ty+14+i*1.9, 21, 1.4, .06), lit(WOOD, .1*(i % 3)), 1.5+i*.2, .35)
        for x, a in ((tx+15*s, 1.35), (tx-14*s, 1.7)):
            for off in (-1.1, 1.1):
                self.line([(x+off, ty-7), (x+off+3*cos(a), ty+8)], WOOD, .55)
        self.crowd(tx, ty+12, 12, 4, 14)
        for row, y in enumerate((19, 27)):                  # picket ropes
            self.line([(-40*s, y), (8*s, y+1)], INK, .35)
            for i in range(13):
                self.beast((-38+i*3.6)*s, y+(1.9 if i % 2 else -1.9), pi/2 if i % 2 else -pi/2, .85)
        for x, y in ((-46*s, 22), (16*s, 24)):
            self.haystack(x, y, 3)
        for x, y in ((39, 16), (32, 22), (41, 24)):
            self.tent(x*s, y, 6, f.choice(DRAB), f.uniform(-.4, .4))

    def battery(self):
        """Two stone-throwers behind their screens, and the men who feed them."""
        f = self.fx
        self.earth(30, 19, mix(self.mood.paper, "#9c8057", .5))
        for x in (-15, 13):
            self.block(rect(x, 3, 9, 13), WOOD, 2.6, .7)
            for side in (-3.4, 3.4):
                self.block(rect(x+side, 2, 1.7, 14), mix(WOOD, INK, .2), 6, .5)
            up = -10 if (x < 0) != bool(self.turn) else -3  # one is loaded while the other lets go
            self.lift_line([(x, 10), (x, up)], 9, 1.4)
            self.line([(x, 11), (x, up-1)], INK, 2)
            self.line([(x, 10.6), (x, up-.6)], lit(WOOD, .25), 1.1)
            self.block(rect(x, 9.6, 5.4, 3.4), "#7b7168", 8, .5)
            self.oval(x, up-1, 1.7, 1.7, "#5d5148", INK, 9, .4)
            for i in range(3):
                self.person(x+f.uniform(-6, 6), f.uniform(8, 14))
        for x in (-23, -7, 5, 21):                          # wicker screens toward the wall
            self.block(rect(x, -14.4+f.uniform(-1, 1), 11, 2, f.uniform(-.1, .1)), mix(STRAW, WOOD, .5), 6, .5)
        for _ in range(18):
            self.block(ellipse_points(-1+f.gauss(0, 2.4), 8+f.gauss(0, 2), 1.15, 1.05, 7), "#9a9389", 1.8, .35)
        self.fire(25, 9, 2)
        self.crowd(0, 13, 22, 3, 12)

    def warship(self):
        """A blockading galley under a dark sail, riding across the harbor mouth."""
        foam = mix(self.mood.shallow, (255, 255, 255), .6)
        hull = [(cos(a)*27*(1 if cos(a) < 0 else 1.12), sin(a)*5.4) for a in (i*2*pi/28 for i in range(28))]
        for i in range(-8, 8):                              # a bank of oars on either side
            for side in (-1, 1):
                self.solid_pen.line(self.pixels([(i*2.5, side*4.6), (i*2.5-1.8, side*12)]), fill=255, width=5)
                self.line([(i*2.5, side*4.6), (i*2.5-1.8, side*12)], INK, .75)
                self.line([(i*2.5, side*4.6), (i*2.5-1.8, side*12)], lit(WOOD, .3), .4)
                self.dot(i*2.5-1.9, side*12.2, .7, foam)
        self.lift(hull, 4)
        self.ground(hull, mix(WOOD, "#5b2c26", .38), INK, 1)
        self.poly([(x*.9, y*.72) for x, y in hull], lit(WOOD, .12), INK, .45)
        for i in range(-10, 11):
            self.line([(i*2.2, -3.4), (i*2.2, 3.4)], mix(WOOD, INK, .45), .28)
        self.ground([(29, -1.2), (35.5, 0), (29, 1.2)], "#b98a4a", INK, .6)          # the ram
        self.house(-19, 0, 8, 6, 0, "#7d3830", "gable", 7)
        sail = [(3, -13), (7.5, -7), (8.8, 0), (7.5, 7), (3, 13), (1.6, 7), (1.2, 0), (1.6, -7)]
        self.solid_pen.polygon(self.pixels(sail), fill=255)
        self.lift(sail, 16)
        self.poly(sail, "#3a3236" if not self.turn else "#7d2f28", INK, .8)
        self.poly([(5.6, -7), (7.6, 0), (5.6, 7), (3.4, 0)], "#a3352c" if not self.turn else "#d9b45c", INK, .3)
        self.line([(2.2, -14), (2.2, 14)], INK, 1)
        self.crowd(-6, 0, 8, 2.4, 14)
        self.crowd(16, 0, 7, 1.8, 9)

    # -- a trade fair ---------------------------------------------------------
    def fair(self):
        """Two crooked lanes of booths that meet at a striped pavilion."""
        f, s = self.fx, self.side
        self.worn()
        lanes = [[(-49, 12), (-30, 6), (-11, 10), (4, 0), (22, -5), (46, -17)], [(-24, -31), (-14, -16), (4, 0), (12, 14), (26, 27)]]
        for lane in lanes:
            lane = [(x*s, y) for x, y in lane]
            self.path(lane, 6)
            for a, b in zip(lane, lane[1:]):
                angle, length = atan2(b[1]-a[1], b[0]-a[0]), hypot(b[0]-a[0], b[1]-a[1])
                for i in range(int(length/7.6)):
                    t = (i+.5)*7.6/length
                    for side in (-1, 1):
                        x, y = a[0]+(b[0]-a[0])*t-side*7*sin(angle), a[1]+(b[1]-a[1])*t+side*7*cos(angle)
                        if hypot(x-4*s, y) > 12 and f.random() < .88:
                            self.stall(x+f.uniform(-.6, .6), y+f.uniform(-.6, .6), angle+f.uniform(-.12, .12))
                self.crowd((a[0]+b[0])/2, (a[1]+b[1])/2, length*.45, 3, 16)
        self.stripes(4*s, 0, 7.4, "#b5533c")
        for x, y, color in ((-33, -14, "#56708a"), (33, 10, "#6f8a55")):
            self.stripes(x*s, y, 4.6, color, 12)
        for x, y in self.scatter(7, 10, [(x*s, y, 9) for lane in lanes for x, y in lane]+[(-33*s, -14, 6), (33*s, 10, 6)]):
            self.cart(x, y, f.uniform(0, 6), f.choice(CLOTHS)) if f.random() < .5 else self.crates(x, y, 6, 2)

    def horses(self):
        """The horse ring: a rail, two riders showing off, and everyone who thinks they know a horse."""
        f, s = self.fx, self.side
        self.worn("#c0a06c", .40, .92)
        ring = [(x*s+12*s, y-3) for x, y, _ in self.ring_of(30, 29, 18)]
        self.poly([(x*.98, y*.98) for x, y in ring], mix(self.mood.paper, "#c79f6a", .55))
        self.fence(ring)
        for x, y, a in ((28*s, -11, .5), (2*s, 6, 2.6), (14*s, -15, 0)):
            self.beast(x, y, a, 1.15)
            self.person(x, y)
        for _ in range(64):
            a = f.uniform(0, 2*pi)
            r = f.uniform(1.07, 1.2)
            self.person(12*s+29*r*cos(a), -3+18*r*sin(a))
        for i, (x, y) in enumerate(((-38, -20), (-39, -4), (-35, 12))):
            self.fence(rect(x*s, y, 15, 12, .08*(i-1)))
            for _ in range(5+i):
                self.beast(x*s+f.uniform(-5, 5), y+f.uniform(-3.6, 3.6), f.uniform(0, 6), f.uniform(.7, .95))
        for x, y in ((-16, 26), (-5, 29), (7, 27)):
            self.tent(x*s, y, 7, f.choice(CLOTHS), f.uniform(-.3, .3))
        self.haystack(-24*s, 24, 3.4)
        self.crowd(-22*s, 2, 5, 14, 16)

    def players(self):
        """A stage with a painted cloth behind it, and an audience that has brought its own stools."""
        f, s = self.fx, self.side
        self.worn("#b99a6b", .34, .9)
        x0 = -24*s
        self.block(rect(x0, -4, 11, 26, .05*s), WOOD, 4, .8)
        for i in range(-3, 4):
            self.line([(x0-5, -4+i*3.6), (x0+5, -4+i*3.6)], mix(WOOD, INK, .4), .3)
        self.block(rect(x0-7*s, -4, 2.4, 28, .05*s), "#8c2f2a" if not self.turn else "#3f5f7a", 13, .6)
        for v in (-12, -5, 3):
            self.person(x0+f.uniform(-2, 2), v)
        for row in range(9):
            r = 14+row*4.1
            for i in range(9+row*2):
                a = -1.05+2.1*(i+f.uniform(.1, .9))/(9+row*2)
                if f.random() < .86:
                    self.person(x0+s*r*cos(a), -4+r*.86*sin(a))
        for x, y, c in ((-41, 17, "#e2b04a"), (-35, 26, "#56708a"), (-44, -22, "#b5533c")):
            self.wagon(x*s, y, f.uniform(-.5, .5), c)
        for x, y in ((8, 28), (17, 25), (27, 19), (31, -24), (22, -28)):
            self.stall(x*s, y, f.uniform(-.6, .6))
        self.fire(-28*s, 20)
        self.crowd(-28*s, 20, 4, 3, 5)

    # -- harvest --------------------------------------------------------------
    def harvest(self):
        """One table so long it has to go round a tree, more at angles to it, and the last wagon home."""
        f, s = self.fx, self.side
        self.worn("#cfa94e", .40)
        spine = [(-44, 16), (-29, 8), (-13, 4), (3, 5), (18, 0), (32, -9)]
        for (ax, ay), (bx, by) in zip(spine, spine[1:]):
            self.table((ax+bx)/2*s, (ay+by)/2, hypot(bx-ax, by-ay)-1, atan2(by-ay, (bx-ax)*s))
        for x, y, w, a in ((-24, -13, 24, -.35), (3, -16, 20, .2), (-8, 21, 26, .12), (22, 17, 22, -.5)):
            self.table(x*s, y, w, a*s)
        self.plant(-37*s, -9, 7, "leafy")
        self.plant(10*s, -5, 6, "leafy")
        for x, y in ((37, 9), (43, 2), (40, 17), (-46, -2)):
            self.haystack(x*s, y, f.uniform(3, 4.4))
        self.wagon(27*s, -24, .3*s, STRAW)
        for i in (0, 1):
            self.beast((17-i*0)*s, -26+i*3.4, pi if s > 0 else 0, 1)
        self.fire(-2*s, 13, 2)
        self.crowd(0, 0, 40, 24, 40)

    def games(self):
        """Wrestlers in a ring of sand, a rope with a village at each end, and the archers a safe way off."""
        f, s = self.fx, self.side
        self.worn("#b7a45e", .34, .9)
        x, y = -27*s, -9
        self.ground(ellipse_points(x, y, 11, 9.4, 22), mix(self.mood.paper, "#e0bd7c", .7), mix(WOOD, INK, .3), .5)
        self.person(x-1, y), self.person(x+1, y+.4)
        for px, py, _ in self.ring_of(40, 13.4, 11.4):
            if f.random() < .9:
                self.person(x+px+f.uniform(-.8, .8), y+py+f.uniform(-.8, .8))
        self.line([(-19*s, 22), (25*s, 18)], WOOD, .7)
        for i in range(24):
            t = i/23
            if abs(t-.5) > .09:
                self.person((-19+44*t)*s, 22-4*t+(1 if i % 2 else -1))
        self.poly(rect(3*s, 20, 1.4, 3), "#b5432f", INK, .3)
        self.crowd(3*s, 28, 20, 2.6, 24)
        for i in range(4):
            v = -26+i*6.4
            self.cone(ellipse_points(42*s, v, 2.4, 2.2, 10), STRAW, 3.4, ribs=False)
            self.dot(42*s, v, .9, "#b5432f")
            self.person(12*s, v)
            if i % 2:
                self.line([(20*s, v), (24*s, v)], INK, .3)
        self.crowd(6*s, -16, 2.4, 12, 14)
        for a, b in ((-44, 14), (-38, 23), (-5, -28)):
            self.tent(a*s, b, 7, f.choice(CLOTHS), f.uniform(-.4, .4))

    def threshing(self):
        """The threshing floors, with oxen going round and the straw piled up for the children to ruin."""
        f, s = self.fx, self.side
        self.worn("#d6b45e", .46, .92)
        for x, y, r in ((-23, -9, 14), (13, 12, 16)):
            x *= s
            self.block(ellipse_points(x, y, r+1.4, (r+1.4)*.84, 26), "#b7a78e", 1.4, .6)
            self.oval(x, y, r, r*.84, "#ecd28a", mix(STRAW, INK, .5), 26, .5)
            for k in (.8, .6, .4):
                self.oval(x, y, r*k, r*.84*k, None, mix(STRAW, INK, .22), 24, .35)
            self.block(ellipse_points(x, y, .9, .9, 7), WOOD, 5, .4)
            for i in range(3):
                a = i*.42+r
                self.beast(x+r*.68*cos(a), y+r*.57*sin(a), a+pi/2, 1)
            self.person(x+r*.4, y+2)
        for x, y, r in ((-2, -23, 6), (8, -27, 5), (17, -20, 6.4), (30, -13, 4.6), (-44, 10, 5)):
            self.haystack(x*s, y, r)
        for _ in range(26):
            x, y = f.gauss(-26, 6)*s, f.gauss(19, 3.4)
            self.block(ellipse_points(x, y, 1.3, 1.1, 8), "#e6d3a4", 1.8, .35)
        self.wagon(-41*s, 24, .2, STRAW)
        self.wagon(38*s, 6, 1.3, STRAW)
        self.crowd(5*s, -14, 14, 5, 14)
        self.crowd(-20*s, 12, 12, 5, 12)

    # -- a feast day ----------------------------------------------------------
    def feast(self):
        """The bonfire. The dancers have made one long line of it and lost control of the far end."""
        f, s = self.fx, self.side
        self.worn()
        x0, y0 = -10*s, -2
        for i in range(9):
            a = i*2*pi/9
            self.line([(x0+6*cos(a), y0+6*sin(a)), (x0, y0)], INK, 1.5)
            self.line([(x0+5.8*cos(a), y0+5.8*sin(a)), (x0, y0)], WOOD, .9)
        self.fire(x0, y0, 5)
        for i in range(74):                                 # a spiral that runs off across the field
            t = i/73
            a, r = 1.2+t*11.4, 11+t*22
            x, y = x0+r*1.12*cos(a)*s+t**3*22*s, y0+r*.84*sin(a)-t**3*6
            if abs(x) < 52 and abs(y) < 36:
                self.person(x+f.uniform(-.4, .4), y+f.uniform(-.4, .4))
        self.block(rect(30*s, 21, 20, 7, -.3*s), WOOD, 3, .6)
        for i in range(4):
            self.block(ellipse_points((24+i*4)*s, 23-i*1.2, 1.5, 1.5, 9), "#b5533c" if i % 2 else CANVAS, 5, .4)
        for x, y in ((40, -14), (46, -4), (33, -24), (-46, 12), (-42, 24), (-47, -12), (-33, -29)):
            self.tent(x*s, y, f.uniform(6, 8.4), f.choice(CLOTHS), f.uniform(-.7, .7))
        self.crowd(33*s, 8, 11, 6, 18)

    def picnic(self):
        """Families on blankets under the trees, each a polite distance from the next."""
        f, s = self.fx, self.side
        self.worn("#a9b06a", .34, .9)
        trees = [(-36*s, -18, 8), (24*s, -22, 7), (43*s, 12, 7.5), (-8*s, 27, 6.5)]
        for x, y in self.scatter(15, 13.5, trees, 47, 31):
            a, color = f.uniform(-.7, .7), f.choice(CLOTHS)
            self.ground(rect(x, y, 7.6, 5.8, a), mix(color, CANVAS, .15), INK, .35)
            self.poly(rect(x, y, 5.4, 3.8, a), None, CANVAS, .4)
            for _ in range(f.choice((3, 4, 5, 6))):
                b = f.uniform(0, 2*pi)
                self.person(x+4.6*cos(b), y+3.6*sin(b))
            self.dot(x, y, .8, "#8a5a38")
        for x, y, r in trees:
            self.plant(x, y, r, "leafy")
        for x, y in ((8, 2), (-20, 9)):
            self.fire(x*s, y, 1.3)
        for _ in range(9):                                  # children, going round and round
            self.person(-2*s+f.uniform(-7, 7), -12+f.uniform(-4, 4))

    def vigil(self):
        """A procession winding up to a shrine under an awning, with a lamp in every hand."""
        f, s = self.fx, self.side
        self.worn("#b99a6b", .30, .9)
        way = [(-50, 24), (-32, 29), (-15, 20), (-20, 6), (-36, -3), (-30, -18), (-10, -22), (4, -12), (17, -4)]
        way = [(x*s, y) for x, y in way]
        self.path(way, 6)
        for a, b in zip(way, way[1:]):
            n = max(2, int(hypot(b[0]-a[0], b[1]-a[1])/2.6))
            for i in range(n):
                x, y = a[0]+(b[0]-a[0])*i/n, a[1]+(b[1]-a[1])*i/n
                for side in (-1.3, 1.3):
                    self.person(x+f.uniform(-.4, .4), y+side)
                if i % 2:
                    self.dot(x, y, .75, "#f7c04a")
                    self.dot(x, y, .4, "#fff3c0")
        x0 = 29*s
        for k in (1, .8):
            self.block(rect(x0, 0, 24*k, 22*k), lit(self.style.stone, .3), 1.6 if k == 1 else 3, .6)
        self.cone(rect(x0, 0, 13, 12), "#e2b04a" if not self.turn else "#7a5a8c", 10, ribs=False)
        for u in (-8.4, 8.4):
            for v in (-7.6, 7.6):
                self.block(ellipse_points(x0+u, v, 1, 1, 8), CANVAS, 8, .4)
        for x, y in self.scatter(26, 5, [(x0, 0, 14), *((x, y, 6) for x, y in way)], 50, 34):
            self.crowd(x, y, 1.6, 1.2, f.choice((1, 2, 3)))
        for x, y in ((14, 24), (24, 27), (35, 24), (12, -28), (24, -29)):
            self.stall(x*s, y, f.uniform(-.3, .3))

    # -- over the street ------------------------------------------------------
    def across(self, cloths, sag, size):
        """Lines hung from house to house, high over the traffic."""
        for u in (-9, 0, 9):
            for side in (-1, 1):
                self.solid_pen.polygon(self.pixels(ellipse_points(u, side*20, 1.1, 1.1, 8)), fill=255)
                self.poly(ellipse_points(u, side*20, .9, .9, 8), WOOD, INK, .4)
            path = [(u+sag*(1-(v/20)**2), v) for v in range(-20, 21, 3 if len(cloths) > 1 else 2)]
            self.solid_pen.line(self.pixels(path), fill=255, width=3)
            self.line(path, INK, .45)
            for i, (x, y) in enumerate(path[1:-1]):
                cloth = [(x, y-size), (x, y+size), (x+size*2.1, y)] if len(cloths) > 1 else rect(x+size, y, size*2, 1.5)
                self.solid_pen.polygon(self.pixels(cloth), fill=255)
                self.silhouettes.append([(px+13, py+11) for px, py in (self.point(*p) for p in cloth)])  # it hangs clear of the street
                self.poly(cloth, cloths[(i+u) % len(cloths)], INK, .3)

    def bunting(self):
        self.across(CLOTHS, 1.6, 1.45)

    def drapes(self):
        self.across(("#2d2a30",), .8, 1.7)
