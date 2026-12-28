"""Mountains around a city, and cities cut into them.

A rock city keeps its walls only where the ground is open. On its mountain side the streets climb in shelves, and
every shelf has a cliff behind it with doors, windows and galleries cut into the stone. Everything is worked out on
a raster of depth: how many paces a spot lies inside the mountain, less than nothing for open ground.
"""
from math import atan2, cos, exp, hypot, pi, sin

import cv2
import numpy as np
from PIL import Image, ImageDraw

from outlines import GATE, ORIGIN, SPAN, _trace
from scenery import CANVAS
from sunlit_ink import HEIGHT_STEP, INK, SCALE, ellipse_points, lit, mix, rect

SHELF, FACE = 43, 10            # paces from one cliff to the next, and what the cliff itself takes up
STEP_UP = 5                     # height of one shelf above the last
BEARINGS = {"N": (0, -1), "NE": (.71, -.71), "E": (1, 0), "SE": (.71, .71),
            "S": (0, 1), "SW": (-.71, .71), "W": (-1, 0), "NW": (-.71, -.71)}
WARES = ("#b5533c", "#56708a", "#c99a3f", "#efe6d2", "#8a9a5b")


class Mountain:
    """Mixed into CapitalDrawing. `lie` says what the city stands beside."""
    lie = None
    depth = None                # the raster, for rock cities only
    cliffs = ()                 # lines no house may cross
    valley = None               # outline of the level part of town

    @property
    def rock(self):
        return self.lie.rock if self.lie else None

    # -- the raster ---------------------------------------------------------
    def survey_rock(self):
        """Depth into the mountain for every pace of the plan, and which way is up."""
        xs, ys = np.meshgrid(np.arange(SPAN[0], dtype=np.float32)-ORIGIN[0], np.arange(SPAN[1], dtype=np.float32)-ORIGIN[1])
        across, total = xs*self.style.mirror, np.zeros(SPAN[::-1], np.float32)
        self.reaches = {}
        lag = self.capital.territory % 7
        for side, foot in self.rock.sides.items():
            reach, along = {"E": (across, ys), "W": (-across, ys), "S": (ys, across), "N": (-ys, across)}[side]
            wander = 9*np.sin(along*.016+lag)+4.5*np.sin(along*.041+lag*2)
            self.reaches[side] = reach-foot+wander
            total += np.exp(self.reaches[side]/38)
        self.depth = 38*np.log(np.maximum(total, 1e-9))
        smooth = cv2.GaussianBlur(self.depth, (0, 0), 6)
        gx, gy = cv2.Sobel(smooth, cv2.CV_32F, 1, 0), cv2.Sobel(smooth, cv2.CV_32F, 0, 1)
        size = np.maximum(np.hypot(gx, gy), 1e-6)
        self.uphill = gx/size, gy/size
        self.crown = self.rock.shelves*SHELF

    def deep(self, x, y):
        if self.depth is None:
            return -999
        i, j = min(max(round(y+ORIGIN[1]), 0), SPAN[1]-1), min(max(round(x+ORIGIN[0]), 0), SPAN[0]-1)
        return float(self.depth[i, j])

    def up(self, x, y):
        i, j = min(max(round(y+ORIGIN[1]), 0), SPAN[1]-1), min(max(round(x+ORIGIN[0]), 0), SPAN[0]-1)
        return float(self.uphill[0][i, j]), float(self.uphill[1][i, j])

    def seat_in_rock(self):
        """Open the wall on the mountain side and let the shelves climb out of the town."""
        self.survey_rock()
        mask = np.zeros(SPAN[::-1], np.uint8)
        cv2.fillPoly(mask, [np.array([(round(x+ORIGIN[0]), round(y+ORIGIN[1])) for x, y in self.wall], np.int32)], 255)
        level = mask.copy()
        level[self.depth > 0] = 0
        for a in self.reaches.values():         # streets run right into the angle where two cliffs meet
            for b in self.reaches.values():
                if a is not b:
                    level[(a > -120) & (b > -120) & (self.depth <= 0)] = 255
        # A shelf belongs to the town when the ground straight below it does.
        rows, columns = np.mgrid[0:SPAN[1], 0:SPAN[0]].astype(np.float32)
        drop = np.maximum(self.depth+9, 0)
        below = cv2.remap(cv2.dilate(level, np.ones((9, 9), np.uint8)), columns-self.uphill[0]*drop, rows-self.uphill[1]*drop,
                          cv2.INTER_NEAREST)
        shelves = ((self.depth > -2) & (self.depth < self.crown) & (below > 0)).astype(np.uint8)*255
        for side in (0, 1):             # stay on the sheet
            limit = (586, 376)[side]
            axis = np.abs(columns-ORIGIN[0]) if side == 0 else np.abs(rows-ORIGIN[1])
            shelves[axis > limit] = 0
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
        town = cv2.morphologyEx(cv2.morphologyEx(cv2.max(level, shelves), cv2.MORPH_CLOSE, kernel), cv2.MORPH_OPEN, kernel)
        self.town_mask = town
        self.from_town = cv2.distanceTransform(255-town, cv2.DIST_L2, 5)
        ground = town.copy()
        ground[self.depth > -5] = 0
        self.valley = _trace(cv2.morphologyEx(ground, cv2.MORPH_OPEN, kernel), 4)
        edge = _trace(town, 3)
        at_gate = min(range(len(edge)), key=lambda i: self.reach(*GATE, edge[i], edge[(i+1) % len(edge)]))+1
        edge = [p for p in edge[at_gate:]+edge[:at_gate] if hypot(p[0]-GATE[0], p[1]-GATE[1]) > 24]
        self.wall = [GATE, *edge]
        # The wall itself ends where it meets the cliff.
        first = next((i for i, p in enumerate(edge) if self.deep(*p) > 7), len(edge))
        last = next((i for i, p in enumerate(edge[::-1]) if self.deep(*p) > 7), len(edge))
        self.rampart = [*self.into_rock(edge[len(edge)-last-1:]), GATE, *self.into_rock(edge[:first+1][::-1])[::-1]]
        self.rampart = [p for i, p in enumerate(self.rampart) if not i or hypot(p[0]-self.rampart[i-1][0], p[1]-self.rampart[i-1][1]) > 1]
        # A town that fills a pass has a second wall at the other end, with a gate where the main street leaves.
        self.far_walls, self.postern = [], None
        run = []
        for p in [*edge[first+1:len(edge)-last-1], None]:
            if p and self.deep(*p) < 7:
                run.append(p)
            elif run:
                i, j = edge.index(run[0]), edge.index(run[-1])
                whole = [edge[i-1], *run, edge[(j+1) % len(edge)]]
                whole = self.into_rock(whole)
                whole = self.into_rock(whole[::-1])[::-1]
                if len(whole) > 1 and hypot(whole[0][0]-whole[-1][0], whole[0][1]-whole[-1][1]) > 90:
                    self.far_walls.append(whole)
                run = []
        for whole in self.far_walls:
            for a, b in zip(whole, whole[1:]):
                if (a[1] > -18) != (b[1] > -18):
                    self.postern = a[0]+(b[0]-a[0])*(-18-a[1])/(b[1]-a[1]), -18
        faces = [self.contour(k*SHELF+FACE/2) for k in range(self.rock.shelves+1)]
        self.faces = faces
        self.cliffs = [run for runs in faces for run in runs]
        self.cliffs += self.far_walls
        if self.rock.use == "farms":
            self.cliffs += [run for k in range(self.rock.shelves) for level in (15, 26, 37) for run in self.contour(k*SHELF+level)]
        self.ledges = [run for k in range(self.rock.shelves) for run in self.contour(k*SHELF+FACE+4)]

    def into_rock(self, path):
        """Trim a stretch of wall whose first point is inside the mountain so that it stops in the cliff."""
        if len(path) < 2:
            return path
        (ax, ay), (bx, by) = path[0], path[1]
        for i in range(41):
            t = i/40
            x, y = ax+(bx-ax)*t, ay+(by-ay)*t
            if self.deep(x, y) < 7:
                return [(x, y), *path[1:]]
        return path[1:]

    def contour(self, level):
        """The line at one depth, cut into the stretches that run through the town."""
        shapes, _ = cv2.findContours((self.depth > level).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        near = cv2.dilate(self.town_mask, np.ones((15, 15), np.uint8)) > 0
        runs = []
        for shape in shapes:
            points = shape[:, 0]
            good = near[points[:, 1], points[:, 0]]
            good &= (points[:, 0] > 2) & (points[:, 0] < SPAN[0]-3) & (points[:, 1] > 2) & (points[:, 1] < SPAN[1]-3)
            if not good.any():
                continue
            if not good.all():
                start = int(np.flatnonzero(~good)[0])
                points, good = np.roll(points, -start, 0), np.roll(good, -start)
            run = []
            for point, kept in zip(points.tolist(), good.tolist()):
                if kept:
                    run.append((float(point[0]-ORIGIN[0]), float(point[1]-ORIGIN[1])))
                elif run:
                    runs.append(run)
                    run = []
            if run:
                runs.append(run)
        done = []
        for run in runs:
            if len(run) < 40:
                continue
            path = np.array(run)
            kernel = np.ones(13)/13
            path = np.stack([np.convolve(np.pad(path[:, i], 6, mode="edge"), kernel, "valid") for i in (0, 1)], 1)
            done.append([tuple(p) for p in path[::4].tolist()]+[tuple(path[-1].tolist())])
        return done

    # -- stone --------------------------------------------------------------
    def raise_rock(self):
        """Color the mountain and lift it, shelf by shelf, before anything stands on it."""
        wide, high = self.image.size
        k = 2
        rows, columns = np.mgrid[0:high//k, 0:wide//k].astype(np.float32)
        ox, oy = self.point(0, 0)
        (ux, uy), (vx, vy) = self.point(1, 0), self.point(0, 1)
        a, b, c, d = ux-ox, vx-ox, uy-oy, vy-oy
        det = a*d-b*c
        dx, dy = columns*k/SCALE-ox, rows*k/SCALE-oy
        px, py = (d*dx-b*dy)/det+ORIGIN[0], (a*dy-c*dx)/det+ORIGIN[1]

        def seen(raster, how=cv2.INTER_LINEAR):
            return cv2.remap(raster, px, py, how, borderMode=cv2.BORDER_REPLICATE)

        depth = seen(self.depth)
        town = seen(self.town_mask, cv2.INTER_NEAREST) > 0
        rise = np.zeros_like(depth)
        for n in range(self.rock.shelves+1):
            rise += STEP_UP*np.clip((depth-n*SHELF)/FACE, 0, 1)
        wild = np.clip((depth+6)/16, 0, 1)*(STEP_UP+3)+np.clip(depth/self.crown, 0, 1)*STEP_UP*self.rock.shelves
        rise = np.where(town, rise, wild)
        lifted = cv2.resize(np.clip(rise*HEIGHT_STEP, 0, 255).astype(np.uint8), (wide, high), interpolation=cv2.INTER_LINEAR)
        self.heights = Image.fromarray(cv2.max(np.array(self.heights), lifted))
        self.height_pen = ImageDraw.Draw(self.heights)
        stone = np.array(self.bedrock(), np.float32)
        paint = np.clip((depth+5)/9, 0, 1)*(1-town)
        paint = cv2.resize(paint.astype(np.float32), (wide, high))[..., None]
        grain = cv2.resize(self.grain.astype(np.float32), (wide, high))[..., None]
        sheet = np.array(self.image).astype(np.float32)
        self.image = Image.fromarray((sheet*(1-paint)+stone*(1.04-.16*grain)*paint).clip(0, 255).astype(np.uint8))
        self.draw = ImageDraw.Draw(self.image)
        self.wild_peaks()

    def bedrock(self):
        return mix(self.style.stone, self.mood.paper, .22)

    def wild_peaks(self):
        """Peaks above and beside the shelves, thickest where no one could build."""
        f, placed = self.fx, []
        self.courts = [] if self.rock.use == "farms" else self.sunken_courts()
        spots = []
        for _ in range(9000):
            x, y = f.uniform(-690, 690), f.uniform(-455, 455)
            depth = self.deep(x, y)
            if depth < 2:
                continue
            away = float(self.from_town[round(y+ORIGIN[1]), round(x+ORIGIN[0])])
            r = min(9+away*.5+f.uniform(-4, 7), f.choice((16, 24, 34, 46, 56)), 11+max(0, depth)*.4+f.uniform(0, 8))
            if r < 8 or away < r*1.22+2 or depth < r*.35:
                continue
            px, py = self.point(x, y)
            if hypot(px-1095, py-82) < r*1.3+40 or px > 1025-r*1.2 and py > 722-r or not (-r < px < 1200+r and -r < py < 780+r):
                continue
            spots.append((r, x, y))
        self.stacked = True
        for r, x, y in sorted(spots, key=lambda s: -s[0]):
            if any(hypot(x-a, y-b) < (r+q)*.56 for q, a, b in placed) or any(hypot(x-a, y-b) < r*1.05+11 for a, b in self.courts):
                continue
            placed.append((r, x, y))
        for r, x, y in sorted(placed):
            self.crag(x, y, r, min(20, r*f.uniform(.42, .58)), f.uniform(.55, 1.25))
        self.scree()
        self.stacked = False
        for x, y in self.courts:
            self.sunken_court(x, y)

    def scree(self):
        """Boulders and buttresses where the shelves run out against the mountain."""
        f = self.fx
        shapes, _ = cv2.findContours(self.town_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        rim = max(shapes, key=cv2.contourArea)[:, 0]
        since = 0
        for i, j in rim.tolist():
            since += 1
            depth = float(self.depth[j, i])
            if since < 9 or not 6 < depth < self.crown-7:
                continue
            since, r = f.uniform(-4, 3), f.uniform(8, 15)
            self.crag(i-ORIGIN[0], j-ORIGIN[1], r, r*.62, f.uniform(.3, .8))

    def sunken_courts(self):
        """Light wells: the only sign, from above, of the houses inside the mountain."""
        f, found = self.fx, []
        for _ in range(900):
            x, y = f.uniform(-600, 600), f.uniform(-390, 390)
            away = float(self.from_town[round(y+ORIGIN[1]), round(x+ORIGIN[0])])
            if not 13 < away < 40 or self.deep(x, y) < self.crown-6 or not self.on_sheet(x, y, 18):
                continue
            if all(hypot(x-a, y-b) > 54 for a, b in found):
                found.append((x, y))
        return found[:9]

    def sunken_court(self, x, y):
        f, stone = self.fx, self.bedrock()
        a = atan2(*reversed(self.up(x, y)))+pi/2
        floor = self.height_at(x, y)
        w, h = f.uniform(15, 20), f.uniform(11, 14)
        self.poly(rect(x, y, w+4, h+4, a), lit(stone, .22), INK, .6)
        hole = rect(x, y, w, h, a)
        self.height_pen.polygon(self.pixels(hole), fill=max(0, round((floor-7)*HEIGHT_STEP)))
        self.poly(hole, mix(self.mood.paper, stone, .35), INK, .8)
        for i in range(4):              # rooms open onto the court
            u, v = -w*.36+i*w*.24, -h*.5
            self.arch(x+u*cos(a)-v*sin(a), y+u*sin(a)+v*cos(a), a+pi, 2.2, 3.6)
        if f.random() < .6:
            self.oval(x+w*.2*cos(a), y+w*.2*sin(a), 2.2, 2.2, mix(self.style.green, (116, 142, 72), .4), INK, 9, .5)
        self.crowd(x, y, w*.3, h*.2, 2)
        if f.random() < .75:
            self.smoke[:0] = [self.point(x+w*.8*cos(a), y+w*.8*sin(a))]

    def arch(self, x, y, out, wide, tall, color=INK, frame=True):
        """A dark doorway whose foot is at x, y. `out` is the direction along the cliff."""
        ux, uy = cos(out), sin(out)
        vx, vy = -uy, ux                # up the cliff
        def at(u, v):
            return x+u*ux+v*vx, y+u*uy+v*vy
        dome = [(wide/2*cos(i*pi/6), tall-wide/2+wide/2*sin(i*pi/6)) for i in range(7)]
        shape = [(wide/2, 0), *dome, (-wide/2, 0)]
        if frame:
            self.poly([at(u*1.42, v*1.14) for u, v in shape], lit(self.bedrock(), .38), INK, .35)
        self.poly([at(*p) for p in shape], color)

    def cliff(self, run, k):
        """One cliff face with its doors, windows and washing, drawn from its foot to its lip."""
        f, stone, broken = self.fx, self.bedrock(), self.rock.broken
        low, top = [], []
        for x, y in run:
            ux, uy = self.up(x, y)
            low.append((x-ux*FACE/2, y-uy*FACE/2))
            top.append((x+ux*FACE/2, y+uy*FACE/2))
        for a, b, c, d in zip(low, low[1:], top[1:], top):
            shine = self.facing((c[0]+d[0])/2, (c[1]+d[1])/2, (a[0]+b[0])/2, (a[1]+b[1])/2)
            tone = lit(stone, shine*(.30 if shine > 0 else .42)+f.uniform(-.07, .05)-.06)
            self.poly([a, b, c, d], tone)
            for t in (.2, .7):
                s0, s1 = (a[0]+(b[0]-a[0])*t, a[1]+(b[1]-a[1])*t), (d[0]+(c[0]-d[0])*t, d[1]+(c[1]-d[1])*t)
                lo, hi = f.uniform(0, .3), f.uniform(.45, 1)
                self.line([(s0[0]+(s1[0]-s0[0])*lo, s0[1]+(s1[1]-s0[1])*lo), (s0[0]+(s1[0]-s0[0])*hi, s0[1]+(s1[1]-s0[1])*hi)],
                          mix(tone, INK, .40), .34)
        self.line(low, mix(stone, INK, .75), .7)
        self.line(top, INK, .95)
        self.line([(x+(u-x)*.93, y+(v-y)*.93) for (x, y), (u, v) in zip(low, top)], lit(stone, .55), .7)
        if self.rock.use == "farms":
            return
        s, since = 0, 5
        for a, b in zip(low, low[1:]):
            length = hypot(b[0]-a[0], b[1]-a[1])
            since += length
            if since < 7.4 or not self.inside(*a):
                continue
            since = f.uniform(0, 2.4)
            if broken and f.random() < .45:
                continue
            ux, uy = self.up(*a)
            out = atan2(uy, ux)-pi/2
            if self.rock.use == "gems" and f.random() < .5:
                for _ in range(3):
                    gx, gy = a[0]+ux*f.uniform(2, 8)+f.uniform(-2, 2), a[1]+uy*f.uniform(2, 8)+f.uniform(-2, 2)
                    self.poly(ellipse_points(gx, gy, 1.5, 1.1, 5, f.uniform(0, 3)), f.choice(("#9a86d8", "#b99be0", "#7f6cc4")), INK, .35)
                continue
            door = f.random() < .55
            self.arch(*a, out, 3.6 if door else 2.4, 6 if door else 4.2)
            if door and f.random() < .45:       # an awning, or a rug hung out of the window above
                cx, cy = a[0]-ux*1.6, a[1]-uy*1.6
                cloth = rect(cx, cy, 5, 2.8, out)
                self.poly(cloth, mix(f.choice(WARES), self.mood.paper, .15), INK, .35)
            for shift in (-3.1, 3.1):
                if f.random() < .5:
                    wx, wy = a[0]+shift*cos(out)+ux*6.4, a[1]+shift*sin(out)+uy*6.4
                    self.poly(rect(wx, wy, 1.4, 1.7, out), INK)
                    if f.random() < .18:
                        self.poly(rect(wx-ux*2, wy-uy*2, 1.9, 2.8, out), f.choice(WARES), INK, .3)

    def stairs(self):
        """Flights from shelf to shelf, never straight above one another except for the great one."""
        f, stone, rock = self.fx, self.bedrock(), self.rock
        pale = lit(mix(self.mood.paper, stone, .3), .2)
        for k, runs in enumerate(self.faces):
            for run in runs:
                if k == rock.shelves:
                    picks = [.5]                # up to the goats
                else:
                    count = max(1, round(len(run)*4/170))
                    picks = [(i+(.3 if k % 2 else .62))/count for i in range(count)]
                for t in picks:
                    x, y = run[min(len(run)-1, int(t*len(run)))]
                    if not self.inside(x-self.up(x, y)[0]*9, y-self.up(x, y)[1]*9):
                        continue
                    ux, uy = self.up(x, y)
                    a = atan2(uy, ux)
                    if self.royal and k == 0 and hypot(x-self.royal[0], y-self.royal[1]) < 66:
                        continue
                    self.poly(rect(x-ux, y-uy, FACE+5, 6.4, a), pale, INK, .7)
                    for i in range(9):
                        u = -FACE/2-3+i*1.8
                        self.line([(x+u*ux-3.1*-uy, y+u*uy-3.1*ux), (x+u*ux+3.1*-uy, y+u*uy+3.1*ux)], mix(pale, INK, .5), .35)
                    if k == rock.shelves and rock.use == "homes":
                        self.goats(x+ux*20, y+uy*20)

    def goats(self, x, y):
        f = self.fx
        self.stacked = True
        self.poly(ellipse_points(x, y, 15, 11, 13), mix(self.mood.paper, self.foliage(), .45), mix(self.bedrock(), INK, .5), .5)
        for _ in range(8):
            self.beast(x+f.uniform(-11, 11), y+f.uniform(-7, 7), f.uniform(0, 6), .8, f.choice(("#efe3cb", "#e4d6bd", "#8b6547")))
        self.person(x+3, y+8)
        self.stacked = False

    def carve(self):
        """Cliff faces, stairs, farms and the great front, once the streets are down."""
        if self.royal:
            x, y, a = self.royal
            self.fixtures += [(x+u*cos(a), y+u*sin(a), 17) for u in (-34, -17, 0, 17, 34)]
        if self.rock.use == "farms":
            self.farm_shelves()
        for k, runs in enumerate(self.faces):
            for run in runs:
                self.cliff(run, k)
        self.stairs()
        if self.royal:
            self.great_front(*self.royal)
        if self.rock.broken:
            self.rubble()

    def great_front_spot(self):
        if not self.rock.portal:
            return None
        side, place = self.rock.portal
        want = {"S": (place*self.style.mirror, 500), "N": (place*self.style.mirror, -500),
                "E": (500*self.style.mirror, place), "W": (-500*self.style.mirror, place)}[side]
        axis = 0 if side in "NS" else 1
        points = [p for run in self.faces[0] for p in run]
        x, y = min(points, key=lambda p: abs(p[axis]-want[axis])+.05*hypot(p[0]-want[0], p[1]-want[1]))
        ux, uy = self.up(x, y)
        return x-ux*FACE/2, y-uy*FACE/2, {"S": 0, "N": pi}.get(side, -pi/2 if ux > 0 else pi/2)

    def great_front(self, x, y, a):
        """The royal galleries: a carved front of five tall arches, with a stair before it as wide as the street."""
        stone, f = lit(self.bedrock(), .16), self.fx
        ux, uy = cos(a+pi/2), sin(a+pi/2)
        def at(u, v):
            return x+u*cos(a)+v*ux, y+u*sin(a)+v*uy
        self.stacked = True
        for i in range(5):
            self.block(rect(*at(0, -4-i*2.6), 74-i*3, 2.7, a), lit(stone, .22-i*.05), 1.8-i*.35, .5)
        self.stacked = False
        base = STEP_UP*HEIGHT_STEP
        front = rect(*at(0, 5.5), 92, 17, a)
        self.height_pen.polygon(self.pixels(front), fill=round(base*1.7))
        self.poly(front, lit(stone, .1), INK, 1)
        self.line([at(-45, 11.6), at(45, 11.6)], INK, .6)
        self.line([at(-45, 12.6), at(45, 12.6)], lit(stone, .5), .9)
        for i in range(-2, 3):
            wide, tall = (9.6, 13) if i == 0 else (7.6, 10.4)
            if self.rock.broken and i in (-1, 2):
                self.boulders(*at(i*17, 1), 9, 7)
                continue
            self.arch(*at(i*17, -2.6), a, wide, tall)
        for i in range(6):
            px, py = at(-42.5+i*17, -1.6)
            if self.rock.broken and i in (1, 4):
                continue
            self.block(ellipse_points(px, py, 2, 2, 10), lit(stone, .42), 12, .6)
        if not self.rock.broken:
            for u in (-46, 46):
                self.square_tower(*at(u, 3), 14, 17, a, banner=True)
        self.crowd(*at(0, -20), 30, 4, 16)

    def boulders(self, x, y, spread, count):
        f = self.fx
        self.stacked = True
        for _ in range(count):
            self.crag(x+f.gauss(0, spread*.6), y+f.gauss(0, spread*.5), f.uniform(2.2, 5.4), f.uniform(2, 4))
        self.stacked = False

    def rubble(self):
        """What the earthquake left: whole lengths of cliff lying in the street below them."""
        f = self.fx
        points = [p for runs in self.faces for run in runs for p in run]
        for _ in range(26):
            x, y = f.choice(points)
            ux, uy = self.up(x, y)
            self.boulders(x-ux*f.uniform(4, 15), y-uy*f.uniform(4, 15), f.uniform(7, 14), f.choice((5, 8, 12)))
        for start, bearing in (((-60, 190), -1.25), ((250, 60), 2.8), ((120, 215), -2.0)):
            x, y = start[0], start[1]
            path = [(x, y)]
            for _ in range(15):
                bearing += f.uniform(-.55, .55)
                x, y = x+15*cos(bearing), y+15*sin(bearing)
                path.append((x, y))
            self.line(path, mix(self.mood.paper, INK, .5), 4.6)
            self.line(path, "#3b2d26", 2.6)
        for _ in range(7):
            x, y = f.choice(points)
            self.smoke[:0] = [self.point(x, y)]

    def farm_shelves(self):
        """Stepped fields and gardens in place of streets, watered from the top."""
        f = self.fx
        tones = ("#8fa25e", "#a3b56b", "#c9b562", "#7c9456", "#b3a35c")
        for k in range(self.rock.shelves):
            for run in self.contour(k*SHELF+FACE+(SHELF-FACE)/2):
                i = 0
                while i < len(run)-4:
                    j = min(len(run)-1, i+f.randrange(5, 11))
                    tone = mix(self.mood.paper, f.choice(tones), f.uniform(.45, .7))
                    near = [(x-self.up(x, y)[0]*12, y-self.up(x, y)[1]*12) for x, y in run[i:j]]
                    far = [(x+self.up(x, y)[0]*12, y+self.up(x, y)[1]*12) for x, y in run[i:j]]
                    if all(self.inside(*p) for p in (near[0], near[-1], far[0], far[-1])):
                        self.poly(near+far[::-1], tone, mix(tone, INK, .45), .5)
                        for t in (.2, .4, .6, .8):
                            self.line([(a+(c-a)*t, b+(d-b)*t) for (a, b), (c, d) in zip(near, far)], mix(tone, INK, .28), .45)
                        if f.random() < .4:
                            for p in run[i+1:j-1:2]:
                                self.plant(*p, 3.4, "leafy")
                        elif f.random() < .5:
                            self.crowd(*run[(i+j)//2], 7, 4, 2)
                    i = j

    # -- mountains at a distance --------------------------------------------
    def ranges(self):
        """Peaks along the edges of the sheet, only on the sides where the map has mountains."""
        f, reserved, peaks = self.fx, list(self.taken), []
        for _ in range(3600):
            px, py = f.uniform(-20, 1220), f.uniform(-20, 800)
            x, y = px-600, py-390
            # Stretch the sheet square so a corner is a corner, then see which way this spot lies.
            u, v = x/600, y/390
            total = sum(max(0, (u*bx+v*by)/(hypot(u, v) or 1)-.70)/.30*self.lie.ranges.get(name, 0)
                        for name, (bx, by) in BEARINGS.items())
            if total < 14:
                continue
            total = min(total, 125)
            edge = min(px, 1200-px, py, 780-py)
            reach = 26+total*(.95 if abs(u) > abs(v) else .62)
            if edge > reach:
                continue
            r = 13+(total*.36)*(1-max(edge, 0)/reach*.55)*f.uniform(.6, 1.1)
            peaks.append((r, *self.unturn(px, py), px, py, total))
        placed = []
        for r, x, y, px, py, total in sorted(peaks, reverse=True):
            if self.inside(x, y) or not self.dry(x, y, r*.8) or any(hypot(x-a, y-b) < r*1.3+c for a, b, c in reserved):
                continue
            if any(hypot(x-a, y-b) < (r+c)*.78 for a, b, c, _ in placed):
                continue
            border, lane = self.wall_path() or self.wall, self.approach()
            if any(self.reach(x, y, a, b) < r*1.35+14 for a, b in zip(border, border[1:])):
                continue
            if any(self.reach(x, y, a, b) < r*1.3+12 for a, b in zip(lane, lane[1:])):
                continue
            if hypot(px-1095, py-82) < r*1.4+40 or px > 1025-r and py > 720-r:
                continue
            placed.append((x, y, r, total))
        for x, y, r, total in sorted(placed, key=lambda p: p[2]):
            self.crag(x, y, r, min(34, r*f.uniform(.62, .85)), f.uniform(.55, 1.1))
            self.taken.append((x, y, r))
            self.peaks.append((x, y, r))

    @staticmethod
    def reach(x, y, a, b):
        dx, dy = b[0]-a[0], b[1]-a[1]
        t = min(1, max(0, ((x-a[0])*dx+(y-a[1])*dy)/((dx*dx+dy*dy) or 1)))
        return hypot(x-a[0]-t*dx, y-a[1]-t*dy)

    def sea_cliffs(self):
        """A shore that falls straight into the water, everywhere but at the quay."""
        f, stone = self.fx, mix(self.style.stone, CANVAS, .35)
        for low, high in ((-420, -148), (148, 420)):
            ys = [low+i*5 for i in range(int((high-low)/5)+1)]
            foot = [(self.harbor_shore(y)+2+2*sin(y*.31), y) for y in ys]
            lip = [(x+13+4*sin(y*.05)+f.uniform(-1.6, 1.6), y) for x, y in foot]
            self.lift(foot+lip[::-1], 6)
            for a, b, c, d in zip(foot, foot[1:], lip[1:], lip):
                tone = lit(stone, .15*self.facing(*c, *a)+f.uniform(-.12, .10))
                self.poly([a, b, c, d], tone)
                self.line([(a[0]+(d[0]-a[0])*f.uniform(0, .3), a[1]), (a[0]+(d[0]-a[0])*f.uniform(.6, 1), a[1])], mix(tone, INK, .45), .36)
            self.line(foot, INK, .8)
            self.line(lip, INK, .8)
