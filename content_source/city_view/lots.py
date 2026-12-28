"""Finds every city a plot for each building it can raise.

Works on rasters laid along the streets: one pixel is one pace, the sheet's center stays put and the town's
lean is taken out, so plots and blocks are both upright. Plots snap to a shared lattice and prefer positions a
sister city already uses, which lets the window draw many cities with one set of widgets.
"""
from dataclasses import dataclass
from math import cos, sin

import cv2
import numpy as np

from works import BY_KEY, LABELS, turned

WIDE, HIGH = 1200, 780
MIDDLE = np.array((WIDE/2, HIGH/2))
STEP = 24
PX = 1200/960                   # window pixels to paces
COVE_SIGNS = {"cove_left": (8, -46), "cove_right": (-8, -46)}      # over the water, beside the piers


@dataclass(frozen=True)
class Lot:
    key: str                    # cutout to draw, may be a mirrored twin of the work
    center: tuple               # on the sheet


def plate_size(work):
    width, height = LABELS[work]
    return width*PX, height*PX


class Survey:
    """The ground of one town, or of two towns that must share their plots."""
    def __init__(self, drawings, monuments):
        self.drawings = drawings
        first = self.first = drawings[0]
        self.edge = self.outer = None
        a = first.style.angle
        self.lean = np.array(((cos(a), -sin(a)), (sin(a), cos(a))))
        town, land = np.full((HIGH, WIDE), 255, np.uint8), np.full((HIGH, WIDE), 255, np.uint8)
        streets, alleys = np.zeros((HIGH, WIDE), np.uint8), np.zeros((HIGH, WIDE), np.uint8)
        for drawing in drawings:
            wall = self.trace(drawing.wall)
            level = self.trace(getattr(drawing, "valley", None) or drawing.wall)     # nothing great goes up on a cliff
            shape = np.zeros((HIGH, WIDE), np.uint8)
            cv2.fillPoly(shape, [level], 255)
            cv2.polylines(shape, [level], True, 0, 25)
            town &= shape
            keep_out = np.zeros((HIGH, WIDE), np.uint8)
            cv2.fillPoly(keep_out, [wall], 255)
            cv2.polylines(keep_out, [wall], True, 255, 40)
            cv2.polylines(keep_out, [self.trace(drawing.approach())], False, 255, 26)
            land &= 255-keep_out
            for width, path in drawing.road_curves():
                cv2.polylines(streets if width > 11 else alleys, [self.trace(path)], False, 255, max(1, round(width)+2))
            if drawing.style.landscape == "canals":
                cv2.polylines(streets, [self.trace([(-301, -410), (-301, 273)])], False, 255, 28)
            plan = drawing.outline
            if plan:
                for spot, w, h in ((plan.castra and plan.castra[:2], 100, 92), (plan.citadel, 74, 66), (plan.dome, 74, 66)):
                    if spot:
                        self.block(town, (*self.along(spot), w, h))
                if plan.inner_wall:
                    cv2.polylines(town, [self.trace(plan.inner_wall)], False, 0, 14)
        cells = np.array([[all(q.dry(x-WIDE/2 if first.style.mirror > 0 else WIDE/2-x, y-HIGH/2, 8) for q in drawings)
                           for x in range(5, WIDE, 10)] for y in range(5, HIGH, 10)], np.uint8)*255
        land &= cv2.resize(cells, (WIDE, HIGH), interpolation=cv2.INTER_NEAREST)
        self.town, self.land, self.streets, self.alleys = town, land, streets, alleys
        self.clear_sheet()
        for box in monuments:
            self.block(self.taken, box, 255, 3)
        self.edge = cv2.distanceTransform(town, cv2.DIST_L2, 3)
        self.outer = cv2.distanceTransform(255-cv2.max(town, cv2.dilate(town, np.ones((25, 25), np.uint8))), cv2.DIST_L2, 3)

    def clear_sheet(self):
        """Margins of the sheet, and the compass and scale printed on it."""
        self.margin = np.full((HIGH, WIDE), 255, np.uint8)
        cv2.fillPoly(self.margin, [np.array([self.straighten(p) for p in ((7, 7), (WIDE-7, 7), (WIDE-7, HIGH-7), (7, HIGH-7))],
                                            np.float32).round().astype(np.int32)], 0)
        self.taken = np.zeros((HIGH, WIDE), np.uint8)       # plots and monuments
        self.signs = self.margin.copy()                     # labels
        cx, cy = self.straighten((1095, 84))
        cv2.circle(self.signs, (round(cx), round(cy)), 50, 255, -1)
        cv2.circle(self.land, (round(cx), round(cy)), 52, 0, -1)
        scale = (*self.straighten((1112, 748)), 196, 92)
        self.block(self.signs, scale, 255)
        self.block(self.land, scale, 0)
        self.land[self.margin > 0] = 0

    # The town's own directions: straighten() takes a sheet point, along() a plan point, on_sheet() goes back.
    def straighten(self, point):
        return tuple((np.array(point)-MIDDLE)@self.lean+MIDDLE)

    def along(self, point):
        return WIDE/2+point[0]*self.first.style.mirror, HIGH/2+point[1]

    def on_sheet(self, point):
        return tuple(round(float(v), 1) for v in self.lean@(np.array(point)-MIDDLE)+MIDDLE)

    def trace(self, path):
        return np.array([self.along(p) for p in path], np.float32).round().astype(np.int32)

    def label_box(self, x, y, w, h):
        """A level label as seen from the leaning town."""
        return x, y, w, h+w*abs(self.lean[0, 1])*.8

    @staticmethod
    def block(mask, box, value=0, grow=0):
        x, y, w, h = box
        cv2.rectangle(mask, (round(x-w/2-grow), round(y-h/2-grow)), (round(x+w/2+grow), round(y+h/2+grow)), value, -1)

    @staticmethod
    def totals(mask, w, h, dx=0, dy=0):
        """Covered area of a w x h window centered dx, dy away from every pace."""
        area = cv2.boxFilter((mask > 0).astype(np.float32), -1, (max(1, round(w)), max(1, round(h))), normalize=False,
                             borderType=cv2.BORDER_CONSTANT)
        if dx or dy:
            area = cv2.warpAffine(area, np.float32([[1, 0, -round(dx)], [0, 1, -round(dy)]]), (WIDE, HIGH), borderValue=1e6)
        return area

    def place(self, work, key, wish, reuse, inside=True):
        """Seat a plot on the wide lattice if it can be, then on finer ones, then across a street."""
        for step, crossing in ((STEP, 0), (STEP//2, 0), (STEP//2, 1), (STEP//4, 1), (STEP//2, 2), (STEP//4, 3)):
            lot = self.seat(work, key, wish, reuse, inside, step, crossing)
            if lot:
                return lot
        return None

    def seat(self, work, key, wish, reuse, inside, step, crossing):
        """crossing 0: touch no street. 1: a lane may end at the plot. 2: so may an avenue. 3: anything goes."""
        w, h = BY_KEY[key].lot
        lw, lh = plate_size(work)
        lh += lw*abs(self.lean[0, 1])*.8
        ground = self.town if inside else self.land
        clear = self.totals(ground, w, h) >= w*h*.985
        clear &= self.totals(self.taken, w+8, h+8) < 1
        lanes = np.zeros((HIGH, WIDE), np.float32)
        if inside and crossing < 3:
            ways = cv2.max(self.streets, self.alleys)
            if crossing == 0:
                clear &= self.totals(ways, w+1, h+1) < 1
            else:
                if crossing == 1:
                    clear &= self.totals(self.streets, w+1, h+1) < 1
                # A street may run into the plot head on, but never along its edge.
                for dx, dy, across, down in ((-w/2, 0, 4, h), (w/2, 0, 4, h), (0, -h/2, w, 4), (0, h/2, w, 4)):
                    clear &= self.totals(ways, across, down, dx, dy) < across*down*.42
                lanes = self.totals(ways, w, h)*.03
        rise = turned((w, h))[1]/2+lh/2-3
        clear &= self.totals(self.signs, lw+6, lh+4, 0, -rise) < 1
        # Labels would rather not lie across a neighbor, whichever of the two came first.
        cover = self.totals(self.taken, lw, lh-4, 0, -rise)+self.totals(self.signs, w, h)*(8 if work in ("colossus", "column", "rider") else 1)
        ys, xs = np.mgrid[step:HIGH:step, step:WIDE:step]
        ys, xs = ys.ravel(), xs.ravel()
        good = clear[ys, xs]
        ys, xs = ys[good], xs[good]
        if not len(xs):
            return None
        score = wish(xs.astype(np.float32), ys.astype(np.float32)) + cover[ys, xs]*.10 + lanes[ys, xs]
        score = score - np.array([reuse.get((x, y), 0) for x, y in zip(xs.tolist(), ys.tolist())])
        best = int(np.argmin(score))
        return self.claim(work, key, (int(xs[best]), int(ys[best])))

    def claim(self, work, key, center, sign=None):
        """Mark a plot and its label as used, and remember the lattice point for sister cities."""
        w, h = BY_KEY[key].lot
        lw, lh = plate_size(work)
        x, y = center
        self.block(self.taken, (x, y, w, h), 255, 1)
        sx, sy, reach = sign or (x, y, turned((w, h))[1]/2)
        self.block(self.signs, self.label_box(sx, sy-(reach+lh/2-3), lw, lh), 255, 1)
        self.settled = getattr(self, "settled", {})
        self.settled[work] = (sx, sy) if sign else (x, y)
        return Lot(key, self.on_sheet(center))

    def aqueduct(self, reuse):
        """A straight run from the hills to a water castle just inside the wall."""
        blocked = cv2.dilate(255-self.land, np.ones((17, 17), np.uint8))
        blocked[cv2.dilate(self.margin, np.ones((41, 41), np.uint8)) > 0] = 0
        far = cv2.erode(blocked, np.ones((25, 25), np.uint8))      # close to the shore will do when nothing else fits
        walls = np.zeros((HIGH, WIDE), np.uint8)
        for drawing in self.drawings:
            cv2.fillPoly(walls, [self.trace(drawing.wall)], 255)
        near = cv2.dilate(walls, np.ones((47, 47), np.uint8)) > 0
        ways = cv2.max(self.streets, self.alleys)
        options, easy = [], False

        def consider(key, tip, run, reach, base):
            x, y = tip
            if not (30 < x < WIDE-30 and 40 < y < HIGH-30) or self.town[y-12:y+12, x-12:x+12].min(initial=255) == 0:
                return
            if self.taken[y-15:y+15, x-15:x+15].any() or not easy and ways[y-9:y+9, x-9:x+9].any():
                return
            lw, lh = plate_size("aqueduct")
            sx, sy, sw, sh = (int(v) for v in self.label_box(x, y-(13+lh/2-3), lw, lh))
            if sy-sh//2 < 0 or self.signs[sy-sh//2:sy+sh//2, max(0, sx-sw//2):sx+sw//2].any():
                return
            strip = run & (walls == 0)
            if (strip & ((far if easy else blocked) > 0) & ~near).any() or (strip & (self.taken > 0)).any():
                return
            options.append((base+reach*.06-reuse.get((x, y), 0), key, tip))

        paper = self.margin == 0
        for step, easy in ((STEP, False), (STEP//2, False), (STEP//4, False), (STEP//4, True)):
            if options:
                break
            for y in range(144, HIGH-60, step):
                row, sheet = np.flatnonzero(walls[y]), np.flatnonzero(paper[y])
                if not len(row) or not len(sheet):
                    continue
                for key, edge, side, start in (("aqueduct_left", row[0], 1, sheet[0]), ("aqueduct_right", row[-1], -1, sheet[-1])):
                    reach = abs(edge-start)+7
                    tip = (int(edge+side*30)//step*step+(step if side > 0 else 0), y)
                    run = np.zeros((HIGH, WIDE), bool)
                    run[y-9:y+9, (slice(None, edge) if side > 0 else slice(edge, None))] = True
                    if (20 if easy else 70) < reach < 286-step:
                        consider(key, tip, run, reach, abs(y-390)*.10)
            for x in range(156, WIDE-200, step):
                column, sheet = np.flatnonzero(walls[:, x]), np.flatnonzero(paper[:, x])
                if not len(column) or not len(sheet):
                    continue
                for key, edge, side, start, base in (("aqueduct_up", column[-1], -1, sheet[-1], 45),
                                                     ("aqueduct_down", column[0], 1, sheet[0], 30)):
                    reach = abs(edge-start)+7
                    tip = (x, int(edge+side*30)//step*step+(step if side > 0 else 0))
                    run = np.zeros((HIGH, WIDE), bool)
                    run[(slice(edge, None) if side < 0 else slice(None, edge)), x-9:x+9] = True
                    if (20 if easy else 50) < reach < 206-step:
                        consider(key, tip, run, reach, base)
        if not options:
            return None
        _, key, (x, y) = min(options)
        w, h = BY_KEY[key].lot
        center = {"aqueduct_left": (x+13-w/2, y), "aqueduct_right": (x-13+w/2, y), "aqueduct_up": (x, y-13+h/2),
                  "aqueduct_down": (x, y+13-h/2)}[key]
        return self.claim("aqueduct", key, center, (x, y, 13))

    def cove(self, reuse):
        """Water let in from the left or right edge of the sheet, clear of the road, the town and the hills' streams."""
        w, h = BY_KEY["cove_left"].lot
        dry = self.totals(((self.land == 0) & (self.margin == 0)).astype(np.uint8), w, h-14)
        used = self.totals(self.taken, w, h-14)
        gate, best = self.straighten(self.first.point(*self.first.sites["gate"][:2]))[0], None
        lw, lh = plate_size("port")
        for key, x in (("cove_left", 74), ("cove_right", WIDE-74)):
            for y in range(110, HIGH-100, 12):
                cx, cy = (round(v) for v in self.straighten((x, y)))
                dx, dy = COVE_SIGNS[key]
                sx, sy = cx+dx, cy+dy-(13+lh/2-3)
                sign = self.signs[max(0, int(sy-lh)):int(sy+lh), int(max(0, sx-lw/2)):int(sx+lw/2)]
                if dry[cy, cx] > 900 or used[cy, cx] > 0 or sign.any():
                    continue
                away = 0 if (gate < WIDE/2) == (key == "cove_left") else 18
                score = dry[cy, cx]*.03+away+abs(y-HIGH/2)*.04-reuse.get((cx, cy), 0)
                if best is None or score < best[0]:
                    best = score, key, (cx, cy)
        if best is None:
            return None
        _, key, (cx, cy) = best
        dx, dy = COVE_SIGNS[key]
        lot = self.claim("port", key, (cx, cy), (cx+dx, cy+dy, 13))
        self.settled["port"] = (cx, cy)
        return lot

    def astride(self, work, key, wish, reuse, reach=None):
        """A place on the main street, or the road outside the gate, for something that leaves the way open."""
        w, h = BY_KEY[key].lot
        lw, lh = plate_size(work)
        lh += lw*abs(self.lean[0, 1])*.8
        others = np.zeros((HIGH, WIDE), np.uint8)
        for drawing in self.drawings:
            for width, path in drawing.road_curves()[1:]:
                cv2.polylines(others, [self.trace(path)], False, 255, max(1, round(width)+2))
            if drawing.style.landscape == "canals":
                cv2.polylines(others, [self.trace([(-301, -410), (-301, 273)])], False, 255, 28)
        ground = self.land if reach else self.town
        lines = [self.trace(drawing.approach() if reach else drawing.road_curves()[0][1]) for drawing in self.drawings]
        gx, best = self.along(self.first.sites["gate"][:2])[0], None
        across = np.arange(-w/2, w/2+1, 4)
        rise = turned((w, h))[1]/2+lh/2-3
        for x in (reach if reach else range(round(w/2)+16, WIDE-round(w/2)-16, 6)):
            x = round(gx+(x if gx < WIDE/2 else -x)) if reach else x
            tracks = [np.interp(x+across, *(line[np.argsort(line[:, 0])].T)) for line in lines]
            y = round(float(np.mean(tracks)))
            if max(np.ptp(track) for track in tracks) > 5 or max(abs(track.mean()-y) for track in tracks) > 2.5:
                continue
            def share(mask, by, tall, wide=w):
                return mask[round(by-tall/2):round(by+tall/2), max(0, round(x-wide/2)):round(x+wide/2)]
            if share(self.taken, y, h+4).any() or share(self.signs, y, h*.7).any():
                continue
            sides = [share(ground, y+side*(h/2-4), 8) for side in (-1, 1)]
            if reach:                                   # the wall's margin is no bar to guards at the gate
                sides = [share(self.margin, y+side*(h/2-4), 8) == 0 for side in (-1, 1)]
                if not self.first.dry(*self.first.unturn(*self.on_sheet((x, y))), w/2+4):
                    continue
            if any((side == 0).any() for side in sides) or any(share(others, y+side*(h/2-4), 8).any() for side in (-1, 1)):
                continue
            if share(self.signs, y-rise, lh+4, lw+6).any():
                continue
            score = wish(x, y)-reuse.get((x, y), 0)
            if best is None or score < best[0]:
                best = score, (x, y)
        if best is None:
            return None
        lot = self.claim(work, key, best[1])
        if work == "arch":                              # no neighbor hangs its label across the arch
            self.block(self.signs, (*best[1], w+10, h), 255)
        return lot

    def shipyard(self):
        """On piles over the sea or the river, with its back to the bank."""
        d = self.first
        shore = d.harbor_shore if d.harbor() else d.river_bank
        back = 25 if d.harbor() else 12
        key = "shipyard_left" if d.style.mirror > 0 else "shipyard_right"
        w, h = BY_KEY[key].lot
        lw, lh = plate_size("port")
        for side in (d.yard_side, -d.yard_side):
            for ly in (172, 184, 160, 196, 208, 148):
                x, y = (round(v/STEP*2)*STEP//2 for v in self.along((shore(side*ly)-back, side*ly)))
                def box(mask, bw, bh, by):
                    return mask[max(0, int(by-bh/2)):max(0, int(by+bh/2)), max(0, int(x-bw/2)):int(x+bw/2)]
                if (y > h/2+lh+8 and not box(self.taken, w+6, h+6, y).any() and not box(self.town, w, h, y).any()
                        and not box(self.margin, w, h, y).any()
                        and not box(self.signs, lw, lh+4, y-h/2-lh/2-3).any()):
                    return self.claim("port", key, (x, y))
        return None


def plan_lots(drawings, monuments, cards, reuse):
    """Return {work: Lot} and the lattice point of each. `reuse` maps work to {lattice point: bonus}."""
    for drawing in drawings:
        drawing.grow()
    first = drawings[0]
    survey = Survey(drawings, [])
    for x, y, w, h in monuments:
        survey.block(survey.taken, (*survey.along((x, y)), w, h), 255, 3)
    lots = {}
    sites = {key: survey.along(site[:2]) for key, site in first.sites.items()}
    gx, gy = sites["gate"]

    def beside(name, pull):
        x, y = sites[name]
        return lambda xs, ys: np.hypot(xs-x, (ys-y)*1.15)*pull

    def edge(pull, away=0):
        return lambda xs, ys: survey.edge[ys.astype(int), xs.astype(int)]*pull - np.hypot(xs-gx, ys-gy)*away

    def outside(near, pull=.10):
        return lambda xs, ys: survey.outer[ys.astype(int), xs.astype(int)]*.45 + np.hypot(xs-gx, ys-gy)*(pull if near else -pull)

    def put(work, key, wish, inside=True):
        lot = survey.place(work, key, wish, reuse.get(work, {}), inside)
        if lot:
            lots[work] = lot

    survey.block(survey.taken, (gx, gy, 52, 66), 255)
    for x, y, w, h in cards:
        survey.block(survey.signs, survey.label_box(*survey.straighten((x, y)), w, h), 255, 4)
    lot = survey.shipyard() if first.harbor() or first.style.landscape == "river" else None
    lot = lot or survey.cove(reuse.get("port", {}))
    if lot:
        lots["port"] = lot
    def on_road(work, key, wish, reach=None):
        lot = survey.astride(work, key, wish, reuse.get(work, {}), reach)
        if lot:
            lots[work] = lot

    # A metropolis puts its arch and statues on the main street. They leave gaps no bigger than a courtyard before that.
    on_road("arch", "arch", lambda x, y: abs(abs(x-gx)-104)*.5)
    on_road("avenue_1", "avenue", lambda x, y: abs(abs(x-gx)-250)*.12)
    on_road("avenue_2", "avenue", lambda x, y: abs(abs(x-gx)-450)*.12)
    on_road("guardians", "guardians", lambda x, y: abs(x-gx), range(-64, -39, 4))
    put("earthworks", "earthworks", lambda xs, ys: np.hypot(np.abs(xs-gx)-66, (ys-gy)*1.2)*.8+(np.abs(xs-WIDE/2) < abs(gx-WIDE/2))*200, False)
    # The arena and palace are hardest to seat, then the places people visit, then everything else.
    put("arena", "arena", beside("arena", .30))
    put("market", "market", beside("market", .34))
    put("academy", "academy", beside("academy", .22))
    put("library", "library", beside("library", .22))
    put("palace", "palace", beside("market", .20))
    lot = survey.aqueduct(reuse.get("aqueduct", {}))
    if lot:
        lots["aqueduct"] = lot
    for work, wish in (("guild", beside("guild", .20)), ("tavern", beside("tavern", .22)), ("folk", beside("folk", .20)),
                       ("tower", beside("tower", .20)), ("forum", beside("market", .30)), ("theater", beside("arena", .14)),
                       ("fortress", edge(.8, .06)), ("temple", beside("market", .18)), ("camp", edge(.5)),
                       ("school", beside("academy", .16)), ("foundry", edge(.45)), ("granary", edge(.2)),
                       ("tribunal", beside("market", .20)), ("baths", beside("tavern", .10)),
                       ("treasury", beside("market", .22)), ("mill", edge(.3))):
        put(work, work, wish)
    if "port" not in lots:
        put("port", "basin", outside(True), False)
    put("suburb_1", "suburb_1", outside(True, .24), False)
    put("slum", "slum", outside(True), False)
    put("suburb_2", "suburb_2", outside(True, .04), False)
    put("suburb_3", "suburb_1", outside(False, .06), False)
    put("shrine", "shrine", outside(False, .05), False)
    # Whatever room is left goes to monuments, the grandest first.
    for work, wish in (("colossus", beside("market", .22)), ("column", beside("gate", .12)), ("fountain", beside("market", .20)),
                       ("gardens", beside("academy", .16)), ("obelisks", beside("arena", .16)), ("rider", beside("market", .14))):
        put(work, work, wish)
    return lots, survey.settled


class Hamlet(Survey):
    """Open land around a village, where country buildings go up."""
    def __init__(self, drawing):
        self.first, self.drawings = drawing, [drawing]
        a = drawing.style.angle
        self.lean = np.array(((cos(a), -sin(a)), (sin(a), cos(a))))
        village = drawing.profile
        land = np.full((HIGH, WIDE), 255, np.uint8)
        cv2.polylines(land, [self.trace(drawing.approach())], False, 0, 26)
        hx, hy = self.along(village.hut)
        gx, gy = self.along(drawing.sites["gate"][:2])
        for x, y, w, h in ((hx, hy, 100, 92), (gx, gy, 90, 80), *((*self.along(home[:2]), 46, 42) for home in village.homes),
                           *((*self.along(spot), 92, 62) for spot in village.gardens)):
            self.block(land, (x, y, w, h))
        self.town, self.land = np.zeros_like(land), land
        self.streets = self.alleys = np.zeros_like(land)
        self.clear_sheet()
        for work, x, y in (("folk", hx, hy), ("gate", gx, gy)):
            self.block(self.signs, self.label_box(x, y-52, *plate_size(work)), 255)


def plan_village(drawing):
    survey = Hamlet(drawing)
    lots = {"port": survey.cove({})}
    for work, key, x, y in (("farms", "farms", -170, 150), ("estate", "estate", 210, 150), ("mine", "mine", 260, -190),
                            ("barracks", "barracks", -190, -150), ("hillfort", "hillfort", 0, -190),
                            ("legation", "legation", 40, 120),
                            ("fortress", "fortress", 330, 0), ("earthworks", "earthworks", -300, 96),
                            ("shrine", "shrine", 330, 230)):
        cx, cy = survey.along((x, y))
        lots[work] = survey.place(work, key, lambda xs, ys, cx=cx, cy=cy: np.hypot(xs-cx, ys-cy), {}, False)
    return lots
