"""Builds the town: rows of houses along every street, square to it and never standing in it.

Everything is tested on a raster in plan coordinates, three pixels to a pace, so a house goes up only where
its whole footprint is clear of roads, walls, monuments, reserved plots and its neighbors.
"""
from bisect import bisect_right
from math import atan2, cos, hypot, pi, sin
from random import Random

import cv2
import numpy as np

from atlas_plots import inside
from folk_roofs import FOLK_ROOFS

SCALE = 3
LEFT, TOP, WIDE, HIGH = 640, 430, 1280, 860
SQUARE_ROOFS = ("round", "cap", "leaf", "nurago", "hearth", "hull", "saddle")


def footprint(x, y, w, h, angle):
    c, s = cos(angle), sin(angle)
    return [(x+u*w/2*c-v*h/2*s, y+u*w/2*s+v*h/2*c) for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1))]


class Street:
    """A road as one continuous line, so rows can run around its bends."""
    def __init__(self, width, path):
        self.width = width
        self.points = [p for i, p in enumerate(path) if not i or p != path[i-1]]
        self.marks = [0]
        for a, b in zip(self.points, self.points[1:]):
            self.marks.append(self.marks[-1]+hypot(b[0]-a[0], b[1]-a[1]))
        self.length = self.marks[-1]

    def at(self, s):
        i = min(max(bisect_right(self.marks, s)-1, 0), len(self.points)-2)
        a, b = self.points[i], self.points[i+1]
        t = (s-self.marks[i])/(self.marks[i+1]-self.marks[i])
        return a[0]+(b[0]-a[0])*t, a[1]+(b[1]-a[1])*t

    def facing(self, s, reach=4):
        """Direction of travel, averaged over a short stretch."""
        a, b = self.at(max(0, s-reach)), self.at(min(self.length, s+reach))
        return atan2(b[1]-a[1], b[0]-a[0])


class Town:
    def __init__(self, drawing, plots, roads, walls, *, outskirts=False):
        self.drawing, self.plots = drawing, plots
        self.outskirts = outskirts
        self.rng = Random(sum(map(ord, drawing.style.key))*7+len(roads))
        self.streets = [Street(w, path) for w, path in roads if len(path) > 1 and hypot(
            path[0][0]-path[-1][0], path[0][1]-path[-1][1])+len(path) > 4]
        taken = np.full((HIGH*SCALE, WIDE*SCALE), 255, np.uint8)
        for plot in plots:
            cv2.fillPoly(taken, [self.raster(plot.edge)], 0)
        ways = np.zeros_like(taken)
        for width, path in roads:
            cv2.polylines(ways, [self.raster(path)], False, 255, round((width+2.2)*SCALE))
        for corners in drawing.lot_shapes:              # streets stop where a great building may rise
            cv2.fillPoly(ways, [self.raster(corners)], 0)
            cv2.polylines(ways, [self.raster(corners)], True, 255, 5)
        for x, y, w, h in drawing.road_boxes:
            cv2.fillPoly(ways, [self.raster(footprint(x, y, w, h, 0))], 255)
        taken = cv2.max(taken, ways)
        for path in walls:
            if len(path) > 1:
                cv2.polylines(taken, [self.raster(path)], False, 255, 15*SCALE)
        for x, y, r in drawing.fixtures:
            cv2.circle(taken, tuple(int(v) for v in self.raster([(x, y)])[0]), round((r+1)*SCALE), 255, -1)
        self.taken, self.ways = taken, ways
        self.stamp = np.zeros((160*SCALE, 160*SCALE), np.uint8)

    @staticmethod
    def raster(points):
        return np.array([((x+LEFT)*SCALE, (y+TOP)*SCALE) for x, y in points], np.float32).round().astype(np.int32)

    def claim(self, *shapes):
        """Take the ground under every shape, or none of it."""
        if self.outskirts and any(self.drawing.inside(x, y) or not self.drawing.dry(x, y, 1)
                                  for shape in shapes for x, y in shape):
            return False
        shapes = [self.raster(shape) for shape in shapes]
        every = np.concatenate(shapes)
        (x0, y0), (x1, y1) = every.min(0), every.max(0)+1
        if x0 < 0 or y0 < 0 or x1 > WIDE*SCALE or y1 > HIGH*SCALE:
            return False
        window = self.taken[y0:y1, x0:x1]
        stamp = np.zeros_like(window)
        for shape in shapes:
            cv2.fillConvexPoly(stamp, shape-(x0, y0), 255)
        if cv2.countNonZero(cv2.bitwise_and(window, stamp)):
            return False
        window |= stamp
        return True

    def quarter(self, x, y):
        return next((plot for plot in self.plots if inside(x, y, plot.edge)), None)

    def raise_house(self, x, y, long, deep, angle, plot):
        """One building whose far side, away from its street, may carry a wing and a cluttered yard."""
        d, f = self.drawing, self.rng
        if d.near_site(x, y, 5):
            return False
        def back(u, v):
            return x+u*cos(angle)-v*sin(angle), y+u*sin(angle)+v*cos(angle)
        roof = f.choice(("flat", "gable", "gable")) if plot.spacing < 12 and d.style.roof not in FOLK_ROOFS else None
        color = f.choice(plot.palette)
        square = d.style.roof not in SQUARE_ROOFS
        if square and long > 11 and f.random() < .30:
            wing, side = long*.38, f.choice((-1, 1))*long*.29
            wx, wy = back(side, deep*.62)
            if self.claim(footprint(x, y, long, deep, angle), footprint(wx, wy, wing, deep, angle)):
                d.house(wx, wy, deep, wing, angle+pi/2, color, roof)
                d.house(x, y, long, deep, angle, color, roof)
                return True
        if not self.claim(footprint(x, y, long, deep, angle)):
            return False
        d.house(x, y, long, deep, angle, color, roof)
        if f.random() < .4:
            spot = back(f.uniform(-.4, .4)*long, deep*.5+1.8)
            if self.claim(footprint(*spot, 2.4, 2.4, angle)):
                d.crates(*spot, f.choice((1, 2)), .5)
        return True

    def rows(self):
        order = sorted(self.streets, key=lambda street: -street.width)
        for row in range(4):
            for street in order:
                for side in (-1, 1):
                    self.row(street, side, row)

    def row(self, street, side, row):
        f, d = self.rng, self.drawing
        gable_end = d.style.plan == "lanes"
        s = f.uniform(1, 6)
        while s < street.length-3:
            angle = street.facing(s)
            nx, ny = -sin(angle)*side, cos(angle)*side
            x, y = street.at(s)
            near = street.width/2+1.3
            plot = self.quarter(x+nx*(near+5), y+ny*(near+5))
            if plot is None:
                s += 5
                continue
            pitch = plot.spacing*1.02
            offset = near+row*pitch
            if offset > plot.max_frontage+8:
                return
            long = f.uniform(*plot.roof_size)*1.24
            deep = min(long*f.uniform(.60, .86)*1.08, pitch*.93)
            along, away = (deep, long) if gable_end else (long, deep)
            if gable_end:
                away = min(away, pitch*1.05)
            middle = s+along/2
            if middle > street.length:
                return
            angle = street.facing(middle, along/2)
            nx, ny = -sin(angle)*side, cos(angle)*side
            x, y = street.at(middle)
            reach = offset+away/2+f.uniform(0, .7)
            x, y = x+nx*reach, y+ny*reach
            if side < 0:
                angle += pi                             # the yard is always behind
            angle += f.uniform(-.03, .03)*(2 if plot.loose else 1)
            if f.random() < .055 and plot.spacing > 12:
                r = f.uniform(3, 5.2)
                if self.claim(footprint(x, y, r*1.7, r*1.7, 0)) and not d.near_site(x, y, 4):
                    d.plant(x, y, r)
                s += r*2
                continue
            if gable_end:
                done = self.raise_house(x, y, away, along, angle+pi/2, plot)
            else:
                done = self.raise_house(x, y, along, away, angle, plot)
            s += along+(f.uniform(.2, 1.2) if f.random() > .08 else f.uniform(4, 6)) if done else 2.4

    def corners(self):
        """Sheds, gardens and trees in what is left behind the rows."""
        f, d = self.rng, self.drawing
        stretches = [(street.at(s), street.facing(s)) for street in self.streets
                     for s in np.arange(4, street.length, 9)]
        spots = np.array([p for p, _ in stretches])
        for _ in range(4200):
            x, y = f.uniform(-430, 360), f.uniform(-290, 290)
            if self.taken[int((y+TOP)*SCALE), int((x+LEFT)*SCALE)]:
                continue
            plot = self.quarter(x, y)
            if plot is None or d.near_site(x, y, 5):
                continue
            if f.random() < .22:
                r = f.uniform(2.6, 5.4)
                if self.claim(footprint(x, y, r*1.7, r*1.7, 0)):
                    d.plant(x, y, r)
                continue
            angle = stretches[int(np.argmin(np.hypot(spots[:, 0]-x, spots[:, 1]-y)))][1]+f.choice((0, pi/2))
            size = f.uniform(.62, 1)*plot.roof_size[f.randrange(2)]
            deep = size*f.uniform(.6, .85)
            if self.claim(footprint(x, y, size, deep, angle)):
                d.house(x, y, size, deep, angle, f.choice(plot.palette), "flat" if plot.spacing < 12 and d.style.roof not in FOLK_ROOFS else None)


def build_town(drawing, plots, roads, walls, *, outskirts=False):
    town = Town(drawing, plots, roads, walls, outskirts=outskirts)
    boxes, drawing.lot_boxes = drawing.lot_boxes, []    # rows may cross a plot, but only wholly inside or out
    town.rows()
    town.corners()
    drawing.lot_boxes = boxes
    return town
