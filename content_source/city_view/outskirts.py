"""Outer quarters surveyed against individual capital maps, in atlas paces."""

from dataclasses import dataclass
from functools import cache
import json
from math import atan2, cos, dist, hypot, sin
from pathlib import Path

from atlas_plots import Plot, inside, softened
from frontage import Street, build_town
from works import BY_KEY


@dataclass(frozen=True)
class Quarter:
    edge: tuple
    streets: tuple
    scenery_clearance: tuple
    open_ground: tuple = ()
    spacing: float = 11.6
    market: tuple | None = None


QUARTERS = {
    # The market road out of Bharamunta, with orchards making way for rows of shops.
    "bharamunta": Quarter(
        ((86, 309), (110, 245), (204, 222), (268, 235), (269, 280), (236, 333),
         (234, 388), (231, 438), (257, 493), (202, 504), (167, 483), (88, 459), (68, 381)),
        ((10, ((200, 404), (202, 366), (212, 331), (231, 304), (242, 269), (231, 244))),
         (8, ((102, 409), (119, 356), (148, 312), (160, 267), (194, 245))),
         (7, ((119, 357), (165, 351), (205, 352))),
         (7, ((145, 315), (185, 313), (225, 314))),
         (7, ((160, 269), (199, 269), (241, 272))),
         (8, ((107, 418), (120, 447), (161, 453), (201, 446), (222, 414))),
         (6, ((198, 449), (220, 474), (238, 481)))),
        ((151, 293, 52), (211, 273, 52), (163, 348, 51), (143, 415, 53), (207, 451, 48)),
    ),
    # Djeba sits between the floodplain and the wall. The bridge feeds these narrow lanes.
    "djeba": Quarter(
        ((133, 236), (174, 208), (223, 219), (233, 265), (229, 421),
         (204, 428), (188, 455), (189, 545), (217, 590), (185, 607), (147, 571),
         (144, 481), (124, 425), (126, 351)),
        ((10, ((219, 392), (216, 358), (216, 316), (210, 280), (198, 238))),
         (8, ((164, 401), (154, 369), (146, 323), (149, 281), (163, 237))),
         (7, ((148, 303), (175, 304), (214, 300))),
         (7, ((154, 258), (176, 257), (204, 260))),
         (9, ((165, 401), (175, 435), (182, 489), (183, 539), (186, 573))),
         (6, ((175, 435), (192, 418), (215, 403)))),
        ((180, 250, 42), (180, 305, 43), (195, 365, 35), (157, 421, 29), (169, 504, 22)),
        ((216, 456, 68, 64),),
    ),
    # Yadjar's caravan road branches toward the wall and a chain of enclosed yards.
    "yadjar": Quarter(
        ((965, 302), (969, 257), (1012, 222), (1089, 229), (1120, 268),
         (1123, 353), (1116, 441), (1083, 496), (1033, 536),
         (955, 566), (929, 546), (953, 474), (961, 407)),
        ((11, ((1016, 355), (1018, 398), (1007, 448), (984, 492), (950, 543))),
         (8, ((1093, 357), (1095, 396), (1074, 438), (1048, 481), (1021, 510), (962, 540))),
         (7, ((1010, 432), (1041, 432), (1076, 431))),
         (7, ((985, 491), (1018, 487), (1044, 484))),
         (9, ((1104, 355), (1090, 319), (1079, 282), (1045, 262), (1010, 265), (985, 283)))),
        ((1025, 263, 54), (1078, 302, 49), (1040, 404, 65), (1032, 471, 62), (978, 520, 46)),
    ),
}


@cache
def scene_grounds():
    return json.loads(Path(__file__).with_name("grounds.json").read_text(encoding="utf-8"))


def ground_to_keep(drawing):
    """Keep existing building lots, siege positions, and festival spaces free."""
    keep = []
    for key, lot in drawing.lots.items():
        kind = BY_KEY[lot.key]
        if key == "port" and not (drawing.harbor() or drawing.riverside()):
            continue
        if kind.where != "city":
            keep.append((*lot.center, *kind.lot))
    for key, (x, y) in scene_grounds().get(drawing.style.key, {}).items():
        if key.startswith(("meadow_", "green_", "common_")):
            keep.append((x, y, 116, 84))
        elif key.startswith("battery_"):
            keep.append((x, y, 68, 68))
    if drawing.style.key == "sum_khaya":
        keep.append((*drawing.point(153, -306), 138, 68))
    return tuple(keep)


def continuous_runs(points, clear, *, circular=False):
    """Split a candidate lane wherever it runs out of usable ground."""
    tests = [clear(*point) for point in points]
    if circular and tests and all(tests):
        return [points]
    if circular and True in tests:
        seam = tests.index(False) + 1
        points, tests = points[seam:] + points[:seam], tests[seam:] + tests[:seam]
    runs, run = [], []
    for point, allowed in zip(points, tests):
        if allowed and run and not clear(*between(run[-1], point, .5)):
            runs.append(run)
            run = []
        if allowed:
            run.append(point)
        elif run:
            runs.append(run)
            run = []
    if run:
        runs.append(run)
    return runs


def between(a, b, t):
    return tuple(x+(y-x)*t for x, y in zip(a, b))


def survey_outskirts(drawing):
    """Follow the actual outer wall, looking for a dry strip and a usable approach."""
    key = drawing.style.key
    if key == "kyaxares":
        return ()
    if key in QUARTERS:
        return (QUARTERS[key],)
    wall = [drawing.point(*point) for point in drawing.wall]
    closed = wall + wall[:1]
    border = Street(10, closed)
    direction = 1 if sum(x*v-y*u for (x, y), (u, v) in zip(closed, closed[1:])) > 0 else -1
    samples = []
    for pace in range(0, int(border.length), 9):
        angle = border.facing(pace)
        samples.append((border.at(pace), (direction*sin(angle), -direction*cos(angle))))
    keep = ground_to_keep(drawing)
    gate = drawing.point(*drawing.sites["gate"][:2])
    access_points = [drawing.point(*p) for p in drawing.approach()]
    approach = Street(12, access_points)
    access = [approach.at(pace) for pace in range(10, int(approach.length), 8)]
    if drawing.rock and drawing.postern:
        x, y = drawing.postern
        access.extend(drawing.point(x+pace, y) for pace in range(12, 116, 8))

    def clear(x, y):
        return (34 < x < 1166 and 30 < y < 745
                and hypot(x-1095, y-83) > 55 and (x < 1020 or y < 704)
                and not inside(x, y, wall) and drawing.dry(*drawing.unturn(x, y), 5)
                and all(abs(x-cx) > w/2+5 or abs(y-cy) > h/2+5 for cx, cy, w, h in keep))

    access = [point for point in access if clear(*point)]
    constrained = drawing.capital.sparse or drawing.capital.composition in ("fracture", "fallen_court", "ashes")
    modest = constrained or drawing.capital.territory in (2604, 4570)
    count = 12 if modest else 25 if drawing.capital.tag or key.endswith("_second_city") else 20
    options = []
    for offset in (24, 38, 55, 74):
        road = [(x+nx*offset, y+ny*offset) for (x, y), (nx, ny) in samples]
        for run in continuous_runs(road, clear, circular=True):
            if len(run) < 5:
                continue
            starts = range(0, max(1, len(run)-count+1), 3)
            for start in starts:
                path = run[start:start+count]
                center = path[len(path)//2]
                link = min((dist(center, p) for p in access), default=dist(center, gate))
                # Favor long continuous frontage, then usable approaches and proximity to the old wall.
                score = len(path)*8 - min(link, 360)*.25 - (offset-24)*.9
                options.append((score, path, center, offset))
    if not options:
        return ()
    options.sort(key=lambda candidate: candidate[0], reverse=True)
    selected = [options[0]]
    if count >= 25:
        second = next((option for option in options
                       if len(option[1]) >= 16 and dist(option[2], selected[0][2]) > 240
                       and min(dist(p, q) for p in option[1] for q in selected[0][1]) > 95), None)
        if second:
            selected.append(second)

    def connects(a, b):
        return all(clear(*between(a, b, i/6)) for i in range(7))

    quarters = []
    for _, spine, center, _ in selected:
        streets = [(8 if modest else 11, tuple(spine))]
        radius = 23 if modest else 42
        road = Street(9, spine)
        border_sides = []
        for side in (-1, 1):
            border_sides.append(tuple((x-side*radius*sin(road.facing(pace)),
                                       y+side*radius*cos(road.facing(pace)))
                                      for pace in range(0, int(road.length)+1, 9)
                                      for x, y in (road.at(pace),)))
        if not modest:
            for side in (-1, 1):
                branch = [(x-side*31*sin(road.facing(pace)), y+side*31*cos(road.facing(pace)))
                          for pace in range(0, int(road.length)+1, 9)
                          for x, y in (road.at(pace),)]
                runs = [run for run in continuous_runs(branch, clear) if len(run) >= 6]
                if not runs:
                    continue
                lane = max(runs, key=len)
                links = []
                for end in (lane[1], lane[-2]):
                    target = min(spine, key=lambda p: dist(p, end))
                    if dist(target, end) < 45 and connects(target, end):
                        links.append((7, (target, end)))
                if links:
                    streets.extend([(7, tuple(lane)), *links])
        join = sorted((dist(a, b), a, b) for a in spine[::2] for b in access
                      if 9 < dist(a, b) < 72)
        for _, a, b in join:
            if connects(a, b):
                streets.append((10, (a, b)))
                break
        edge = border_sides[0] + tuple(reversed(border_sides[1]))
        clear_scenes = tuple((*p, radius*.85) for p in spine[::4])
        market = None
        if not modest:
            for side in (-1, 1):
                angle = road.facing(road.length/2)
                x, y = center
                spot = (x-side*15*sin(angle), y+side*15*cos(angle))
                if clear(*spot) and all(hypot(spot[0]-cx, spot[1]-cy) > 11
                                        for _, path in streets[1:] for cx, cy in path):
                    market = (*spot, angle)
                    break
        quarters.append(Quarter(edge, tuple(streets), clear_scenes, keep,
                                 spacing=14.5 if modest else 11.6, market=market))
    return tuple(quarters)


def reserve_outskirts(drawing, quarter):
    drawing.taken.extend((*drawing.unturn(x, y), radius) for x, y, radius in quarter.scenery_clearance)


def draw_outskirts(drawing, quarter):
    plan = drawing.unturn
    roads = [(width, softened([plan(*point) for point in path])) for width, path in quarter.streets]
    plot = Plot(tuple(plan(*point) for point in quarter.edge), quarter.spacing, (9, 16),
                drawing.style.roofs, "#dbc39d", 40)
    reserved = [(*plan(x, y), width, height) for x, y, width, height in quarter.open_ground]
    for key, lot in drawing.lots.items():
        kind = BY_KEY[lot.key]
        if key == "port" and not (drawing.harbor() or drawing.riverside()):
            continue
        if kind.where not in ("city", "road"):
            reserved.append((*plan(*lot.center), *kind.lot))
    old_boxes = drawing.road_boxes
    if quarter.market:
        x, y, _ = quarter.market
        reserved.append((*plan(x, y), 19, 13))
    drawing.road_boxes = [*old_boxes, *reserved]
    try:
        for width, path in roads:
            drawing.lane(path, width)
        build_town(drawing, [plot], roads, [drawing.wall_path()], outskirts=True)
        if quarter.market:
            x, y, angle = quarter.market
            px, py = plan(x, y)
            u, v = plan(x+cos(angle), y+sin(angle))
            along = atan2(v-py, u-px)
            for step in (-4.5, 4.5):
                drawing.stall(px+step*cos(along), py+step*sin(along), along)
    finally:
        drawing.road_boxes = old_boxes
