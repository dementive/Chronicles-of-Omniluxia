"""Walks along the pavement that can actually be seen on each finished atlas."""

from heapq import heappop, heappush
from math import dist
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFilter

from atlas_plots import inside, softened
from cultural_atlas import AtlasDrawing
from kyaxares import STREETS, WALKERS
from scene_art import WORKS as SCENE_ART
from sunlit_ink_tools import INK
from works import BY_KEY, cut_center, cut_size, family_of

SHEET = 1200, 780
SHADE = np.array((.54, .57, .71))      # what a roof's shadow leaves of the road color
WALK = 64, 150                         # paces from one end of a walk to the other
CORNERS = 7                            # each one costs eight animation states
SOLIDS = Path(__file__).with_name("solids")
CLOSE = 2                              # pixels to a pace on the close-up sheets
TALL = 9                               # gray levels above the street: carts, trees, walls and houses, but no curbs
BERTH = 3.                             # paces from the middle of a walker to anything solid, a full body and a bit
ELBOW = 2.2                            # and to somebody painted standing in the street
STEPS = [(dx, dy, dist((0, 0), (dx, dy))) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]


def street_plans(drawing):
    """Every road as (width, points on the sheet, the quarter outside the walls it belongs to)."""
    if hasattr(drawing, "profile"):
        roads = [(11, softened(drawing.approach()))]
    else:
        roads = drawing.road_curves()
    plans = [(width, [drawing.point(*p) for p in path], None) for width, path in roads]
    plans += [(width, softened(path), quarter) for quarter in getattr(drawing, "outskirts", ())
              for width, path in quarter.streets]
    if drawing.style.key == "kyaxares":
        plans += [(width, softened(path), None) for width, path in STREETS]
        plans += [(9, path, None) for _, path in WALKERS]
    return [(width, path, quarter) for width, path, quarter in plans if width >= 5 and len(set(path)) > 1]


def visible_road(atlas, corridor):
    """Pixels of the finished painting that still show road, in sun or in shade.

    Houses, walls, gates, trees and carts are painted after the roads, so the plan alone
    cannot tell where a street is covered.
    """
    pixels = atlas[corridor > 0]
    bright = pixels[pixels.sum(axis=1) > np.percentile(pixels.sum(axis=1), 55)]
    bins, counts = np.unique(bright//8, axis=0, return_counts=True)
    road = np.median(bright[(np.abs(bright//8-bins[counts.argmax()]) <= 1).all(axis=1)], axis=0)
    share = pixels/road
    sunny = np.zeros(corridor.shape, bool)
    sunny[corridor > 0] = (share > .8).all(axis=1) & (share < 1.1).all(axis=1) & (np.ptp(share, axis=1) < .1)
    share /= SHADE
    shaded = np.zeros(corridor.shape, bool)
    shaded[corridor > 0] = (share > .84).all(axis=1) & (share < 1.2).all(axis=1) & (np.ptp(share, axis=1) < .15)
    road = (sunny | shaded).astype(np.uint8)
    # Painted passers-by and pebbles are no obstacle. Anything bigger is.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(((road == 0) & (corridor > 0)).astype(np.uint8))
    small = stats[:, cv2.CC_STAT_AREA] < 110
    small[0] = False
    road[small[labels]] = 1
    # A gray roof can match shaded road, but no sunlit street runs into it.
    count, labels = cv2.connectedComponents(road, connectivity=4)
    lit = np.bincount(labels[sunny], minlength=count)/np.maximum(np.bincount(labels.ravel(), minlength=count), 1)
    lit[0] = 0
    return (lit > .2)[labels].astype(np.uint8)


def pavement(drawing, lots, atlas, clear, strict=True):
    """Room to walk at every pace of the sheet: distance to the nearest obstacle, 0 where nobody may go."""
    scale = atlas.shape[1]/SHEET[0]
    outside_lots = [(*lot.center, *BY_KEY[lot.key].lot) for key, lot in lots.items()
                    if BY_KEY[lot.key].where != "city" and
                    (key != "port" or drawing.harbor() or drawing.riverside())]
    corridor = np.zeros(atlas.shape[:2], np.uint8)
    ground = np.zeros(SHEET[::-1], np.uint8)
    for quarter in (None, *getattr(drawing, "outskirts", ())):
        streets = np.zeros_like(corridor)
        for width, path, home in street_plans(drawing):
            if home is quarter:
                cv2.polylines(streets, [np.int32(np.round(np.array(path)*scale))], False, 255, max(3, round((width-1)*scale)))
        corridor |= streets
        blocks = cv2.resize(streets, (SHEET[0]//3, SHEET[1]//3), interpolation=cv2.INTER_AREA)
        for row, column in np.argwhere(blocks > 20):
            x, y = int(column)*3+1, int(row)*3+1
            if open_ground(drawing, x, y, quarter, outside_lots, strict):
                ground[y-1:y+2, x-1:x+2] = 1
    road = visible_road(atlas, corridor)
    room = cv2.distanceTransform(cv2.copyMakeBorder(road, 1, 1, 1, 1, cv2.BORDER_CONSTANT), cv2.DIST_L2, 5)[1:-1, 1:-1]
    middle = (np.arange(SHEET[1])*scale).astype(int)[:, None], (np.arange(SHEET[0])*scale).astype(int)[None, :]
    room = room[middle]/scale
    solid, people = clear
    room[(room < 1.6) | (ground == 0) | (solid < BERTH) | (people < ELBOW)] = 0
    return room


def save_solids(key, drawing):
    """Remember what stands up out of a freshly painted atlas, from the height map that cast its shadows."""
    heights = np.asarray(drawing.heights)
    step = heights.shape[1]//(SHEET[0]*CLOSE)
    heights = heights.reshape(SHEET[1]*CLOSE, step, SHEET[0]*CLOSE, step).max(axis=(1, 3))
    street = cv2.erode(heights, np.ones((41, 41), np.uint8))       # so a hillside is not one long wall
    SOLIDS.mkdir(exist_ok=True)
    Image.fromarray(cv2.subtract(heights, street) > TALL).save(SOLIDS / f"{key}.png", optimize=True)


def clearance(key, drawing, lots, scenes, art):
    """Paces from every spot to the nearest solid thing, and to the nearest painted bystander.

    Color alone cannot tell a pale wall walk or a flat roof from a street. This can. It also counts
    whatever may be set down on the finished atlas during play.
    """
    solid = np.asarray(Image.open(SOLIDS / f"{key}.png")).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(solid)
    small = stats[:, cv2.CC_STAT_AREA] < 20
    small[0] = False
    people = small[labels]
    solid[people] = 0
    family = family_of(drawing.style)
    placed = [(f"{family}_{lot.key}_near", BY_KEY[lot.key], lot.center) for lot in lots.values()]
    placed += [(f"scene_{name}_{turn}_near", SCENE_ART[name], spot) for name, turn, spot in scenes]
    for name, work, (x, y) in placed:
        (wide, high), middle = (n*CLOSE for n in cut_size(work)), cut_center(work)
        with Image.open(art / f"{name}.dds") as image:
            alpha = np.asarray(image.convert("RGBA"))[:high, :wide, 3]
        rows, columns = np.nonzero(alpha > 200)
        rows, columns = rows+round((y-middle[1])*CLOSE), columns+round((x-middle[0])*CLOSE)
        on = (rows >= 0) & (columns >= 0) & (rows < solid.shape[0]) & (columns < solid.shape[1])
        solid[rows[on], columns[on]] = 1
    return [cv2.distanceTransform((~mask.astype(bool)).astype(np.uint8), cv2.DIST_L2, 5)[::CLOSE, ::CLOSE]/CLOSE
            for mask in (solid, people)]


def open_ground(drawing, x, y, quarter, outside_lots, strict):
    """Whether this spot stays clear of the places that go up during play."""
    if not (32 < x < 1168 and 30 < y < 740):
        return False
    px, py = drawing.unturn(x, y)
    if not drawing.dry(px, py, 2):
        return False
    if quarter:
        return (inside(x, y, quarter.edge) and not drawing.inside(px, py)
                and all(abs(x-cx) > w/2+2 or abs(y-cy) > h/2+2
                        for cx, cy, w, h in (*outside_lots, *quarter.open_ground)))
    if drawing.style.key == "kyaxares" and x > 755 and not drawing.inside(px, py):
        return True                    # his dockside streets were laid out around the lots
    if not (hasattr(drawing, "profile") or drawing.inside(px, py)):
        return False
    if strict or not hasattr(drawing, "capital"):
        return not drawing.near_site(px, py, 4)
    # A sparse capital rejects open ground for houses. Its streets still run around the landmarks.
    landmarks = [drawing.capital.center]
    if drawing.extra_wonder and drawing.extra_wonder[2]:
        landmarks.append(drawing.extra_wonder[2])
    return (not AtlasDrawing.near_site(drawing, px, py, 6)
            and all(((px-cx)/80)**2 + ((py-cy)/57)**2 > 1 for cx, cy in landmarks))


def stroll(room, start, reach):
    """The way from start to the farthest corner within reach, down the middle of the streets."""
    paces, cost, came = {start: 0.}, {start: 0.}, {}
    queue, done = [(0., start)], set()
    while queue:
        spent, here = heappop(queue)
        if here in done:
            continue
        done.add(here)
        for dx, dy, length in STEPS:
            there = here[0]+dx, here[1]+dy
            if not room[there[1], there[0]] or paces[here]+length > reach:
                continue
            price = spent + length*(1+5/room[there[1], there[0]]**2)
            if price < cost.get(there, 1e9):
                cost[there], paces[there], came[there] = price, paces[here]+length, here
                heappush(queue, (price, there))
    end = max(done, key=lambda p: (dist(p, start)+.35*paces[p], p))
    path = [end]
    while path[-1] != start:
        path.append(came[path[-1]])
    return path[::-1]


def on_pavement(room, path):
    """Check the straight lines the animation will really follow, not just their corners."""
    return all(room[round(ay+(by-ay)*t), round(ax+(bx-ax)*t)] for (ax, ay), (bx, by) in zip(path, path[1:])
               for t in np.linspace(0, 1, max(2, int(dist((ax, ay), (bx, by))*2))))


def straightened(room, path):
    """As few corners as the street allows."""
    for slack in (2.5, 1.8, 1.2, .8, .5):
        corners = [tuple(p) for p in cv2.approxPolyDP(np.int32(path), slack, False).reshape(-1, 2).tolist()]
        if on_pavement(room, corners):
            return corners
    return path


def footprints(path):
    """A point every few paces along the walk."""
    return [(ax+(bx-ax)*t, ay+(by-ay)*t) for (ax, ay), (bx, by) in zip(path, path[1:])
            for t in np.linspace(0, 1, max(2, int(dist((ax, ay), (bx, by))/6)))]


def walk_from(room, start, shortest):
    for reach in (WALK[1], 110, 80, shortest+4):
        path = straightened(room, stroll(room, start, reach))
        if sum(map(dist, path, path[1:])) < shortest:
            return None
        if len(path) <= CORNERS:
            return path
    return None


def routes_for(key, drawing, lots, painting, scenes, art):
    """(pace, corners) for each townsperson on the atlas painted at this path."""
    drawing.grow()
    drawing.reserve(lots, BY_KEY)
    with Image.open(painting) as image:
        atlas = np.asarray(image.convert("RGB")).astype(np.float32)
    clear = clearance(key, drawing, lots, scenes, art)
    limit = 2 if hasattr(drawing, "profile") else 8 if drawing.style.key == "kyaxares" else 4
    chosen, taken, paces = [], [], (4.6, 5.2, 4.1, 4.9)
    for strict, shortest in ((True, WALK[0]), (True, 34), (False, 34)):
        if len(chosen) >= (limit if strict else 1):
            break
        room = pavement(drawing, lots, atlas, clear, strict)
        starts = [(int(x), int(y)) for y, x in np.argwhere(room >= 2.2) if x % 5 == 2 and y % 5 == 2]
        while starts and len(chosen) < limit:
            start = max(starts, key=lambda p: (min((dist(p, q) for q in taken), default=0) + room[p[1], p[0]]*6, p))
            path = walk_from(room, start, shortest)
            steps = footprints(path) if path else []
            if path and sum(any(dist(p, q) < 14 for q in taken) for p in steps) > len(steps)*.4:
                path = None            # someone already walks this street
            if path:
                chosen.append((paces[len(chosen) % 4], path))
                taken += steps
            starts = [p for p in starts if dist(p, start) > (45 if path else 9)
                      and (not path or min(dist(p, q) for q in steps) > 30)]
    return tuple(chosen)


COLORS = (  # what each one wears, which is all a bird would see of it
    "#e9dcbb", "#56708a", "#8a9a5b", "#d1a04a", "#7a5a72", "#7d6148",      # linen, woad, olive, ochre, heather, brown
    "#efe6d2", "#4f7f78", "#b5533c", "#6f7376", "#a9b58a", "#b8876b",      # white, teal, russet, slate, sage, clay
)
LOOKS = len(COLORS)
FRAMES = {"near": 16, "overview": 12}      # pixels to a side on each sprite sheet


def townsperson(side, color):
    """A round figure from straight overhead, like the still ones painted in the streets, and its shadow."""
    wide = side*16
    middle, radius = wide/2, wide*.3
    shadow = Image.new("L", (wide, wide))
    figure = Image.new("RGBA", (wide, wide))

    def ball(image, offset, size, fill):
        x = middle+offset*radius
        ImageDraw.Draw(image).ellipse((x-size*radius, x-size*radius, x+size*radius, x+size*radius), fill=fill)

    def toward(other, share):
        return tuple(round(a+(b-a)*share) for a, b in zip(ImageColor.getrgb(color), other))

    for step in range(9):
        ball(shadow, .3+.05*step, .8, 105)
    figure.paste((58, 52, 74), (0, 0, wide, wide))
    figure.putalpha(shadow.filter(ImageFilter.GaussianBlur(wide*.02)))
    ball(figure, 0, 1, INK)
    ball(figure, 0, .73, toward((51, 40, 31), .22))
    ball(figure, -.09, .63, color)
    ball(figure, -.22, .28, toward((255, 250, 232), .4))
    return figure.resize((side, side), Image.Resampling.LANCZOS)


def pedestrian_asset(folder):
    """A sheet of townsfolk for each view, one frame a color. Too small to survive texture compression."""
    for view, side in FRAMES.items():
        sheet = Image.new("RGBA", (side*LOOKS, side))
        for i, color in enumerate(COLORS):
            sheet.paste(townsperson(side, color), (i*side, 0))
        sheet.save(folder / f"pedestrians_{view}.dds")
