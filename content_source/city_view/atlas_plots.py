"""Path smoothing and district plots for the atlas renderer."""
from dataclasses import dataclass
from math import atan2, dist, sin


@dataclass(frozen=True)
class Plot:
    edge: tuple
    spacing: float
    roof_size: tuple
    palette: tuple
    wash: str
    max_frontage: float
    loose: bool = False


def softened(points):
    if len(points) < 3:
        return points
    result = [points[0]]
    for prev, corner, following in zip(points, points[1:], points[2:]):
        result.extend(tuple(center + (other-center)*.19 for center, other in zip(corner, end))
                      for end in (prev, following))
    return [*result, points[-1]]


def inside(x, y, polygon):
    contained = False
    for (ax, ay), (bx, by) in zip(polygon, (*polygon[1:], polygon[0])):
        if (ay > y) != (by > y) and x < ax + (bx-ax)*(y-ay)/(by-ay):
            contained = not contained
    return contained


def clip_cell(polygon, center, neighbor):
    """Keep the side of the perpendicular bisector nearest the district center."""
    cx, cy = center
    nx, ny = neighbor
    dx, dy = nx-cx, ny-cy
    mx, my = (nx+cx)*.5, (ny+cy)*.5

    def offset(point):
        return (point[0]-mx)*dx+(point[1]-my)*dy

    output = []
    for a, b in zip(polygon, (*polygon[1:], polygon[0])):
        start, end = offset(a), offset(b)
        if start <= 0:
            output.append(a)
        if (start <= 0) != (end <= 0):
            t = start/(start-end)
            output.append((a[0]+(b[0]-a[0])*t, a[1]+(b[1]-a[1])*t))
    return output


def neighborhood_plots(wall, style, rng):
    seeds = [(x+rng.randrange(-36,37), y+rng.randrange(-29,30))
             for x, y in ((-235,-104),(-34,-154),(186,-123),(-199,111),(-12,137),(197,103))]
    washes = ("#d8c29a", "#dfcba3", "#e3d1ae", "#dcc8a2", "#e0ceaa", "#dcc59d")
    compact = style.plan in ("blocks", "rings", "grid")
    plots = []
    for i, center in enumerate(seeds):
        cell = list(wall)
        for neighbor in seeds:
            if center != neighbor and cell:
                cell = clip_cell(cell, center, neighbor)
        if not cell:
            continue
        spacing = (15 if compact else 17) + (i % 3)*2 + rng.uniform(-1.4, 1.4)
        if style.plan == "terraces":
            spacing += 2
        plots.append(Plot(tuple(cell), spacing, (spacing*.65, spacing*1.09), style.roofs,
                          washes[i], 33+i%3*7, style.plan in ("winding", "rings", "radial")))
    return plots


def candidates(plot, rng):
    left, top = map(min, zip(*plot.edge))
    right, bottom = map(max, zip(*plot.edge))
    dx = plot.spacing
    count = round((right-left)*(bottom-top)/(dx*dx)*(3.5 if dx<12 else 2.2))
    points = [(rng.uniform(left,right), rng.uniform(top,bottom)) for _ in range(count)]
    if plot.loose:
        for x, y in points[:max(3, count//30)]:
            points.extend((rng.gauss(x,dx), rng.gauss(y,dx)) for _ in range(10))
    rng.shuffle(points)
    return points


def fill_plots(drawing, plots, roads, fortress, distance_to_road):
    segments = [(width, a, b) for width, path in roads for a, b in zip(path, path[1:]) if a != b]
    used = []
    rng = drawing.rng
    for plot in plots:
        spacing = plot.spacing
        for x, y in candidates(plot, rng):
            if not inside(x, y, plot.edge) or drawing.near_site(x, y, 12):
                continue
            if any(distance_to_road(x, y, a, b) < 10 for a, b in fortress):
                continue
            gap, a, b = min((distance_to_road(x,y,a,b)-width/2, a, b) for width,a,b in segments)
            if not spacing*.31 < gap < plot.max_frontage:
                continue
            if any(dist((x,y), (px,py)) < (spacing+ps)*.33 for px,py,ps in used):
                continue
            used.append((x,y,spacing))
            if rng.random() < (.06 if spacing < 12 else .15):
                drawing.plant(x, y, rng.uniform(2.8,6))
                continue
            angle = atan2(b[1]-a[1],b[0]-a[0])
            if drawing.style.plan == "lanes":
                angle += 1.57
            jitter = .31 if plot.loose else .15
            angle += sin(x*.026+y*.02)*jitter+rng.uniform(-jitter,jitter)
            width = rng.uniform(*plot.roof_size)
            roof = rng.choice(("flat", "gable", "gable")) if spacing < 12 else None
            drawing.house(x,y,width,width*rng.uniform(.59,.91),angle,rng.choice(plot.palette),roof)
