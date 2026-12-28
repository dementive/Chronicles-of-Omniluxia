"""Path smoothing and district plots for the atlas renderer."""
from dataclasses import dataclass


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


# Sea giants need tall doors. Gnomes do not.
HOUSE_SIZE = {"hull": 1.14, "hearth": .92}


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
        spacing *= HOUSE_SIZE.get(style.roof, 1)
        plots.append(Plot(tuple(cell), spacing, (spacing*.65, spacing*1.09), style.roofs,
                          washes[i], 33+i%3*7, style.plan in ("winding", "rings", "radial")))
    return plots
