"""Colors and simple shapes that every part of the painter shares."""
from math import cos, pi, sin

from PIL import ImageColor

INK = "#2c211a"
SUNLIGHT, SHADE = (255, 244, 214), (58, 54, 80)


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
