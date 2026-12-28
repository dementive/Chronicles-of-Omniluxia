"""Things that move over the maps: cloud shadow, mist, snow, gulls, smoke and one patient ship."""
from math import cos, pi, sin
from random import Random

import cv2
import numpy as np
from PIL import Image, ImageDraw

from cultural_styles import STYLES
from works import Cutout, Work, cut_center


def seamless(width, height, coarse, seed, stretch=1):
    """Soft noise from 0 to 1 that repeats in both directions."""
    rng = np.random.default_rng(seed)
    waves = np.fft.rfft2(rng.standard_normal((height, width)))
    fy, fx = np.fft.fftfreq(height)[:, None]*height, np.fft.rfftfreq(width)[None]*width
    distance = np.hypot(fx*stretch, fy*width/height)
    field = np.fft.irfft2(waves*np.exp(-(distance/coarse)**2)/(1+distance), (height, width))
    return (field-field.min())/np.ptp(field)


def veil(path, field, color, low, high, strongest, across=2, down=1):
    amount = np.clip((field-low)/(high-low), 0, 1)
    amount = amount*amount*(3-2*amount)*strongest
    tile = np.dstack([np.full(field.shape, v, np.uint8) for v in color]+[amount.astype(np.uint8)])
    Image.fromarray(np.tile(tile, (down, across, 1)), "RGBA").save(path, pixel_format="DXT5")


def snow(path):
    rng, w, h = Random(7), 240, 312
    tile = np.zeros((h*3, w*3), np.uint8)
    for _ in range(130):
        x, y, r, a = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(.5, 1.5), rng.randrange(120, 235)
        for dx in (0, 1, 2):
            for dy in (0, 1, 2):
                cv2.circle(tile, (round((x+dx*w)*8), round((y+dy*h)*8)), round(r*8), a, -1, cv2.LINE_AA, 3)
    tile = cv2.GaussianBlur(tile, (0, 0), .55)[h:2*h, w:2*w]
    white = np.dstack([np.full_like(tile, 255)]*3+[tile])
    Image.fromarray(np.tile(white, (2, 3, 1)), "RGBA").save(path, pixel_format="DXT5")


def gulls(path, heading):
    """A loose flock from above with its shadows thrown well behind, heading in radians on the sheet."""
    scale, size = 4, (144, 96)
    birds = ((24, 30, 7), (47, 14, 6), (62, 40, 8.5), (88, 22, 7), (104, 48, 6.2), (40, 56, 6.6))
    image = Image.new("RGBA", (size[0]*scale, size[1]*scale))

    def wings(pen, x, y, span, fill, width):
        c, s = cos(heading), sin(heading)
        def p(u, v):
            return (x+u*c-v*s)*scale, (y+u*s+v*c)*scale
        for side in (-1, 1):
            pen.line([p(1.2, 0), p(.8, side*span*.45), p(-span*.30, side*span)], fill=fill, width=width, joint="curve")
        pen.line([p(span*.34, 0), p(-span*.42, 0)], fill=fill, width=width)

    shade = Image.new("RGBA", image.size)
    for x, y, span in birds:
        wings(ImageDraw.Draw(shade), x+20, y+24, span*.92, (28, 30, 60, 84), 7)
    image.alpha_composite(shade)
    pen = ImageDraw.Draw(image)
    for x, y, span in birds:
        wings(pen, x, y, span, (52, 46, 48, 255), 12)
        wings(pen, x, y, span*.95, (252, 250, 244, 255), 6)
    small = np.array(image).astype(np.float32)
    small[..., :3] *= small[..., 3:]/255
    small = cv2.resize(small, size, interpolation=cv2.INTER_AREA)
    small[..., :3] /= np.maximum(small[..., 3:]/255, 1e-3)
    Image.fromarray(np.clip(small, 0, 255).astype(np.uint8), "RGBA").save(path, pixel_format="DXT5")


class Ship(Cutout):
    def ship(self):
        self.boat(0, -4, 46, -pi/2)


def sailing_ship(path):
    """Seen from above under full sail, bound north, with foam at the bow and a wake behind."""
    style = next(s for s in STYLES if s.key == "arteonian")
    ship = Ship(style, Work("ship", "", (80, 80), fall=26))
    ship.raise_work()
    ship.cutout = ship.cut()
    art = ship.shrink(1.6)
    canvas = Image.new("RGBA", (96, 144))
    foam = Image.new("RGBA", (384, 576))
    pen = ImageDraw.Draw(foam)
    for side in (-1, 1):
        for i, (reach, alpha) in enumerate(((1, 150), (.62, 105), (.3, 70))):
            pen.line([(192+side*(6+t*reach*76), 88+t*430) for t in (0, .15, .35, .6, 1)], fill=(240, 248, 246, alpha), width=5-i)
    foam = np.array(foam.resize((96, 144), Image.LANCZOS))
    foam[..., 3] = foam[..., 3]*np.clip((143-np.arange(144))/70, 0, 1)[:, None]
    canvas.alpha_composite(Image.fromarray(foam, "RGBA"))
    middle = [round(v*1.6) for v in cut_center(ship.work)]
    layer = Image.new("RGBA", canvas.size)
    layer.paste(art, (48-middle[0], 58-middle[1]))
    canvas.alpha_composite(layer)
    canvas.save(path, pixel_format="DXT5")


def soft_shapes(folder):
    ys, xs = np.mgrid[0:40, 0:32]
    puff = np.zeros((40, 32), np.float32)
    for x, y, r in ((16, 27, 8), (12, 18, 7), (19, 13, 6.5), (15, 8, 4.5)):
        puff = np.maximum(puff, np.exp(-(((xs-x)/r)**2+((ys-y)/r)**2)*1.4))
    grey = np.dstack([np.full_like(puff, v) for v in (236, 230, 222)]+[puff*205])
    Image.fromarray(grey.astype(np.uint8), "RGBA").save(folder/"works/smoke.dds", pixel_format="DXT5")
    ys, xs = np.mgrid[0:128, 0:128]
    d = np.hypot(xs-63.5, ys-63.5)/63.5
    ring = .72*np.exp(-((d-.80)/.035)**2)+.40*np.exp(-((d-.80)/.13)**2)
    gold = np.dstack([np.full_like(d, v) for v in (255, 214, 118)]+[np.clip(ring, 0, 1)*245*(d < 1)])
    pair = Image.new("RGBA", (256, 128))        # dark until the pointer or a visit lights it
    pair.paste(Image.fromarray(gold.astype(np.uint8), "RGBA"), (128, 0))
    pair.save(folder/"glow.dds", pixel_format="DXT5")
    card = Image.new("RGBA", (64, 64), (32, 25, 23, 232))
    pen = ImageDraw.Draw(card)
    for inset, color in ((0, (18, 13, 12, 255)), (1, (150, 112, 60, 255)), (2, (214, 170, 98, 255)), (3, (74, 52, 34, 255))):
        pen.rectangle((inset, inset, 63-inset, 63-inset), outline=color)
    card.save(folder/"stat_card.dds", pixel_format="DXT5")


def paint_weather(folder):
    (folder/"works").mkdir(parents=True, exist_ok=True)
    veil(folder/"weather_shadow.dds", seamless(480, 312, 5, 3), (24, 28, 62), .52, .86, 50)
    veil(folder/"weather_mist.dds", seamless(480, 312, 9, 8, 2.2), (255, 250, 238), .52, .95, 74)
    snow(folder/"weather_snow.dds")
    gulls(folder/"gulls_east.dds", -.33)
    gulls(folder/"gulls_west.dds", pi-.36)
    sailing_ship(folder/"ship.dds")
    soft_shapes(folder)
