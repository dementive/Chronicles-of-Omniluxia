"""What a sack leaves behind: each people's own buildings, gutted and charred, and soot over ordinary houses."""
from math import cos, pi, sin
from random import Random

import cv2
import numpy as np
from PIL import Image

from weather import seamless
from works import BY_KEY, Cutout, cut_center, cut_size

FINE = 4                        # drawn at four pixels to the pace, then shrunk
ASH, CHAR, SOOT = (142, 130, 116), (40, 33, 30), (30, 25, 24)


def noise(shape, coarse, seed):
    h, w = shape
    side = max(64, -(-max(h, w)//4)*4)
    return cv2.resize(seamless(side, side, coarse, seed).astype(np.float32), (side, side))[:h, :w]


def ruin(style, key):
    """A gutted copy of one building, RGBA at FINE pixels to the pace."""
    cutout = Cutout(style, BY_KEY[key])
    cutout.raise_work()
    size = tuple(n*FINE for n in cutout.size)
    seed = sum(map(ord, key))*13+len(style.key)
    art = np.array(cutout.image.resize(size, Image.LANCZOS)).astype(np.float32)
    tall = cv2.resize(np.array(cutout.heights), size, interpolation=cv2.INTER_AREA).astype(np.float32)
    ground = cv2.resize(np.array(cutout.solid), size, interpolation=cv2.INTER_AREA).astype(np.float32)/255
    built = (tall > np.percentile(tall[tall > 0], 12) if (tall > 0).any() else tall > 0).astype(np.uint8)
    built = cv2.morphologyEx(built, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    shape = built.shape
    rough, patchy = noise(shape, 26, seed), noise(shape, 9, seed+1)
    lay = lambda under, over, amount: under*(1-amount[..., None])+np.asarray(over, np.float32)*amount[..., None]
    soft = lambda x: np.clip(x, 0, 1).astype(np.float32)

    grey = art.mean(axis=2, keepdims=True)
    floor = lay(art*.55+grey*.35, ASH, np.full(shape, .42, np.float32))
    floor = floor*(1-.42*soft((patchy-.42)*3)[..., None])
    inside = np.dstack([np.full(shape, v, np.float32) for v in (96, 84, 74)])*(0.74+.62*patchy[..., None])
    out = lay(floor, inside, built.astype(np.float32))

    # A little roof still hangs on, black where the fire stopped.
    kept = soft((rough-.535)*16)*built
    rim = soft(cv2.GaussianBlur(kept, (0, 0), 3.2)*1.7)*(1-kept)*built
    out = lay(out, CHAR, rim*.85)
    out = lay(out, art*.50+np.array(CHAR, np.float32)*.28, kept)

    # Broken walls: the outline of what stood there, with gaps, lit from the upper left.
    wall = cv2.morphologyEx(built, cv2.MORPH_GRADIENT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    gaps = soft((noise(shape, 15, seed+2)-.40)*14)
    wall = (wall*gaps > .5).astype(np.uint8)
    throw = np.float32([[1, 0, 7], [0, 1, 6]])
    shade = cv2.GaussianBlur(cv2.warpAffine(cv2.dilate(wall, np.ones((3, 3), np.uint8)).astype(np.float32), throw, size), (0, 0), 1.4)
    out = out*(1-.55*(shade*(1-wall))[..., None])
    ink = cv2.dilate(wall, np.ones((3, 3), np.uint8))-wall
    out = lay(out, (44, 36, 33), ink.astype(np.float32)*.9)
    stone = np.array([196, 182, 160], np.float32)*(.62+.55*noise(shape, 12, seed+3)[..., None])
    out = lay(out, stone, wall.astype(np.float32))

    # Fallen beams and stones.
    canvas = np.clip(out, 0, 255).astype(np.uint8)
    rng = Random(seed)
    ys, xs = np.nonzero(built)
    if len(xs):
        area = len(xs)/FINE**2
        for _ in range(int(area/95)):
            i = rng.randrange(len(xs))
            a, r = rng.uniform(0, pi), rng.uniform(2, 4.6)*FINE
            p, q = ((int(xs[i]+s*r*cos(a)), int(ys[i]+s*r*sin(a))) for s in (-1, 1))
            cv2.line(canvas, (p[0]+2, p[1]+2), (q[0]+2, q[1]+2), (26, 21, 20), 4, cv2.LINE_AA)
            cv2.line(canvas, p, q, rng.choice(((58, 44, 36), (74, 56, 44), (38, 30, 27))), 3, cv2.LINE_AA)
        for _ in range(int(area/13)):
            i = rng.randrange(len(xs))
            x, y, r = xs[i]+rng.gauss(0, 7), ys[i]+rng.gauss(0, 7), rng.uniform(1.6, 4.4)
            spots = np.int32([(x+r*rng.uniform(.6, 1.1)*cos(k*pi/3), y+r*rng.uniform(.6, 1.1)*sin(k*pi/3)) for k in range(6)])
            cv2.fillPoly(canvas, [spots+2], (34, 28, 26), cv2.LINE_AA)
            tone = rng.uniform(.55, 1)
            cv2.fillPoly(canvas, [spots], tuple(int(v*tone) for v in (204, 190, 168)), cv2.LINE_AA)
            cv2.polylines(canvas, [spots], True, (44, 36, 33), 1, cv2.LINE_AA)
    # Soot spills past the edges of the plot.
    solid = np.maximum(ground, built.astype(np.float32))
    spill = cv2.GaussianBlur(solid, (0, 0), 3.4*FINE/2)*soft((rough-.18)*2.4)*.62
    alpha = np.maximum(solid, spill)
    color = lay(np.full((*shape, 3), SOOT, np.float32), canvas.astype(np.float32), solid)
    return Image.fromarray(np.dstack([np.clip(color, 0, 255), alpha*255]).astype(np.uint8), "RGBA")


def scorch(seed):
    """Soot, fallen roofs and embers to lay over a block of houses. Stretched to whatever plot it covers."""
    n = 192
    ys, xs = np.mgrid[0:n, 0:n].astype(np.float32)
    d = np.hypot((xs-n/2)/(n*.47), (ys-n/2)/(n*.47))
    soft = lambda x: np.clip(x, 0, 1)
    ragged = noise((n, n), 7, seed)
    stain = soft((1.02-d+(ragged-.5)*.9)*2.4)*(.30+.42*noise((n, n), 11, seed+1))
    holes = soft((noise((n, n), 20, seed+2)-.66)*13)*soft((.92-d)*5)
    rim = soft(np.minimum(np.minimum(xs, n-1-xs), np.minimum(ys, n-1-ys))/(n*.13))
    alpha = np.maximum(stain, holes*.94)*rim
    color = np.dstack([np.full((n, n), v, np.float32) for v in SOOT])
    color = color*(1-holes[..., None])+np.array([24, 19, 18], np.float32)*holes[..., None]
    out = np.dstack([color, alpha*255]).astype(np.uint8)
    rng = Random(seed)
    for _ in range(26):
        a, r, t = rng.uniform(0, 2*pi), rng.uniform(0, n*.38), rng.uniform(0, pi)
        x, y, l = n/2+r*cos(a), n/2+r*sin(a), rng.uniform(5, 13)
        p, q = ((int(x+s*l*cos(t)), int(y+s*l*sin(t))) for s in (-1, 1))
        cv2.line(out, p, q, (*rng.choice(((62, 46, 38), (88, 68, 54), (150, 136, 118))), 255), 2, cv2.LINE_AA)
    return Image.fromarray(out, "RGBA")


def plume(path):
    """A tall dark column of smoke leaning with the wind, thick at the fire and thinning as it climbs."""
    w, h = 96, 160
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    cloud, light = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    rng = Random(3)
    for i in range(46):
        t = i/45
        x, y, r = 21+t**1.5*44+rng.gauss(0, 1.5+6*t), h-9-t*(h-34)+rng.gauss(0, 2), 6+t*16
        d = ((xs-x)/r)**2+((ys-y)/r)**2
        puff = np.clip(1.25-d, 0, 1)*(1-t**2.4*.72)
        lit = np.clip(.5-((xs-x)+(ys-y))/(r*3.2), 0, 1)      # the sun is at the upper left
        light = np.where(puff > cloud, lit, light)
        cloud = np.maximum(cloud, puff)
    cloud, light = cv2.GaussianBlur(cloud, (0, 0), 1.5), cv2.GaussianBlur(light, (0, 0), 1.8)
    tone = 30+70*light+14*(1-ys/h)
    ember = np.exp(-(((xs-21)/9)**2+((ys-(h-9))/7)**2))
    out = np.dstack([tone*1.05+190*ember, tone+88*ember, tone*.97+18*ember, np.clip(cloud*1.05+ember*.7, 0, 1)*238])
    Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGBA").save(path, pixel_format="DXT5")


# Which plots can hold ruins, which can hold burnt houses, and the script that remembers -------------------

RUINED = ("library", "market", "arena", "tavern", "guild", "tower", "academy", "palace", "forum", "temple", "theater", "camp",
          "fortress", "school", "foundry", "granary", "tribunal", "baths", "treasury", "mill", "earthworks", "port")
CHARRED = ("palace", "theater", "tribunal", "school", "baths", "granary", "foundry")
OLD_CITY = (215, 150), (252, 132)         # beside a village that used to be a city: middle and size, in paces
PREFIX = "omni_city_view_"


def holds_ruins(work, key):
    return work in RUINED and not key.startswith(("cove", "basin"))


def paint_ruins(root, folder, wanted, styles, halo, old_families):
    """Overview and close-up ruins, each with a lit twin for the pointer."""
    folder = root/folder

    def save(art, name):
        pair = Image.new("RGBA", (art.width*2, art.height))
        pair.paste(art, (0, 0))
        pair.paste(halo(art, 5 if "near" not in name else 11), (art.width, 0))
        pair.save(folder/f"{name}.dds", pixel_format="DXT5")

    def shrink(art, paces, scale):
        return art.resize(tuple(-(-round(n*scale)//4)*4 for n in paces), Image.LANCZOS)

    for family, work, key in sorted(wanted):
        if holds_ruins(work, key):
            art, paces = ruin(styles[family], key), cut_size(BY_KEY[key])
            save(shrink(art, paces, 2), f"{family}_{key}_ruin_near")
            save(shrink(art, paces, .8), f"{family}_{key}_ruin")
    for family in sorted(old_families):
        art = old_city(styles[family])
        save(shrink(art, OLD_CITY[1], 2), f"{family}_old_city_near")
        save(shrink(art, OLD_CITY[1], .8), f"{family}_old_city")
    for i in range(3):
        scorch(11+i*7).save(folder/f"scorch_{i+1}.dds", pixel_format="DXT5")
    plume(folder/"plume.dds")


def old_city(style):
    """A field of what is left when a whole city is gone."""
    w, h = (n*FINE for n in OLD_CITY[1])
    ground = scorch(5).resize((w, h), Image.LANCZOS)
    faint = np.array(ground)
    faint[..., 3] = (faint[..., 3]*.55).astype(np.uint8)
    out = Image.fromarray(faint, "RGBA")
    rng = Random(len(style.key))
    for key, x, y, size in (("palace", 78, 44, .86), ("temple", 150, 34, .8), ("tower", 206, 40, .9), ("forum", 54, 96, .8),
                            ("treasury", 114, 92, .85), ("library", 176, 90, .72), ("school", 226, 98, .6)):
        art = ruin(style, key)
        art = art.resize((round(art.width*size), round(art.height*size)), Image.LANCZOS).rotate(rng.uniform(-9, 9), Image.BICUBIC, expand=True)
        cx, cy = (n*FINE*size for n in cut_center(BY_KEY[key]))
        spot = round(x*FINE-cx), round(y*FINE-cy)
        out.alpha_composite(art, (max(0, min(spot[0], w-art.width)), max(0, min(spot[1], h-art.height))))
    return out


def memory(buildings):
    """Territory effects that note what stands, what burned, and what was gone once the smoke cleared."""
    stands = "".join(f"\tif = {{ limit = {{ has_building = {buildings[w]} }} set_variable = {{ name = omni_stood_{w} value = 1 days = 3650 }} }}\n" for w in RUINED)
    chars = "".join(f"\t\tif = {{ limit = {{ NOT = {{ has_building = {buildings[w]} }} }} random = {{ chance = 70 set_variable = {{ name = omni_charred_{w} value = 1 days = 1825 }} }} }}\n" for w in CHARRED)
    spared = "".join(f"\tif = {{ limit = {{ has_variable = omni_stood_{w} has_building = {buildings[w]} }} remove_variable = omni_stood_{w} }}\n" for w in RUINED)
    return f'''
# Territory scope. Call this before buildings are destroyed. Whatever is gone when the dust settles shows as a ruin for ten years.
omni_city_remember_standing = {{
{stands}	set_variable = {{ name = omni_city_unsettled value = 1 days = 90 }}
	trigger_event = {{ id = omni_city_view.90 days = 91 }}
}}

# Territory scope. A fire smokes for a year and blackens some of the houses for five.
omni_city_remember_fire = {{
	if = {{
		limit = {{ has_city_status = yes }}
		omni_city_remember_standing = yes
		set_variable = {{ name = omni_city_smoking value = 1 days = 365 }}
{chars}	}}
}}

# Territory scope. Buildings that came through are forgotten, so pulling one down later leaves no ruin.
omni_city_forget_spared = {{
{spared}}}
'''
