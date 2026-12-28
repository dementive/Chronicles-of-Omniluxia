"""Monuments that only a metropolis raises: drawings for the cutouts, and what players read about them."""
from math import cos, pi, sin

import cv2
import numpy as np

from scenery import CANVAS, WOOD
from sunlit_ink import INK, SHADOW_LENGTH, SUN, ellipse_points, lit, mix, rect

# Name, then the line under it. avenue_1 and avenue_2 share one entry.
LANDMARKS = {
    "arch": ("Triumphal Arch", "Every army that came home marched under it. The ones that didn't are carved along the inside."),
    "avenue": ("Avenue of Heroes", "The city's heroes line the main street, and the shopkeepers rent out their shade."),
    "colossus": ("The Colossus", "It took eleven years and every cracked bell in the province. Travelers steer by it, and the pigeons hold the head."),
    "column": ("Victory Column", "The war winds up the shaft from bottom to top. Nobody has read the last third without a ladder."),
    "fountain": ("Great Fountain", "It has never run dry, and half the city's quarrels are settled here while the jars fill."),
    "gardens": ("Royal Gardens", "Open to everyone on feast days. The gardener counts the peacocks when they close."),
    "obelisks": ("Twin Obelisks", "A matched pair, provided nobody measures them. The masons have asked that nobody does."),
    "rider": ("Founder's Statue", "The founder, on a horse that was added later. Everyone touches the hoof for luck, and it shows."),
    "guardians": ("Gate Guardians", "Two beasts watch the road. Children from out of town are told they stand up at night."),
}

# Each people casts its heroes in a metal of its own and arms them its own way.
CASTS = {"gable": ("#b58648", "spear"), "hip": ("#dfe3e0", "sword"), "leaf": ("#7ba28c", "staff"), "step": ("#dcae48", "hammer"),
         "steep": ("#8f9aa3", "sword"), "swept": ("#d08a3f", "staff"), "round": ("#a9713f", "spear"), "flat": ("#e2bd72", "torch"),
         "barrel": ("#eae0cd", "torch"), "cap": ("#b58ab0", "staff"), "jetty": ("#8a8f93", "sword"), "saddle": ("#9c7a4b", "spear"),
         "nurago": ("#5f5a58", "hammer"), "cupola": ("#6fa3a4", "staff"), "hearth": ("#b9793f", "torch"), "hull": ("#e9e2d2", "spear")}
GOLD = "#ecc257"

# Side views, as (across, up) with the figure one unit tall. Statues throw these on the ground, because from
# straight above a hero is a hat and two shoulders.
HERO = ([(-.12, 0), (-.13, .30), (-.10, .48), (-.01, .48), (-.03, .26), (-.03, 0)],
        [(.03, 0), (.02, .26), (.01, .48), (.11, .48), (.13, .28), (.12, 0)],
        [(-.15, .40), (-.17, .60), (-.18, .80), (.18, .80), (.15, .60), (.14, .40)],
        [(-.17, .80), (-.30, .52), (-.33, .20), (-.20, .16), (-.15, .42)],
        [(-.05, .78), (-.08, .90), (-.05, .99), (.05, .99), (.08, .90), (.05, .78)],
        [(.13, .80), (.18, .70), (.40, .94), (.35, 1.02)])
HELD = {"spear": ([(.35, .30), (.385, .30), (.395, 1.34), (.35, 1.34)], [(.32, 1.32), (.43, 1.32), (.375, 1.52)]),
        "staff": ([(.355, .16), (.395, .16), (.395, 1.26), (.355, 1.26)], [(.29, 1.28), (.37, 1.20), (.46, 1.28), (.37, 1.38)]),
        "sword": ([(.33, 1.0), (.41, 1.0), (.40, 1.46), (.365, 1.54)], [(.27, 1.01), (.47, 1.01), (.47, 1.05), (.27, 1.05)]),
        "hammer": ([(.355, .70), (.395, .70), (.395, 1.22), (.355, 1.22)], [(.24, 1.18), (.51, 1.18), (.51, 1.34), (.24, 1.34)]),
        "torch": ([(.34, .86), (.41, .86), (.43, 1.14), (.32, 1.14)], [(.30, 1.14), (.45, 1.14), (.42, 1.28), (.37, 1.42), (.33, 1.28)])}
HORSEMAN = ([(.22, 0), (.28, .16), (.22, .34), (.36, .34), (.40, .16), (.33, 0)], [(.36, 0), (.44, .18), (.36, .40), (.50, .36), (.53, .16), (.46, 0)],
            [(.50, .26), (.42, .52), (.10, .72), (-.16, .80), (-.22, .62), (.02, .46), (.24, .28)],
            [(-.10, .80), (-.24, 1.02), (-.42, .96), (-.46, .88), (-.32, .86), (-.24, .64)],
            [(-.16, .66), (-.40, .62), (-.44, .46), (-.36, .46), (-.32, .56), (-.12, .56)],
            [(-.10, .58), (-.30, .46), (-.28, .32), (-.21, .34), (-.21, .42), (.0, .50)],
            [(.46, .46), (.64, .40), (.68, .12), (.60, .14), (.56, .34), (.46, .36)],
            [(.02, .70), (.0, 1.02), (.18, 1.02), (.24, .66)], [(.03, 1.0), (.03, 1.16), (.15, 1.16), (.15, 1.0)],
            [(.02, 1.0), (-.12, 1.20), (-.08, 1.24), (.08, 1.02)], [(-.13, 1.18), (-.20, 1.48), (-.15, 1.50), (-.08, 1.22)])


class Landmarks:
    """Mixed into the cutout painter; every method draws around the center of its own plot."""

    def cast(self):
        return CASTS[self.style.roof]

    def stand(self, x, y, base, tall, *shapes, spread=1.25):
        """Remember a side view to be thrown along the ground from a plinth of the given height."""
        px, py = self.point(x, y)
        along = np.array(SUN)*-SHADOW_LENGTH
        across = np.array((SUN[1], -SUN[0]))*spread
        for shape in shapes:
            self.silhouettes.append([(px, py)+across*u*tall+along*(base+h*tall) for u, h in shape])

    def cast_shadows(self):
        shadow, contact = super().cast_shadows()
        if self.silhouettes:
            rows, columns = shadow.shape
            scale = columns/self.size[0]
            layer = np.zeros((rows*2, columns*2), np.uint8)
            for shape in self.silhouettes:
                cv2.fillPoly(layer, [(np.array(shape)*scale*2).round().astype(np.int32)], 255)
            layer = cv2.resize(cv2.GaussianBlur(layer, (0, 0), scale*.45), (columns, rows), interpolation=cv2.INTER_AREA)
            shadow = cv2.max(shadow, np.where(layer > 0, layer*(int(shadow.max()) or 255)//255, 0).astype(shadow.dtype)
                             if shadow.max() < 255 else layer.astype(shadow.dtype))
        return shadow, contact

    def plinth(self, points, height, shade=.3):
        self.block(points, lit(mix(self.style.stone, self.mood.paper, .35), shade), height, .4)

    def figure(self, x, y, size, base, facing=pi/2, height=26, held=None):
        """A standing hero seen from above: cloak, shoulders, head and one raised arm. The shadow tells the rest."""
        metal, arm = self.cast()
        c, s = cos(facing), sin(facing)

        def at(u, v):                                   # u looks ahead, v is the left hand
            return x+(u*c-v*s)*size, y+(u*s+v*c)*size

        def shape(u, v, ru, rv, n=14):
            return [at(u+a, v+b) for a, b in ellipse_points(0, 0, ru, rv, n)]

        dark, bright = mix(metal, INK, .30), lit(metal, .35)
        wide = max(.4, size*.16)
        held = held or arm
        self.solid_pen.polygon(self.pixels(shape(-.2, 0, 1.0, 1.2)), fill=255)
        self.stand(x, y, base, height, *HERO, *HELD[held])
        self.poly(shape(-.45, 0, .95, 1.0), dark, INK, wide)                    # cloak
        self.poly(shape(-.62, 0, .55, .62), mix(metal, INK, .18))
        self.poly(shape(0, 0, .58, 1.18), metal, INK, wide)                     # shoulders
        self.poly(shape(-.06, -.12, .30, .80), bright)
        hand = at(1.15, 1.15)
        reach = {"spear": 1.9, "staff": 1.4, "sword": 1.25, "hammer": .75, "torch": .5}[held]
        ends = [(hand[0]-c*size*reach*.7, hand[1]-s*size*reach*.7), (hand[0]+c*size*reach, hand[1]+s*size*reach)]
        for path, width in (([at(.1, .95), hand], .62), (ends, .4)):
            self.solid_pen.line(self.pixels(path), fill=255, width=max(2, round(size*width*4)))
        self.line([at(.1, .95), hand], INK, size*.62)
        self.line([at(.1, .95), hand], bright, size*.38)
        self.line(ends, INK, size*.34)
        self.line(ends, GOLD, size*.17)
        if held == "hammer":
            self.poly(rect(*ends[1], size*.5, size*1.0, facing), GOLD, INK, wide*.8)
        elif held == "torch":
            for r, tone in ((.52, "#d9591f"), (.36, "#f7a531"), (.18, "#fff0b8")):
                self.dot(*ends[1], size*r, tone)
        else:
            self.dot(*ends[1], size*.22, GOLD)
        self.poly(shape(.12, 0, .42, .42), bright, INK, wide)                   # head
        self.poly(shape(.04, 0, .30, .36, 10), GOLD, None)                      # laurel
        self.poly(shape(.12, 0, .20, .24, 10), lit(metal, .15), None)

    def great_beast(self, x, y, size, base, facing, color=None, height=9):
        """A couched lion of stone: haunches, mane, muzzle and two long paws."""
        color = color or lit(mix(self.style.stone, self.mood.paper, .2), .15)
        c, s = cos(facing), sin(facing)

        def at(u, v):
            return x+(u*c-v*s)*size, y+(u*s+v*c)*size

        def part(u, v, ru, rv, tone, tall, n=14):
            points = [at(u+a, v+b) for a, b in ellipse_points(0, 0, ru, rv, n)]
            self.height_pen.polygon(self.pixels(points), fill=min(255, round((base+tall)*6)))
            self.poly(points, tone, INK, .55)
        for v in (-.55, .55):
            part(1.45, v, .85, .24, color, height*.35)
        part(-.9, 0, .85, .95, mix(color, INK, .12), height*.7)
        part(-.1, 0, 1.25, .72, color, height*.8)
        part(.95, 0, .78, .86, mix(color, "#b9803d", .40), height)
        part(1.3, 0, .46, .44, lit(color, .3), height*1.05, 10)
        self.line([at(-1.6, .2), at(-2.1, .7), at(-1.5, 1.2)], INK, 1.1)
        self.line([at(-1.6, .2), at(-2.1, .7), at(-1.5, 1.2)], color, .6)

    # -- on the main street -------------------------------------------------
    def arch(self):
        """Three passages wide, straddling the avenue, with a gilded chariot on top."""
        stone = lit(mix(self.style.stone, self.mood.paper, .35), .28)
        for y in (-15, 15):
            self.solid_pen.polygon(self.pixels(rect(0, y, 18, 9)), fill=255)
            self.block(rect(0, y, 18, 9), mix(stone, INK, .1), 4, .8)
        self.block(rect(0, 0, 14.5, 37), stone, 21, 1)
        self.poly(rect(0, 0, 11.6, 34), lit(stone, .22), mix(stone, INK, .45), .5)
        for side in (-1, 1):                            # columns stand proud of both faces
            for y in (-16.5, -8, 8, 16.5):
                self.block(ellipse_points(side*8, y, 1.4, 1.4, 9), CANVAS, 17, .45)
            self.poly(rect(side*4.4, 0, 1.8, 20), mix(self.style.roofs[0], "#b5432f", .5), INK, .3)
        self.block(rect(0, 0, 8, 15), lit(stone, .35), 23, .7)
        for i, y in enumerate((-4.5, -1.5, 1.5, 4.5)):  # four horses abreast, bound for the gate
            body = ellipse_points(-1.8, y, 3.1, 1.15, 10)
            self.height_pen.polygon(self.pixels(body), fill=164)
            self.poly(body, GOLD if i % 2 else lit(GOLD, .18), INK, .5)
            self.dot(-5.0, y, 1.0, INK)
            self.dot(-5.0, y, .7, GOLD)
        self.poly(rect(3.0, 0, 3.4, 5.2), "#b98431", INK, .5)
        self.height_pen.polygon(self.pixels(ellipse_points(3, 0, 1.7, 1.7, 10)), fill=188)
        self.dot(3, 0, 1.7, INK)
        self.dot(3, 0, 1.3, lit(GOLD, .3))
        self.crowd(-13, 0, 2.5, 6, 6)

    def avenue(self):
        """Heroes on both sides of the street, each looking across it at a rival."""
        for i, x in enumerate((-30, -10, 10, 30)):
            for side in (-1, 1):
                y = side*13.4
                base = rect(x, y, 7.4, 7.4)
                self.solid_pen.polygon(self.pixels(base), fill=255)
                self.plinth(base, 2)
                self.plinth(rect(x, y, 5.2, 5.2), 5.5, .42)
                self.figure(x, y, 1.75, 5.5, -side*pi/2, 11, ("spear", "sword", "staff", "torch")[(i+(side > 0)*2) % 4])

    def guardians(self):
        """A pair of stone beasts on either side of the road, facing whoever comes."""
        flip = -1                                       # the road arrives from the plan's left
        for y in (-14, 14):
            base = rect(0, y, 24, 11)
            self.solid_pen.polygon(self.pixels(base), fill=255)
            self.plinth(base, 3)
            self.plinth(rect(0, y, 20.6, 8.2), 6, .42)
            self.great_beast(0, y, 4.2, 6, 0 if flip > 0 else pi, None, 10)

    # -- in squares of their own --------------------------------------------
    def colossus(self):
        stone = lit(mix(self.style.stone, self.mood.paper, .5), .15)
        self.ground(ellipse_points(0, 0, 20, 20, 36), stone, INK, .8)
        for r in (17.6, 14.6):
            self.oval(0, 0, r, r, None, mix(stone, INK, .3), 36, .35)
        for i in range(12):
            a = i*pi/6
            self.line([(14.6*cos(a), 14.6*sin(a)), (19.4*cos(a), 19.4*sin(a))], mix(stone, INK, .3), .3)
        self.plinth(ellipse_points(0, 0, 12.4, 12.4, 8, pi/8), 3)
        self.plinth(ellipse_points(0, 0, 9.8, 9.8, 8, pi/8), 8, .42)
        self.figure(0, .6, 6.1, 8, pi/2, 31)
        for i in range(8):
            a = i*pi/4+pi/8
            self.block(ellipse_points(17.4*cos(a), 17.4*sin(a), 1.1, 1.1, 8), "#4a3a34", 3, .4)
            self.dot(17.4*cos(a), 17.4*sin(a), .7, "#f0862e")
        self.crowd(0, 16, 9, 2, 14)

    def column(self):
        stone = lit(mix(self.style.stone, self.mood.paper, .45), .2)
        court = rect(0, 0, 28, 28)
        self.ground(court, stone)
        self.paving(court, stone)
        self.plinth(rect(0, 0, 15, 15), 3)
        self.plinth(rect(0, 0, 11, 11), 8, .42)
        self.block(ellipse_points(0, 0, 4.9, 4.9, 20), lit(stone, .3), 36, .9)
        for k, r in enumerate((4.2, 3.5, 2.8)):         # the frieze, winding upward
            spiral = [(r*(1-.10*t/20)*cos(t*pi/10+k), r*(1-.10*t/20)*sin(t*pi/10+k)) for t in range(21)]
            self.line(spiral, mix(stone, INK, .4), .4)
        self.dot(0, 0, 2.3, INK)
        self.dot(0, 0, 1.9, GOLD)
        for side in (-1, 1):                            # Victory's wings
            wing = [(side*.8, -.6), (side*4.0, -2.2), (side*4.6, -.4), (side*1.2, 1.1)]
            self.height_pen.polygon(self.pixels(wing), fill=244)
            self.poly(wing, lit(GOLD, .25), INK, .4)
        self.dot(0, 0, 1.0, lit(GOLD, .5))
        for x in (-10.6, 10.6):
            for y in (-10.6, 10.6):
                self.block(rect(x, y, 3.2, 3.2), lit(stone, .3), 3, .5)
                self.dot(x, y, 1.0, self.cast()[0])
        self.crowd(0, 11.5, 7, 1.2, 7)

    def fountain(self):
        stone = lit(mix(self.style.stone, self.mood.paper, .4), .25)
        deep, shallow = self.mood.deep, self.mood.shallow
        white = mix(shallow, (255, 255, 255), .75)
        self.ground(ellipse_points(0, 0, 19, 16, 36), mix(stone, INK, .05), INK, .7)
        self.block(ellipse_points(0, 0, 16.4, 13.6, 32), stone, 2.6, .8)
        self.oval(0, 0, 14.6, 11.8, mix(shallow, deep, .35), INK, 32, .6)
        for k in (.84, .66):
            self.oval(0, 0, 14.6*k, 11.8*k, None, mix(shallow, (255, 255, 255), .5), 30, .35)
        for i in range(8):                              # bronze sea beasts, each spitting toward the middle
            a = i*pi/4+pi/8
            x, y = 12.4*cos(a), 9.8*sin(a)
            self.block(ellipse_points(x, y, 1.5, 1.5, 9), self.cast()[0], 4.5, .5)
            self.line([(x*.9, y*.9), (x*.58, y*.58-1.2), (x*.42, y*.42)], white, .7)
        self.block(ellipse_points(0, 0, 5.8, 4.9, 20), lit(stone, .2), 6, .7)
        self.oval(0, 0, 4.8, 3.9, mix(shallow, deep, .12), INK, 18, .5)
        self.block(ellipse_points(0, 0, 2.2, 1.9, 12), lit(stone, .4), 10, .5)
        for i in range(12):
            a = i*pi/6
            self.line([(.7*cos(a), .6*sin(a)), (3.6*cos(a), 3.0*sin(a))], white, .55)
        self.dot(0, 0, 1.2, (255, 255, 255))
        self.crowd(0, 14.8, 13, .9, 15)

    def obelisks(self):
        stone = lit(mix(self.style.stone, self.mood.paper, .45), .15)
        court = rect(0, 0, 40, 22)
        self.ground(court, stone)
        self.paving(court, stone)
        for x in (-13, 13):
            self.plinth(rect(x, 0, 10, 10), 3)
            self.plinth(rect(x, 0, 7.4, 7.4), 6, .42)
            self.block(rect(x, 0, 4.8, 4.8), mix("#c98d72", self.style.stone, .3), 36, .8)
            for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                self.line([(x, 0), (x+a*2.4, b*2.4)], INK, .35)
            self.poly(rect(x, 0, 2.5, 2.5, pi/4), GOLD, INK, .45)
            self.dot(x-.4, -.4, .5, "#fff3c4")
        self.plinth(rect(0, 0, 9.5, 6.4), 3)
        self.great_beast(0, 0, 2.3, 3, pi/2, None, 5)
        self.crowd(0, 8.6, 16, 1.2, 9)

    def rider(self):
        stone = lit(mix(self.style.stone, self.mood.paper, .45), .2)
        metal = self.cast()[0]
        self.ground(ellipse_points(0, 0, 15, 13, 32), stone, INK, .7)
        green = mix(self.mood.paper, self.foliage(), .55)
        for i in range(4):                              # flower beds around the base
            a = pi/4+i*pi/2
            self.oval(9.8*cos(a), 8.6*sin(a), 3.0, 2.5, green, INK, 14, .4)
            for k in range(6):
                b = k*pi/3
                self.dot(9.8*cos(a)+1.6*cos(b), 8.6*sin(a)+1.3*sin(b), .55, ("#c9503e", "#e8c04e", "#efe6d2")[k % 3])
        self.plinth(rect(0, 0, 17, 9), 3)
        self.plinth(rect(0, 0, 14.4, 6.8), 8, .42)

        def part(points, tone):
            self.poly(points, tone, INK, .5)
        self.stand(2, 0, 5, 19, *HORSEMAN, spread=1.6)
        self.line([(4.6, .2), (7.4, 1.4), (8.0, .2)], INK, 1.5)                     # tail
        self.line([(4.6, .2), (7.4, 1.4), (8.0, .2)], mix(metal, INK, .3), .9)
        for side in (-1, 1):                            # forelegs in the air
            self.line([(-3.4, side*1.1), (-6.6, side*2.0)], INK, 1.5)
            self.line([(-3.4, side*1.1), (-6.6, side*2.0)], metal, .9)
        part(ellipse_points(.6, 0, 5.0, 2.2, 16), metal)
        part([(-3, -1.5), (-6.6, -.9), (-6.6, .9), (-3, 1.5)], mix(metal, INK, .14))
        part(ellipse_points(-7.6, 0, 1.9, 1.0, 10), lit(metal, .2))
        kept, self.silhouettes = self.silhouettes, []
        self.figure(1.1, 0, 1.95, 17, pi, 8, "sword")
        self.silhouettes = kept                         # horse and rider share one shadow
        self.crowd(0, 11, 8, .9, 8)

    def gardens(self):
        """Clipped hedges, a long pool, a pavilion and somebody's peacocks."""
        stone = lit(mix(self.style.stone, self.mood.paper, .5), .25)
        lawn = mix(self.mood.paper, self.foliage(), .62)
        hedge = mix("#4f7a45", self.foliage(), .5)
        self.ground(rect(0, 0, 58, 42), stone)
        self.wall_round(56, 40, 3, 10, 1.8)
        for x in (-18.5, 18.5):
            for y in (-10.5, 10.5):
                self.poly(rect(x, y, 15, 16), lawn, INK, .5)
                self.oval(x, y, 4.6, 4.6, stone, INK, 20, .4)
                for k in range(12):
                    a = k*pi/6
                    self.dot(x+6.1*cos(a), y+6.1*sin(a), .75, ("#c9503e", "#e8c04e", "#b06fae", "#efe6d2")[(k+(x > 0)) % 4])
                for a, b, w, h in ((0, -7.3, 15, 1.7), (0, 7.3, 15, 1.7), (-6.8, 0, 1.7, 16), (6.8, 0, 1.7, 16)):
                    self.block(rect(x+a, y+b, w, h), hedge, 2.6, .4)
                self.plant(x, y, 3.9, "leafy")
        self.block(rect(0, 3.5, 11, 25), lit(stone, .25), 1.4, .7)
        self.poly(rect(0, 3.5, 8.6, 22.6), mix(self.mood.shallow, self.mood.deep, .25), INK, .6)
        for y in (-3, 3.5, 10):
            for r in (1.9, 1.1):
                self.oval(0, y, r, r, None, mix(self.mood.shallow, (255, 255, 255), .65), 14, .35)
            self.dot(0, y, .6, (255, 255, 255))
        self.block(ellipse_points(0, -14, 6.4, 5.4, 8, pi/8), lit(stone, .3), 5)
        self.stacked = True
        self.dome(0, -14, 5.2, 4.6, mix(self.style.roofs[0], "#8fb0a8", .35), 5, 8)
        self.stacked = False
        for x, y, a in ((-8.6, 15, .4), (8.8, -3, 2.5), (-8.4, -4, 5.6)):
            fan = [(x, y)]+[(x+3.4*cos(a+t), y+3.4*sin(a+t)) for t in (-.8, -.4, 0, .4, .8)]
            self.poly(fan, "#2f8f8a", INK, .4)
            for t in (-.5, 0, .5):
                self.dot(x+2.6*cos(a+t), y+2.6*sin(a+t), .5, GOLD)
            self.dot(x, y, .9, "#2b56a6")
        self.crowd(0, 18, 8, .8, 6)
        for x, y in ((-26, -18), (26, -18), (-26, 18), (26, 18)):
            self.plant(x*.94, y*.9, 2.8, "leafy")

    # -- a god's own ground --------------------------------------------------
    def shrine(self):
        """A holy site: sacred trees, a lit altar and pilgrims. What stands in the middle depends on who built it."""
        f = self.fx
        stone = lit(mix(self.style.stone, self.mood.paper, .5), .3)
        lawn = mix(self.mood.paper, self.foliage(), .45)
        self.ground(ellipse_points(0, 0, 34, 27, 44), lawn, None)
        for x, y in ellipse_points(0, 0, 32.4, 25.6, 58):       # a low boundary of whitewashed stones
            if not (abs(x) < 5 and y > 0):
                self.block(ellipse_points(x, y, 1.15, 1.0, 7), CANVAS, 1.6, .35)
        path = [(0, 27), (0, 9)]
        self.line(path, stone, 6)
        for i in range(7):
            self.line([(-3, 26-i*2.6), (3, 26-i*2.6)], mix(stone, INK, .3), .3)
        self.oval(0, -3, 17.5, 14.5, stone, INK, 40, .6)
        self.oval(0, -3, 15.6, 12.8, None, GOLD, 40, .5)
        roof = self.style.roof
        if roof in ("steep", "round"):
            self.standing_stones(0, -3)
        elif roof == "leaf":
            self.sacred_tree(0, -3)
        elif roof == "cap":
            self.sacred_ring(0, -3)
        else:
            self.round_temple(0, -3, stone)
        self.block(rect(0, 12.5, 6.4, 4.2), lit(stone, .2), 3.4, .6)            # the altar
        for r, tone in ((1.7, "#d9591f"), (1.15, "#f7a531"), (.55, "#fff3c0")):
            self.dot(0, 12.4, r, tone)
        for i in range(9):
            a = pi*.14+i*pi*1.72/8+pi*.5
            x, y = 26*cos(a), 20*sin(a)
            self.plant(x, y, f.uniform(4.2, 5.4))
        for side in (-1, 1):                            # offerings, tripods and the pilgrims who brought them
            self.block(ellipse_points(side*7.4, 16, 1.4, 1.4, 9), self.cast()[0], 4, .5)
            self.dot(side*7.4, 16, .8, "#f0862e")
            for i in range(5):
                self.dot(side*(5+i*1.1), 20.4+(i % 2)*.9, .55, f.choice(("#c9503e", "#e8c04e", "#efe6d2", "#b06fae")))
        for i in range(8):
            self.person(f.uniform(-1.8, 1.8), 16.4+i*1.35)
        self.crowd(-13, 12, 5, 2.4, 6)
        self.crowd(13, 12, 5, 2.4, 6)

    def round_temple(self, x, y, stone):
        for r in (12.4, 11):
            self.stacked = r < 12
            self.block(ellipse_points(x, y, r, r*.86, 32), stone, 1.6, .5)
        self.stacked = True
        for i in range(16):
            a = i*pi/8
            self.block(ellipse_points(x+9.4*cos(a), y+8.1*sin(a), 1.15, 1.15, 9), CANVAS, 9, .4)
        self.block(ellipse_points(x, y, 8.2, 7.0, 28), lit(stone, .2), 10, .6)
        self.dome(x, y, 7.4, 6.3, mix(self.style.roofs[0], GOLD, .55), 6, 14)
        self.stacked = False

    def standing_stones(self, x, y):
        rock = mix(self.style.stone, "#8e9298", .55)
        for i in range(11):
            a = i*2*pi/11-pi/2
            self.block(rect(x+12*cos(a), y+9.8*sin(a), 3.6, 2.3, a+pi/2), lit(rock, .12*(i % 3)), 10+i % 3*2, .7)
        for i in (0, 4, 7):                             # a few still carry their lintels
            a = (i+.5)*2*pi/11-pi/2
            self.height_pen.polygon(self.pixels(rect(x+12*cos(a), y+9.8*sin(a), 7.4, 2.4, a+pi/2)), fill=90)
            self.poly(rect(x+12*cos(a), y+9.8*sin(a), 7.4, 2.4, a+pi/2), lit(rock, .3), INK, .6)
        self.block(rect(x, y, 4.2, 3.4, .3), lit(rock, .2), 16, .8)
        self.oval(x, y, 7.4, 6.2, None, GOLD, 30, .5)
        for i in range(6):
            a = i*pi/3
            self.dot(x+7.4*cos(a), y+6.2*sin(a), .7, "#f0862e")

    def sacred_tree(self, x, y):
        for i in range(8):                              # roots older than the paving
            a = i*pi/4+.2
            path = [(x+4*cos(a), y+4*sin(a)), (x+10*cos(a+.18), y+9*sin(a+.18)), (x+14*cos(a), y+12*sin(a))]
            self.line(path, INK, 1.9)
            self.line(path, WOOD, 1.2)
        self.plant(x, y, 11.5, "leafy")
        for i in range(16):
            a, r = i*2.4, 2.2+i*.55
            self.dot(x+r*cos(a), y+r*.9*sin(a), .75, GOLD if i % 3 else "#f4ead0")

    def sacred_ring(self, x, y):
        for i in range(9):
            a = i*2*pi/9
            self.plant(x+12*cos(a), y+9.8*sin(a), 3.4, "cap")
        self.plant(x, y, 8.6, "cap")
        self.oval(x, y, 9.6, 8.0, None, GOLD, 30, .5)
