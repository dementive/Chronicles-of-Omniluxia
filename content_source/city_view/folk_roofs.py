"""Six peoples' ways of keeping the rain out, for the styles in cultural_styles.py.

jetty    Werhen towns: steep tiled gables over timber framing, with dormers looking into the lane
saddle   the wet south: thatch on posts, the ridge riding up at both ends
nurago   Orcish isles: drystone rounds, and the great ones are towers that lean inward as they climb
cupola   Zinduid and Zaraken: a parapet round a flat roof, and a dome on it for the hot air
hearth   Gnomes: turf laid over the house and its one fire, whose glow shows through the smoke hole
hull     sea giants: a boat turned over, keel to the sky
"""
from math import cos, pi, sin

from sunlit_ink_tools import INK, ellipse_points, lit, mix

THATCH, PLASTER, GLAZE = "#c9a566", "#eadcbc", ("#5f9aa0", "#4d8791", "#d9c08a")


FOLK_ROOFS = ("jetty", "saddle", "nurago", "cupola", "hearth", "hull")


class FolkRoofs:
    """Mixed into SunlitInk. Every roof gets p(u, v), which turns house coordinates into plan ones."""

    def _rise(self, points, height):
        """Lift to a height above the ground the house stands on, however much of it is already up."""
        self.height_pen.polygon(self.pixels(points), fill=min(255, round((self.footing+height)*6)))

    def _jetty_roof(self, p, x, y, w, h, base, tall, large):
        f = self.fx
        self.footing = self.height_at(x, y) if self.stacked else 0
        flip = h > w                                    # the ridge runs the long way
        if flip:
            q, w, h = p, h, w
            p = lambda u, v: q(-v, u)
        beam = mix(INK, base, .15)
        body = [p(-w/2, -h/2), p(w/2, -h/2), p(w/2, h/2), p(-w/2, h/2)]
        self._rise(body, tall*.55)
        self.poly(body, mix(PLASTER, self.mood.paper, .25), INK, .6)
        for side in (-1, 1):                            # framing shows at the gable ends, under the overhang
            u = side*(w/2-.7)
            for i in range(-2, 3):
                self.line([p(u-side*.5, h*.19*i), p(u+side*.7, h*.19*i)], beam, .4)
        a, r = w/2-1.3, w/2-1.3
        roof = [p(-a, -h/2), p(a, -h/2), p(a, h/2), p(-a, h/2)]
        steps = 5
        for i in range(steps):                          # a true slope, so the ridge throws the longer shadow
            t = i/steps
            self._rise([p(-a, -h/2*(1-t)), p(a, -h/2*(1-t)), p(a, h/2*(1-t)), p(-a, h/2*(1-t))], tall*(.6+.4*(i+1)/steps))
        for side in (-1, 1):
            k = self.facing(*p(0, 0), *p(0, side*h))
            tone = lit(base, k*(.60 if k > 0 else .60))
            self.poly([p(-r, 0), p(r, 0), p(a, side*h/2), p(-a, side*h/2)], tone)
            courses = max(2, int(h*.5/1.5))
            for i in range(1, courses):
                v, u = side*h*.5*i/courses, -a+f.uniform(.2, 1.4)
                while u < a-.4:
                    end = min(a-.3, u+f.uniform(1.3, 3.6))
                    self.line([p(u, v), p(end, v)], mix(tone, INK, .40), .28)
                    u = end+f.uniform(.3, 1.2)
            room = int(a*2/(8.5 if not large else 9.5))
            for i in range(room):                       # dormers: a little gable with a lit window
                if f.random() < (.42 if not large else .8):
                    u, v = -a+(i+.5)*a*2/room, side*h*.27
                    s = min(2.5, h*.17)
                    self.poly([p(u-s, v+side*s*1.15), p(u-s, v-side*s*.4), p(u, v-side*s*1.5), p(u+s, v-side*s*.4), p(u+s, v+side*s*1.15)],
                              lit(tone, .20), INK, .4)
                    self.line([p(u, v-side*s*1.5), p(u, v+side*s*1.1)], INK, .32)
                    self.poly([p(u-s*.8, v+side*s*1.2), p(u+s*.8, v+side*s*1.2), p(u+s*.8, v+side*(s*1.2+.8)), p(u-s*.8, v+side*(s*1.2+.8))],
                              PLASTER, INK, .3)
        self.line([p(-r-.4, 0), p(r+.4, 0)], INK, .85)
        self.poly(roof, None, INK, .8)
        if f.random() < .5:
            u = f.uniform(-a, a)*.7
            spot = p(u, h*.13)
            stack = ellipse_points(*spot, 1.25, 1.25, 4, pi/4)
            self._rise(stack, tall+4)
            self.poly(stack, "#a4604a", INK, .45)
            if f.random() < .14:
                self.smoke.append(self.point(*spot))

    def _saddle_roof(self, p, x, y, w, h, base, tall, large):
        f = self.fx
        self.footing = self.height_at(x, y) if self.stacked else 0
        if h > w:
            q, w, h = p, h, w
            p = lambda u, v: q(-v, u)
        straw = mix(base, THATCH, .45)
        deck = [p(-w*.47, -h*.55), p(w*.47, -h*.55), p(w*.47, h*.55), p(-w*.47, h*.55)]
        self._rise(deck, 2)
        self.poly(deck, mix("#a98a62", self.mood.paper, .3), INK, .5)
        reach, eave = w*.60, w*.42
        for i in range(6):
            t = i/6
            self._rise([p(-reach*(.72+.28*t), 0), p(-eave, -h/2*(1-t)), p(eave, -h/2*(1-t)), p(reach*(.72+.28*t), 0),
                       p(eave, h/2*(1-t)), p(-eave, h/2*(1-t))], tall*(.45+.65*(i+1)/6))
        for side in (-1, 1):
            k = self.facing(*p(0, 0), *p(0, side*h))
            tone = lit(straw, k*(.55 if k > 0 else .60))
            sag = [p(reach*(1-2*i/8), side*.0) for i in range(9)]
            self.poly([*sag, p(-eave, side*h/2), p(eave, side*h/2)], tone)
            count = max(5, int(w*.75))
            for i in range(count):                      # thatch falls from the ridge
                t = -1+2*(i+f.uniform(.2, .8))/count
                lo, hi = f.uniform(.05, .35), f.uniform(.55, .98)
                self.line([p(t*(reach+(eave-reach)*lo), side*h/2*lo), p(t*(reach+(eave-reach)*hi), side*h/2*hi)], mix(tone, INK, .32), .26)
            self.line([p(t*eave/8*1.0, side*h/2*.62) for t in range(-8, 9)], mix(tone, INK, .45), .3)
        self.poly([p(-reach, 0), p(-eave, -h/2), p(eave, -h/2), p(reach, 0), p(eave, h/2), p(-eave, h/2)], None, INK, .7)
        self.line([p(-reach, 0), p(reach, 0)], mix(straw, INK, .75), 1.0 if not large else 1.5)
        for i in range(-3, 4):
            self.line([p(i*w*.13, -h*.05), p(i*w*.13, h*.05)], mix(straw, INK, .7), .4)
        for side in (-1, 1):                            # crossed poles at either end of the ridge
            for turn in (-1, 1):
                self.line([p(side*(reach-1), 0), p(side*(reach+1.5), turn*1.3)], INK, .45)

    def _nurago_roof(self, p, x, y, w, h, base, tall, large):
        f = self.fx
        self.footing = self.height_at(x, y) if self.stacked else 0
        stone = mix(self.style.stone, self.mood.paper, .16)
        if large:
            along, r = max(w, h), min(w, h)*.60
            turn = w >= h
            ends = [s*(along/2-r*.62) for s in ((-1, 1) if along > r*3 else ())]
            for s in ends:
                self._tower_of_stones(*(p(s, 0) if turn else p(0, s)), r*.66, tall*1.0, stone, base)
            self._tower_of_stones(*p(0, 0), r*1.02, tall*1.55, stone, base)
            return
        r = (w*h)**.5*.545
        cx, cy = p(0, 0)
        ring = ellipse_points(cx, cy, r, r*.97, 14, f.uniform(0, 1))
        self._rise(ring, tall*.62)
        self.poly(ring, lit(stone, .18), INK, .8)
        for a, b in ring:                               # wall tops, stone by stone
            self.line([(cx+(a-cx)*.80, cy+(b-cy)*.80), (a, b)], mix(stone, INK, .45), .35)
        if f.random() < .16:                            # a few keep the roof open, and dry their nets in it
            self._rise(ellipse_points(cx, cy, r*.76, r*.74, 14), 1)
            self.oval(cx, cy, r*.76, r*.74, mix(self.mood.paper, INK, .35), INK, 14, .5)
            return
        stacked, self.stacked = self.stacked, True
        self.cone(ellipse_points(cx, cy, r*.80, r*.78, 12), base, tall*.5, ribs=r > 5)
        self.stacked = stacked
        self.dot(cx, cy, max(.5, r*.12), INK)

    def _tower_of_stones(self, x, y, r, height, stone, base):
        """Courses of great blocks, each ring set in from the one below, round a dark way up."""
        f = self.fx
        floor = self.height_at(x, y) if self.stacked else 0
        for i, k in enumerate((1, .88, .76, .64)):
            ring = ellipse_points(x, y, r*k, r*k*.98, 22, i*.14)
            self.height_pen.polygon(self.pixels(ring), fill=min(255, round((floor+height*(.62+.127*i))*6)))
            for j, (a, b) in enumerate(zip(ring, ring[1:]+ring[:1])):
                m = (a[0]+b[0])/2, (a[1]+b[1])/2
                g = self.facing(x, y, *m)
                self.poly([(x, y), a, b], lit(stone, g*(.42 if g > 0 else .46)+f.uniform(-.05, .07)+i*.03))
                self.line([(x+(a[0]-x)*.87, y+(a[1]-y)*.87), a], mix(stone, INK, .55), .34)
            self.poly(ring, None, INK, .55 if i else .95)
        top = ellipse_points(x, y, r*.53, r*.52, 18)
        self.poly(top, lit(stone, .34), INK, .5)
        self.height_pen.polygon(self.pixels(ellipse_points(x, y, r*.24, r*.23, 12)), fill=min(255, round((floor+height*.5)*6)))
        self.oval(x, y, r*.24, r*.23, INK, None, 12)
        self.oval(x, y, r*.11, r*.10, mix("#e8823a", base, .2), None, 8)      # the Flame is kept at the bottom

    def _cupola_roof(self, p, x, y, w, h, base, tall, large):
        f = self.fx
        self.footing = self.height_at(x, y) if self.stacked else 0
        wall = lit(mix(base, self.mood.paper, .18), .1)
        a, b, c, d = (-w/2, -h/2), (w/2, -h/2), (w/2, h/2), (-w/2, h/2)
        outline = [p(*q) for q in (a, b, c, d)]
        self._rise(outline, tall)
        self.poly(outline, lit(wall, .26), INK, .85)
        inner = [p(u*(1-1.7/w), v*(1-1.7/h)) for u, v in (a, b, c, d)]
        self._rise(inner, tall*.88)
        self.poly(inner, lit(wall, -.08), mix(wall, INK, .6), .45)
        r = min(w, h)
        if large:
            glaze = f.choice(GLAZE[:2])
            spots = [(0, 0, r*.40, glaze)]
            if max(w, h) > r*1.5:
                turn = w >= h
                for s in (-1, 1):
                    u = s*(max(w, h)/2-r*.29)
                    spots.append(((u, 0) if turn else (0, u))+(r*.23, base))
            else:
                spots += [(sx*w*.36, sy*h*.36, r*.12, base) for sx in (-1, 1) for sy in (-1, 1)]
            stacked, self.stacked = self.stacked, True
            for u, v, q, color in spots:
                self.block(ellipse_points(*p(u, v), q*1.1, q*1.07, 8, pi/8), lit(wall, .2), 1.6, .5)
                self.dome(*p(u, v), q, q*.96, mix(color, self.mood.paper, .1), q*.95, 10 if q > 4 else 6, "#e8c25e" if q > 4 else None)
            self.stacked = stacked
            return
        kind = f.random()
        if kind < .62 or w < 8:
            count = 2 if max(w, h) > r*1.55 and f.random() < .7 else 1
            color = f.choice(GLAZE) if f.random() < .11 else lit(base, f.uniform(.05, .25))
            for i in range(count):
                s = (i-(count-1)/2)*max(w, h)*.47
                self._little_dome(*(p(s, 0) if w >= h else p(0, s)), r*(.37 if count == 1 else .31), color, tall)
        elif kind < .84:                                # a well of shade in the middle of the house
            court = [p(u*.46, v*.46) for u, v in (a, b, c, d)]
            self._rise(court, 0)
            self.poly(court, mix(self.mood.paper, INK, .12), INK, .55)
            self.dot(*p(0, 0), r*.10, mix(self.style.green, (110, 140, 70), .5))
        else:
            cloth = f.choice(("#b5533c", "#56708a", "#c99a3f"))
            for i in range(4):
                self.poly([p(-w*.34+i*w*.1, -h*.3), p(-w*.24+i*w*.1, -h*.3), p(-w*.24+i*w*.1, h*.14), p(-w*.34+i*w*.1, h*.14)],
                          (244, 230, 198) if i % 2 else cloth)

    def _little_dome(self, x, y, r, color, tall):
        """dome() for a house: three tones and a ring, since a town has six hundred of them."""
        a, mirror = self.style.angle, self.style.mirror
        sx, sy = (-.76*cos(a)-.65*sin(a))*mirror, .76*sin(a)-.65*cos(a)
        for i in range(4):
            t = i/4
            self._rise(ellipse_points(x, y, r*(1-t), r*(1-t), 16), tall+r*(.35+.6*(1-(1-t)**2)**.5))
        for t, light in ((0, -.30), (.24, -.05), (.48, .22), (.72, .5)):
            self.oval(x+sx*r*.46*t, y+sy*r*.46*t, r*(1-t*.92), r*(1-t*.92), lit(color, light), None, 18)
        self.oval(x, y, r, r, None, INK, 18, .6)
        self.dot(x+sx*r*.14, y+sy*r*.14, max(.35, r*.10), INK)

    def _hearth_roof(self, p, x, y, w, h, base, tall, large):
        f = self.fx
        self.footing = self.height_at(x, y) if self.stacked else 0
        turf = mix(base, self.style.green, .35)
        n = 26 if large else 16
        def mound(k):
            out = []
            for i in range(n):
                a = 2*pi*i/n
                c, s = cos(a), sin(a)
                out.append(p(w*.55*k*abs(c)**.75*(1 if c > 0 else -1), h*.56*k*abs(s)**.75*(1 if s > 0 else -1)))
            return out
        porch = f.choice((-1, 1))
        door = [p(porch*w*.30-1.5, h*.42), p(porch*w*.30+1.5, h*.42), p(porch*w*.30+1.5, h*.74), p(porch*w*.30-1.5, h*.74)]
        self._rise(door, tall*.4)
        self.poly(door, "#8f6f4e", INK, .5)
        stones = mound(1.05)
        self._rise(stones, tall*.25)
        self.poly(stones, lit(mix(self.style.stone, self.mood.paper, .2), .1), INK, .75)
        for i, k in enumerate((.94, .78, .60, .40)):
            ring = mound(k)
            self._rise(ring, tall*(.45+.17*i))
            for a, b in zip(ring, ring[1:]+ring[:1]):
                g = self.facing(*p(0, 0), (a[0]+b[0])/2, (a[1]+b[1])/2)
                self.poly([p(0, 0), a, b], lit(turf, g*(.46 if g > 0 else .50)*(1-i*.17)+i*.045))
        for _ in range(int(w*h*(.10 if not large else .06))):          # grass, and what snow has not melted
            a, d = f.uniform(0, 2*pi), f.uniform(.35, .92)
            self.dot(*p(w*.53*d*cos(a), h*.53*d*sin(a)), f.uniform(.18, .4), mix(turf, f.choice((INK, "#f4f3e6")), .45))
        self.poly(mound(.94), None, mix(turf, INK, .8), .5)
        holes = [0] if not large or max(w, h) < min(w, h)*1.7 else [-.3, 0, .3]
        r = min(w, h)*(.115 if len(holes) == 1 else .10)
        for t in holes:
            cx, cy = p(t*w, 0) if w >= h else p(0, t*h)
            self.oval(cx, cy, r*1.7, r*1.7, lit(self.style.stone, .1), INK, 11, .45)
            self.oval(cx, cy, r, r, "#7a2f18", None, 10)
            self.oval(cx, cy, r*.72, r*.72, "#f0913a", None, 9)
            self.dot(cx, cy, r*.34, "#ffe39a")
            if f.random() < (.6 if large else .045):
                self.smoke.append(self.point(cx, cy))

    def _hull_roof(self, p, x, y, w, h, base, tall, large):
        f = self.fx
        self.footing = self.height_at(x, y) if self.stacked else 0
        if h > w:
            q, w, h = p, h, w
            p = lambda u, v: q(-v, u)
        half, beam = w*.56, h*.54
        def rail(k, side):
            return [p(half*(-1+i/6), side*beam*k*(1-abs(-1+i/6)**2.6)**.9) for i in range(13)]
        plinth = [p(-w*.42, -h*.5), p(w*.42, -h*.5), p(w*.42, h*.5), p(-w*.42, h*.5)]
        self._rise(plinth, tall*.35)
        self.poly(plinth, lit(mix(self.style.stone, self.mood.paper, .1), .3), INK, .6)
        for i in range(5):
            k = 1-i/5
            self._rise(rail(k, 1)+rail(k, -1)[::-1], tall*(.5+.62*(1-k**2)))
        for side in (-1, 1):
            g = self.facing(*p(0, 0), *p(0, side*h))
            strakes = (1, .8, .58, .34, 0)
            for outer, inner in zip(strakes, strakes[1:]):
                tone = lit(base, g*(.58 if g > 0 else .56)*(.55+.45*outer)+f.uniform(-.03, .03))
                self.poly(rail(outer, side)+rail(inner, side)[::-1], tone)
                self.line(rail(inner, side)[1:-1], mix(tone, INK, .5), .34)
        self.poly(rail(1, 1)+rail(1, -1)[::-1], None, INK, .8)
        self.line([p(-half-1.2, 0), p(half+1.2, 0)], INK, 1.5)
        self.line([p(-half-.9, 0), p(half+.9, 0)], lit(base, .45), .7)
        if large or f.random() < .10:                   # a pane of nacre let in beside the keel
            for u in ((-w*.24, 0, w*.24) if large else (0,)):
                self.oval(*p(u, -h*.16), 1.9, 1.5, "#dfe9e6", INK, 9, .4)
                self.dot(*p(u-.4, -h*.16-.3), .6, "#ffffff")
