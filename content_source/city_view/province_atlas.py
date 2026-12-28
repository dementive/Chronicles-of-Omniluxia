"""Ordinary cities: one people's town, standing on whatever ground the territory has."""
from math import cos, sin
from random import Random

from cultural_atlas import AtlasDrawing
from geography import HILLS
from mountain import Mountain
from outlines import SAME_WALLS


class ProvinceDrawing(Mountain, AtlasDrawing):
    """A coast or a mountain changes the country and the houses. The walls and streets stay those of the people."""
    def __init__(self, style, seed, regular=False):
        self.lie = HILLS.get(style.key)
        self.own = sum(map(ord, style.key)) if style.key in SAME_WALLS else 0
        super().__init__(style, seed, regular)
        if self.own:
            self.fx = Random(seed+self.own)
            self.yard_side = 1 if self.own % 2 else -1

    def ridges(self):
        super().ridges()
        if self.lie:
            self.ranges()

    def harbor_shore(self, y):
        if not self.own:
            return super().harbor_shore(y)
        phase = (self.own % 13-6)*.21
        return -430+(18+self.own % 5*6)*cos(y*.009+phase)+11*sin(y*.026-phase)

    def harbor_piers(self):
        if not self.own:
            return super().harbor_piers()
        rng = Random(self.own)
        return tuple((y+rng.randrange(-7, 8), rng.randrange(46, 86)) for y in ((-74, 0, 74), (-98, -48, 0, 56, 101), (-52, 0, 62, 104))[self.own % 3])
