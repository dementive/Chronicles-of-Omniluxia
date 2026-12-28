"""Redraw the inland fallback from its original wall, streets and destinations."""
from dataclasses import replace
import json
import re

from cultural_atlas import AtlasDrawing
from cultural_styles import STYLES
from sunlit_ink import SIZE


class InlandDrawing(AtlasDrawing):
    def __init__(self, source, districts):
        html = source.read_text(encoding="utf-8")
        self.original_wall = [self.local(point) for point in self.read_plan(html, "wall")]
        self.original_roads = [(width, [self.local(point) for point in path])
                               for width, path in self.read_plan(html, "streets")]
        base = next(style for style in STYLES if style.key == "arteonian")
        super().__init__(replace(base, key="inland", title="Inland atlas", plan="winding", angle=0), 70429)
        self.sites = {
            d.key: (*self.local(d.center), *d.radius,
                    d.label[0]-d.center[0], d.label[1]-d.center[1])
            for d in districts
        }

    @staticmethod
    def local(point):
        return point[0]-SIZE[0]//2, point[1]-SIZE[1]//2

    @staticmethod
    def read_plan(html, key):
        return json.loads(re.search(rf"const {key} = (\[[\s\S]*?\]);", html)[1])

    def boundary(self):
        return self.original_wall

    def street_plan(self):
        return self.original_roads

    def approach(self):
        return [self.local(point) for point in ((-10,474),(97,447),(183,419),(276,399))]

