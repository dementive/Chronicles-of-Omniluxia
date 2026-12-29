"""What is happening to the city today: an army round it, somebody else's garrison in it, or a feast in the meadow.

The art (scene_art.py) is the same for every people, since an army brings its own tents and a fair brings its own
booths. It lies on open ground kept for it outside each wall, on the main street, and at sea. Grounds are remembered
in grounds.json. Each picture has two versions, and neighbors on the lattice get different ones.
"""
from collections import defaultdict
import json
from math import cos, hypot, sin

import cv2
import numpy as np

from lots import HIGH, PX, WIDE, Hamlet, Survey
from scene_art import ART, BATTERY, FIELD, SAIL, TURNS, WORKS, Scene
from kyaxares import QUARTER_EDGE
from works import BY_KEY, cut_center, cut_size

PREFIX = "omni_city_view_"
SIEGE, HELD, HARVEST, FAIR, FEAST, MOURNING = range(1, 7)
WAYS = tuple(f"battery_{way}" for way in "nsew")
# Kind of ground: how many a city has, and which picture lies on it when.
GROUNDS = {
    "meadow": (1, {"camp": (SIEGE, HELD), "harvest": (HARVEST,), "fair": (FAIR,), "feast": (FEAST,), "vigil": (MOURNING,)}),
    "green": (1, {"horde": (SIEGE,), "games": (HARVEST,), "horses": (FAIR,), "picnic": (FEAST,)}),
    "common": (1, {"park": (SIEGE,), "threshing": (HARVEST,), "players": (FAIR,), "vigil": (FEAST,)}),
    "battery": (2, {way: (SIEGE,) for way in WAYS}),
    "street": (3, {"bunting": (HARVEST, FAIR, FEAST), "drapes": (MOURNING,)}),
    "sail": (2, {"warship": (SIEGE,)}),
}


def aimed(x, y):
    """The way a battery at this spot must face to hit the town in the middle of the sheet."""
    u, v = (x-WIDE/2)/WIDE, (y-HIGH/2)/HIGH
    return ("e" if u < 0 else "w") if abs(u) > abs(v) else ("s" if v < 0 else "n")


# -- finding room -------------------------------------------------------------

HILLY = ("pass", "forest_pass", "cliffs", "mountain_harbor", "caldera", "marble_pass", "alpine", "cavern")


def survey(drawings, lots, reuse):
    """{kind_n: sheet position} for one city, on open ground that no building plot uses."""
    for drawing in drawings:                            # only painting it tells where the mountains came out
        hilly = getattr(drawing, "lie", None) or drawing.style.landscape in HILLY
        if hilly or hasattr(drawing, "capital"):
            drawing.reserve(lots, BY_KEY)
        if hilly:
            drawing.draw_city()
    first, village = drawings[0], not hasattr(drawings[0], "outline") or hasattr(drawings[0], "profile")
    if not village:
        for drawing in drawings:
            drawing.grow()
    plan = Hamlet(first) if village else Survey(drawings, [])
    for work, lot in lots.items():
        plan.block(plan.taken, (*plan.straighten(lot.center), *BY_KEY[lot.key].lot), 255, 2)
    turn = np.float32([[plan.lean[0, 0], plan.lean[0, 1], 0], [plan.lean[1, 0], plan.lean[1, 1], 0]])
    turn[:, 2] = np.array((WIDE/2, HIGH/2))-turn[:, :2]@np.array((WIDE/2, HIGH/2))

    def flat(mask, empty=0):                            # from the town's own directions back to the sheet's
        return cv2.warpAffine(mask, turn, (WIDE, HIGH), flags=cv2.INTER_NEAREST, borderValue=empty)

    walls = np.zeros((HIGH, WIDE), np.uint8)
    for drawing in drawings:
        cv2.fillPoly(walls, [np.array([drawing.point(*p) for p in drawing.wall], np.float32).round().astype(np.int32)], 255)
    land, taken = flat(plan.land), flat(plan.taken)
    for drawing in drawings:
        for x, y, r in drawing.peaks:
            cv2.circle(land, tuple(round(v) for v in drawing.point(x, y)), round(r*1.1), 0, -1)
        edges = [quarter.edge for quarter in getattr(drawing, "outskirts", ())]
        if drawing.style.key == "kyaxares":
            edges.append(QUARTER_EDGE)
        for edge in edges:
            cv2.fillPoly(taken, [np.rint(edge).astype(np.int32)], 255)
    away = cv2.distanceTransform(255-walls, cv2.DIST_L2, 5)
    gx, gy = first.point(*first.sites["gate"][:2])
    found, used = {}, np.zeros((HIGH, WIDE), np.uint8)

    def share(mask, w, h):
        return cv2.boxFilter((mask > 0).astype(np.float32), -1, (round(w), round(h)), borderType=cv2.BORDER_CONSTANT)

    def put(kind, n, lot, wish, ground, need=.97, step=24, only=None, gap=14):
        w, h = lot
        good = (share(ground, w, h) >= need) & (share(taken, w, h) < .004) & (share(used, w+gap, h+gap) == 0)
        ys, xs = (v.ravel() for v in np.mgrid[step:HIGH-step:step, step:WIDE-step:step])
        keep = good[ys, xs] if only is None else good[ys, xs] & np.array([aimed(x, y) in only for x, y in zip(xs, ys)])
        xs, ys = xs[keep], ys[keep]
        if not len(xs):
            return False
        pool = reuse.setdefault(kind, {})
        score = wish(xs, ys)-np.array([pool.get((int(x), int(y)), 0) for x, y in zip(xs, ys)])
        i = int(np.argmin(score))
        spot = int(xs[i]), int(ys[i])
        pool[spot] = min(60, pool.get(spot, 24)+2)
        found[f"{kind}_{n}"] = spot
        cv2.rectangle(used, (int(spot[0]-w/2), int(spot[1]-h/2)), (int(spot[0]+w/2), int(spot[1]+h/2)), 255, -1)
        return True

    near = lambda pull, wall: lambda xs, ys: np.hypot(xs-gx, ys-gy)*pull+np.maximum(0, away[ys, xs]-60)*wall
    for need, step in ((.97, 24), (.93, 12), (.80, 12)):
        if put("meadow", 1, FIELD, near(.16, .3), land, need, step):
            break

    def apart(xs, ys):
        if not found:
            return near(-.05, .5)(xs, ys)
        gaps = np.min([np.hypot(xs-x, ys-y) for x, y in found.values()], 0)
        return np.maximum(0, away[ys, xs]-60)*.4-np.minimum(gaps, 700)*.34
    for kind in ("green", "common"):
        for need, step, gap in ((.97, 24, 190), (.95, 24, 90), (.93, 12, 40), (.88, 12, 14)):
            if put(kind, 1, FIELD, apart, land, need, step, gap=gap):
                break
    if village:
        return found
    for n in (1, 2):
        for need, step in ((.95, 24), (.88, 12)):
            wish = lambda xs, ys: away[ys, xs]*.9-(np.min([np.hypot(xs-x, ys-y) for x, y in found.values()], 0) if found else 0)*.10
            sides = ("ns", BATTERY), ("ew", BATTERY[::-1])
            if any(put("battery", n, lot, wish, land, need, step, only) for only, lot in (sides if (n+len(lots)) % 2 else sides[::-1])):
                break
    if first.harbor():
        sea = np.zeros((HIGH//10, WIDE//10), np.uint8)
        for j in range(HIGH//10):
            for i in range(WIDE//10):
                x, y = first.unturn(i*10+5, j*10+5)
                sea[j, i] = 255 if x < first.harbor_shore(y)-42 else 0
        sea = cv2.resize(sea, (WIDE, HIGH), interpolation=cv2.INTER_NEAREST)
        sea[:, :8] = sea[:, -8:] = 0
        for n, side in ((1, -1), (2, 1)):
            for lot in (SAIL, (52, 50)):
                if put("sail", n, lot, lambda xs, ys: np.abs(ys-gy-side*150)*.4, sea, .9, 12):
                    break
    # Three stretches of the main street with nothing standing in them.
    tracks = [np.array([drawing.point(*p) for p in drawing.road_curves()[0][1]]) for drawing in drawings]
    pool, n = reuse.setdefault("street", {}), 1
    spots = []
    for x in range(180, WIDE-180, 12):
        ys = [float(np.interp(x, *(t[np.argsort(t[:, 0])].T))) for t in tracks]
        y = round(np.mean(ys)/4)*4
        if max(abs(v-y) for v in ys) > 5 or walls[y, x-22] == 0 or walls[y, x+22] == 0:
            continue
        if taken[y-9:y+9, x-15:x+15].any() or (taken[y-22:y+22, x-13:x+13] > 0).mean() > .45:
            continue
        spots.append((x, y))
    for aim in (150, 300, 430):
        free = [s for s in spots if all(abs(s[0]-u) > 84 for u, _ in [v for k, v in found.items() if k.startswith("street")])]
        if free:
            best = min(free, key=lambda s: abs(abs(s[0]-gx)-aim)*.5-pool.get(s, 0))
            pool[best] = min(90, pool.get(best, 34)+3)
            found[f"street_{n}"] = best
            n += 1
    return found


def write_grounds(path, grounds):
    path.write_text("{\n"+",\n".join(f'"{key}": {json.dumps(spots)}' for key, spots in grounds.items())+"\n}\n",
                    encoding="utf-8", newline="\n")


def read_grounds(path):
    return {key: {k: tuple(v) for k, v in spots.items()} for key, spots in json.loads(path.read_text(encoding="utf-8")).items()}


# -- pictures, window and script ----------------------------------------------

def size_at(key, scale):
    return tuple(-(-round(n*scale)//4)*4 for n in cut_size(WORKS[key]))


def paint_scenes(folder):
    for key in ART:
        for turn in (0, 1):
            scene = Scene(key, turn)
            for name, scale in (("", 1/PX), ("_near", 2)):
                scene.shrink(scale).save(folder/f"scene_{key}_{turn}{name}.dds", pixel_format="DXT5")


def outdoors(spots):
    """(picture, version, spot) for every camp and fair the townsfolk must walk around. Nobody is out in a siege."""
    out = []
    for name, spot in spots.items():
        kind = name.rsplit("_", 1)[0]
        if kind in ("meadow", "green", "common"):
            arts, turn = Scenes.art_of(kind, spot)
            out += [(art, turn, spot) for art, days in arts.items() if days != (SIEGE,)]
    return out


class Scenes:
    def __init__(self, grounds):
        """grounds: {atlas: {kind_n: position}}. Cities that share a position share its number."""
        self.grounds, self.numbers = grounds, defaultdict(dict)
        for spots in grounds.values():
            for name, spot in spots.items():
                pool = self.numbers[name.rsplit("_", 1)[0]]
                pool.setdefault(spot, len(pool)+1)
        self.slots = [f"{kind}_{n}" for kind, (count, _) in GROUNDS.items() for n in range(1, count+1)]

    def variables(self):
        return ["scene", "rival", *self.slots]

    @staticmethod
    def art_of(kind, spot):
        """The pictures that can lie at this spot, and which of their two versions."""
        arts = GROUNDS[kind][1]
        if kind == "battery":
            way = "battery_"+aimed(*spot)
            arts = {way: arts[way]}
        return arts, (spot[0]//24+spot[1]//24) % 2

    def types(self, equals, has, folder, smoke):
        """One type for each kind of ground. It carries every picture that can lie there and shows today's."""
        any_of = lambda tests: tests[0] if len(tests) == 1 else f"Or( {tests[0]}, {any_of(tests[1:])} )"
        rival = f"Player.MakeScope.GetVariable('{PREFIX}rival').GetCountry.AccessCoatOfArms"
        variants = [(kind, "", arts) for kind, (_, arts) in GROUNDS.items() if kind != "battery"]
        variants += [("battery", way[-2:], {way: GROUNDS["battery"][1][way]}) for way in WAYS]
        out = []
        for tail in ("", "_near"):
            scale = 2 if tail else 1/PX
            for kind, way, arts in variants:
                for turn in (0, 1):
                    body = []
                    first = next(iter(arts))
                    for art, scenes in arts.items():
                        shown = any_of([equals("scene", n) for n in scenes])
                        body.append(f'\t\ticon = {{ size = {{ 100% 100% }} texture = "{folder}/scene_{art}_{turn}{tail}.dds" visible = "[{shown}]" alwaystransparent = yes }}\n')
                    if kind == "battery":
                        w, h = (150, 250) if tail else (60, 100)
                        a = TURNS[way[-1]]              # the fire where they heat the shot
                        x, y = ((middle+by)*scale for middle, by in zip(cut_center(WORKS[first]), (25*cos(a)-9*sin(a), 25*sin(a)+9*cos(a))))
                        body.append(smoke(w, h, round(x-w*.22), round(y-h*.9)))
                    if kind == "meadow":                # whose camp it is
                        cx, cy = (v*scale for v in cut_center(WORKS["camp"]))
                        side = 44 if tail else 22
                        test = f"And( {has('rival')}, {any_of([equals('scene', n) for n in arts['camp']])} )"
                        body.append(f'''		icon = {{
			position = {{ {round(cx-side/2+(-12 if turn else 12)*scale)} {round(cy-side*.7)} }} size = {{ {side} {side} }} visible = "[{test}]" alwaystransparent = yes
			texture = "[{rival}.GetTexture('(int32)56','(int32)56')]" frame = "[{rival}.GetFrame('(int32)56','(int32)56')]" framesize = {{ 56 56 }}
		}}
''')
                    w, h = size_at(first, scale)
                    fixed = "" if tail else f"\t\tsize = {{ {w} {h} }}\n"
                    out.append(f"\ttype city_scene_{kind}{way}_{turn}{tail} = widget {{\n{fixed}\t\talwaystransparent = yes\n{''.join(body)}\t}}\n")
        return "".join(out)

    def layer(self, equals, share, near=False):
        """Under the buildings and their labels. Asleep unless something is going on."""
        scale, tail, out = (2, "_near", []) if near else (1/PX, "", [])
        for kind, (count, _) in GROUNDS.items():
            for spot, number in self.numbers[kind].items():
                arts, turn = self.art_of(kind, spot)
                art = next(iter(arts))
                (cx, cy), size = cut_center(WORKS[art]), size_at(art, scale)
                shown = equals(f"{kind}_1", number)
                for n in range(2, count+1):
                    shown = f"Or( {shown}, {equals(f'{kind}_{n}', number)} )"
                left, top = (spot[0]-cx)*scale, (spot[1]-cy)*scale
                box = f"position = {share(left, top)} size = {share(*size)}" if near else f"position = {{ {round(left)} {round(top)} }}"
                way = art[-2:] if kind == "battery" else ""
                out.append(f'\t\tcity_scene_{kind}{way}_{turn}{tail} = {{ {box} visible = "[{shown}]" }}\n')
        awake = f"GreaterThan_CFixedPoint( Player.MakeScope.Var('{PREFIX}scene').GetValue, '(CFixedPoint)0' )"
        return f'\twidget = {{\n\t\tsize = {{ 100% 100% }} visible = "[{awake}]" alwaystransparent = yes\n{"".join(out)}\t}}\n'

    def lay_out(self, atlas):
        spots = self.grounds.get(atlas, {})
        return "".join(f"\t\tset_variable = {{ name = {PREFIX}{name} value = {self.numbers[name.rsplit('_', 1)[0]][spot]} }}\n"
                       for name, spot in spots.items())

    def clear(self):
        return "".join(f"\tset_variable = {{ name = {PREFIX}{name} value = 0 }}\n" for name in ("scene", *self.slots))

    @staticmethod
    def localization():
        """The notice under the map. A siege or a garrison has no festival to share it with."""
        rival = f"[Player.MakeScope.GetVariable('{PREFIX}rival').GetCountry.GetName]"
        return {
            "besieged": f"Besieged by {rival}", "besieged_alone": "Under siege",
            "besieged_tt": "#T Under Siege#!\\nThe gates are shut, and the besiegers have lit more fires than they have men to sit at them. "
                           "From the wall, everybody has counted the fires.\\n\\n#G No city keeps a festival with an army at its gate.#!",
            "occupied": f"Held by {rival}", "occupied_alone": "Under a foreign garrison",
            "occupied_tt": "#T Occupied#!\\nThe guards on the gate take their orders from another country. The old flag is folded in "
                           "somebody's linen chest, and half the street knows whose.\\n\\n#G No city keeps a festival under a foreign garrison.#!",
        }

    @staticmethod
    def script():
        """Country scope, after omni_festival_find has run for this visit."""
        put = lambda n: f"set_variable = {{ name = {PREFIX}scene value = {n} }}"
        feasts = "".join(f"\telse_if = {{\n\t\tlimit = {{ has_variable = omni_festival_kind var:omni_festival_kind = {kind} }}\n\t\t{put(scene)}\n\t}}\n"
                         for kind, scene in ((1, MOURNING), (2, HARVEST), (3, FAIR), (4, FEAST)))
        return f'''
# Country scope. What is going on in the city today: a siege, a foreign garrison, or a festival.
{PREFIX}set_scene = {{
	omni_arena_forget = {{ VAR = {PREFIX}rival }}
	clear_saved_scope = omni_city_view_rival
	if = {{
		limit = {{ scope:omni_city_view_site = {{ has_siege = yes }} }}
		{put(SIEGE)}
		scope:omni_city_view_site = {{
			controller = {{ save_scope_as = omni_city_view_holder }}
			random_unit_in_province = {{
				limit = {{
					is_army = yes
					unit_owner = {{ war_with = scope:omni_city_view_holder }}
				}}
				unit_owner = {{ save_scope_as = omni_city_view_rival }}
			}}
		}}
	}}
	else_if = {{
		limit = {{ scope:omni_city_view_site = {{ has_owner = yes NOT = {{ controller = owner }} }} }}
		{put(HELD)}
		scope:omni_city_view_site = {{ controller = {{ save_scope_as = omni_city_view_rival }} }}
	}}
{feasts}	if = {{
		limit = {{ exists = scope:omni_city_view_rival }}
		set_variable = {{ name = {PREFIX}rival value = scope:omni_city_view_rival }}
	}}
}}
'''
