"""Buildings laid over the city maps: their art, their place in the window and the scripts that raise them.

Cities of one architecture family share plots, so one widget serves many of them. Opening the map gives
each work the number of its plot in this city, or 0 if it was never built; the window shows that plot.
"""
from collections import defaultdict
from dataclasses import dataclass
from math import cos, sin

import cv2
import numpy as np
from PIL import Image

from city_life import gather
from city_life import localization as life_words
from city_life import variables as life_variables
from cultural_styles import STREET_ANGLES
import monuments
from landmarks import LANDMARKS
from ledger import Ledger
from lots import COVE_SIGNS, PX
from ruins import CHARRED, OLD_CITY, RUINED, holds_ruins, paint_ruins
from works import BUILDINGS, BY_KEY, LABELS, PLATES, TINTS, VISITED, turned, Cutout, cut_center, cut_size, family_of, family_styles

PREFIX = "omni_city_view_"
WORKS_DIR = "gfx/interface/omniluxia/city_view/works"
NEAR = 2                        # close-ups draw one pace as two window pixels
GOLD = (255, 214, 118)
METROPOLIS = "has_province_rank = city_metropolis"
SUBURBS = {"suburb_1": 20, "suburb_2": 40, "suburb_3": 60}      # population; matches the arrival texts
CAMERA = 72                     # close-ups stop on this grid
PLATE_LIFT = 3                  # paces a label dips into its plot

# One plain line for each building that has no window of its own.
BENEFITS = {
    "palace": "Keeps the nobles content, the state loyal and the streets quiet.",
    "forum": "Draws freemen, keeps them content and brings more food to market.",
    "temple": "Converts the city, pleases the faithful and steadies the state.",
    "theater": "Assimilates newcomers, pleases your own culture and steadies the state.",
    "camp": "Raises more manpower from the city.",
    "fortress": "Guards the city with a garrison and strong walls.",
    "school": "Educates nobles and mages, and civilizes the land around it.",
    "foundry": "Produces more goods and gets more work out of every hand.",
    "granary": "Stores food against sieges and bad harvests.",
    "tribunal": "Draws citizens, keeps them content and steadies the state.",
    "baths": "Keeps people content, quiets unrest and helps the city grow.",
    "treasury": "Collects more tax.",
    "mill": "Turns fewer hands into more goods, and keeps the workers content.",
    "slum": "Houses many more people, though few enjoy living there.",
    "earthworks": "Makes the city far harder to assault and costly to besiege.",
    "aqueduct": "Brings water for a larger population.",
    "port": "Opens trade routes, speeds shipbuilding and draws settlers.",
    "barracks": "Raises more manpower and keeps freemen content.",
    "estate": "Works the land hard for food and goods.",
    "mine": "Digs up more of the local goods.",
    "farms": "Feeds the province and produces more of the local goods.",
    "hillfort": "Shelters more people and keeps the tribes content.",
    "legation": "Assimilates locals quickly and draws settlers.",
}


def loc_name(work):
    return "hill_fort" if work == "hillfort" else BUILDINGS[work]


def plate_shift(key, lean):
    """How far a label sits from its plot's center, in paces. An aqueduct wears its label at the city end."""
    w, h = BY_KEY[key].lot
    along = {"aqueduct_left": (w/2-13, 0), "aqueduct_right": (13-w/2, 0),
             "aqueduct_up": (0, 13-h/2), "aqueduct_down": (0, h/2-13), **COVE_SIGNS}.get(key)
    x, y = along or (0, 0)
    return x*cos(lean)-y*sin(lean), x*sin(lean)+y*cos(lean)


@dataclass(frozen=True)
class Frame:
    """Window pixels from a plot's center to its button, and the label inside that button."""
    left: int
    top: int
    width: int
    height: int
    label: tuple                # x, y, width, height; empty for suburbs


def button_frame(work, key, lean=0):
    kind, shrink = BY_KEY[key], 1/PX
    cx, cy = cut_center(kind)
    across, down = cut_size(kind)
    box = (-cx, -cy, across-cx, down-cy)
    dx, dy = plate_shift(key, lean)
    lw, lh = LABELS[work]
    reach = 13 if key.startswith(("aqueduct", "cove")) else turned(kind.lot)[1]/2
    lx, ly = dx/PX-lw/2, (dy-reach+PLATE_LIFT)/PX-lh
    named = work in VISITED or work in PLATES
    x0, y0, x1, y1 = (v*shrink for v in box)
    if named:
        x0, y0, x1 = min(x0, lx-3), min(y0, ly-3), max(x1, lx+lw+3)
    x0, y0 = int(np.floor(x0)), int(np.floor(y0))
    width, height = -(-int(np.ceil(x1-x0))//4)*4, -(-int(np.ceil(y1-y0))//4)*4
    return Frame(x0, y0, width, height, (round(lx)-x0, round(ly)-y0, lw, lh) if named else ())


def plate_spot(work, key, lean=0):
    """Bottom middle of a name plate, in paces from the plot's center. The same place the overview wears its label."""
    frame = button_frame(work, key, lean)
    x, y, w, h = frame.label
    return (frame.left+x+w/2)*PX, (frame.top+y+h)*PX


def plate_type(work, text, width, visit, shown):
    """A close-up name plate. It hangs from its bottom middle and keeps its size at every zoom."""
    height, size, color = (24, 15, "0.98 0.86 0.59 1") if visit else (20, 13, "0.19 0.12 0.07 1")
    art = "name_plate_visit" if visit else "name_plate"
    return f'''	type city_plate_{work} = widget {{
		size = {{ {width} {height} }} widgetanchor = bottom|hcenter alwaystransparent = yes
		widget = {{
			size = {{ 100% 100% }} visible = "[{shown}]" alwaystransparent = yes
			icon = {{ size = {{ 100% 100% }} texture = "gfx/interface/omniluxia/city_view/{art}.dds" spriteType = Corneredtiled spriteborder = {{ 6 6 }} alwaystransparent = yes }}
			textbox = {{ size = {{ 100% 100% }} using = BaseFontM fontsize = {size} fontsize_min = {size-4} fontcolor = {{ {color} }} align = center|vcenter alwaystransparent = yes block "Name" {{ text = "{text}" }} }}
		}}
	}}
'''


def nine_slice(image, size, border=6):
    out = Image.new("RGBA", size)
    (w, h), (sw, sh), b = size, image.size, border
    for sx0, sx1, dx0, dx1 in ((0, b, 0, b), (b, sw-b, b, w-b), (sw-b, sw, w-b, w)):
        for sy0, sy1, dy0, dy1 in ((0, b, 0, b), (b, sh-b, b, h-b), (sh-b, sh, h-b, h)):
            out.paste(image.crop((sx0, sy0, sx1, sy1)).resize((dx1-dx0, dy1-dy0), Image.LANCZOS), (dx0, dy0))
    return out


def cream_plate(size, hot):
    w, h = size
    face = np.empty((h, w, 4), np.uint8)
    shade = np.linspace(5, -9, h)[:, None]
    for i, v in enumerate((250, 236, 198) if hot else (238, 222, 184)):
        face[..., i] = np.clip(v+shade, 0, 255)
    face[..., 3] = 246
    rim = (150, 96, 34) if hot else (92, 66, 40)
    face[[0, -1]], face[:, [0, -1]] = (*rim, 255), (*rim, 255)
    face[[0, 0, -1, -1], [0, -1, 0, -1]] = 0
    return Image.fromarray(face, "RGBA")


def halo(art, reach):
    """Warm light behind the solid parts of a cutout, and a little on them."""
    rgba = np.array(art)
    solid = cv2.threshold(rgba[..., 3], 205, 255, cv2.THRESH_BINARY)[1]
    solid = cv2.morphologyEx(solid, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*reach-1,)*2)
    rim = cv2.dilate(solid, kernel)
    glow = cv2.max(cv2.GaussianBlur(rim, (0, 0), reach*.62), cv2.multiply(cv2.GaussianBlur(cv2.dilate(
        solid, np.ones((3, 3), np.uint8)), (0, 0), .6), .95).astype(np.uint8))
    under = np.dstack([np.full_like(glow, v) for v in GOLD]+[glow])
    lit = rgba.copy()
    lit[..., :3] = np.clip(rgba[..., :3]*1.10+8, 0, 255)
    return Image.alpha_composite(Image.fromarray(under, "RGBA"), Image.fromarray(lit, "RGBA"))


def paint_works(root, wanted):
    """Write the overview button strip and the close-up art for each (family, work, cutout)."""
    styles = family_styles()
    sheet = Image.open(root/"gfx/interface/omniluxia/arena/ui_button.dds").convert("RGBA")
    red = [sheet.crop((i*200, 0, i*200+200, 200)) for i in (0, 1)]
    folder = root/WORKS_DIR
    folder.mkdir(parents=True, exist_ok=True)
    for family, work, key in sorted(wanted):
        cutout = Cutout(styles[family], BY_KEY[key]).draw_work()
        kind, frame = BY_KEY[key], button_frame(work, key, cutout.style.angle if key.startswith(LEANING) else 0)
        art = cutout.shrink(1/PX)
        plain = Image.new("RGBA", (frame.width, frame.height))
        corner = tuple(max(0, round(-middle/PX)-edge) for middle, edge in zip(cut_center(kind), (frame.left, frame.top)))
        plain.alpha_composite(art, corner)
        strip = Image.new("RGBA", (frame.width*2, frame.height))
        for i, image in enumerate((plain, halo(plain, 5))):
            if frame.label:
                x, y, w, h = frame.label
                plate = nine_slice(red[i], (w, h)) if work in VISITED else cream_plate((w, h), i)
                image.alpha_composite(plate, (x, y))
            strip.paste(image, (i*frame.width, 0))
        strip.save(folder/f"{family}_{work if key not in SHARED_ART else key}.dds", pixel_format="DXT5")
        near = cutout.shrink(NEAR)
        if work not in SUBURBS:
            pair = Image.new("RGBA", (near.width*2, near.height))
            pair.paste(near, (0, 0))
            pair.paste(halo(near, 11), (near.width, 0))
            near = pair
        near.save(folder/f"{family}_{key}_near.dds", pixel_format="DXT5")


def paint_all_ruins(root, wanted, towns):
    """The gutted twin of every building a sack can bring down."""
    (root/WORKS_DIR).mkdir(parents=True, exist_ok=True)
    paint_ruins(root, WORKS_DIR, wanted, family_styles(), halo, towns)


# These works pick their cutout to suit the site, so the file is named for the cutout.
SMOKE = {"foundry": (8, -8), "tavern": (0, -8), "shrine": (0, 10)}        # window pixels from the middle of the plot
LEANING = ("aqueduct", "cove")     # their labels sit off center, so they move with the lean
SHARED_ART = {"aqueduct_left", "aqueduct_right", "aqueduct_up", "aqueduct_down", "shipyard_left", "shipyard_right",
              "cove_left", "cove_right", "basin"}


SHEET = 2400, 1560              # window pixels of the city at close range
WIDE_CARDS = ("shrine", "wonder")


def share(x, y):
    """A place or size on the close-up as a share of the sheet, so it grows with the sheet while the view flies in."""
    return "{ "+" ".join(f"{100*v/whole+.0008:.4f}%" for v, whole in zip((x, y), SHEET))+" }"


def look_at(center):
    """Camera grid step that brings a point as near the middle of a close-up as the sheet allows."""
    return tuple(round(min(max(v*NEAR-half, 0), most)/CAMERA)
                 for v, half, most in zip(center, (480, 312), (1440, 936)))


class Townscape:
    def __init__(self, root, plans, styles, scenes):
        """plans: {atlas: {work: Lot}} in window order; styles: {atlas: Style}."""
        self.scenes = scenes
        self.plans, self.styles = plans, styles
        self.towns, self.town_of = {}, {}
        self.plots = defaultdict(dict)          # (town, work) -> {(cutout, center): number}
        for atlas, lots in plans.items():
            style = styles[atlas]
            town = (family_of(style), style.landscape if style.landscape in ("cavern", "caldera") else "")
            self.town_of[atlas] = self.towns.setdefault(town, len(self.towns)+1)
            for work, lot in lots.items():
                numbers = self.plots[self.town_of[atlas], work]
                numbers.setdefault((lot.key, lot.center), len(numbers)+1)
        self.leans = {family: STREET_ANGLES[style.roof] for family, style in family_styles().items()}
        self.works = [w for w in LABELS if any(w in lots for lots in plans.values())]
        self.families = {number: town for town, number in self.towns.items()}
        self.ledger = Ledger(root, self.works)
        # Every building opens a close-up. Places with a window of their own keep the numbers the scripts know.
        self.plain = [work for work in self.works if work not in VISITED and work not in SUBURBS]
        numbered = [*self.plain, "wonder"]
        self.focus = {**VISIT_IDS, **{work: i for i, work in enumerate(numbered, max(VISIT_IDS.values())+1)}}
        self.stroll = max(self.focus.values())+1        # looking around with no card open
        self.rubble = self.stroll+1                     # the card for a ruin
        self.hamlets = sorted({family_of(styles[a]) for a in plans if a.startswith("village")})

    def wanted(self):
        return {(self.families[town][0], work, key) for (town, work), numbers in self.plots.items() for key, _ in numbers}

    def underground(self):
        return [n for n, (_, scene) in self.families.items() if scene == "cavern"]

    def snowbound(self):
        return [n for n, (family, _) in self.families.items() if family in ("winter", "hearth")]

    # Window ---------------------------------------------------------------

    def kinds(self):
        """(work, cutout, family) for every button type; family only matters to aqueducts, whose label follows their lean."""
        return sorted({(work, key, self.families[town][0] if key.startswith(LEANING) else "")
                       for (town, work), numbers in self.plots.items() for key, _ in numbers})

    def types(self, equals):
        out = ['''	# A building on the map. Frame two carries its hover glow, so nothing extra runs while it waits.
	type city_plot = button {
		gfxtype = framedbuttongfx
		upframe = 1 overframe = 2 downframe = 2 disableframe = 1
	}

''']
        for work, key, family in self.kinds():
            frame = button_frame(work, key, self.leans[family] if family else 0)
            body = [f"size = {{ {frame.width} {frame.height} }} framesize = {{ {frame.width} {frame.height} }}", *self.behavior(work)]
            if work in SMOKE:
                body.append(self.smoke(frame, *SMOKE[work]))
            if frame.label:
                x, y, w, h = frame.label
                if work in VISITED:
                    for color, shown in (("0.98 0.86 0.59 1", equals(work, 1)), ("0.75 0.72 0.65 1", f"Not( {equals(work, 1)} )")):
                        body.append(f'''textbox = {{
	position = {{ {x} {y} }} size = {{ {w} {h} }}
	using = BaseFontM fontsize = 15 fontsize_min = 11
	fontcolor = {{ {color} }} align = center|vcenter
	text = "{PREFIX}{work}" visible = "[{shown}]" alwaystransparent = yes
}}''')
                else:
                    body.append(f'''textbox = {{
	position = {{ {x} {y} }} size = {{ {w} {h} }}
	using = BaseFontM fontsize = 12 fontsize_min = 9
	fontcolor = {{ 0.19 0.12 0.07 1 }} align = center|vcenter
	text = "{PREFIX}work_{work}" alwaystransparent = yes
}}''')
            out.append(f"\ttype city_plot_{key if key in SHARED_ART else work}{'_'*bool(family)+family} = city_plot {{\n")
            out.extend("\t\t"+line+"\n" for part in body for line in part.split("\n"))
            out.append("\t}\n")
        shown = f"Not( Player.MakeScope.Var('{PREFIX}names_off').IsSet )"
        for work in self.focus:
            if work in VISITED or work in PLATES:
                width = round(LABELS[work][0]*(1.06 if work in VISITED else 1.12))
                out.append(plate_type(work, PREFIX+work if work in VISITED else f"{PREFIX}work_{work}", width, work in VISITED, shown))
        for work in self.focus:
            out.append(f"\ttype city_near_{work} = city_plot {{\n")
            out.extend(f"\t\t{line}\n" for line in (*self.behavior(work), f'down = "[{equals("focus", self.focus[work])}]"'))
            if work in self.works and (work in VISITED or work in PLATES) and not self.wandering(work):
                (x, y), middle, whole = plate_spot(work, work), cut_center(BY_KEY[work]), cut_size(BY_KEY[work])
                out.append(f'\t\tblock "Plate" {{ city_plate_{work} = {{ position = {{ {100*(x+middle[0])/whole[0]:.3f}% {100*(y+middle[1])/whole[1]:.3f}% }} }} }}\n')
            out.append("\t}\n")
        return "".join(out)

    def wandering(self, work):
        """Whether a work's cutout, and so the place its name hangs, changes from plot to plot."""
        return any(key != work for (_, name), numbers in self.plots.items() if name == work for key, _ in numbers)

    def ruin_types(self, equals):
        """Ruins in both sizes: art that lights up under the pointer, and a column of smoke while the fire is recent."""
        smoking = equals("smoke", 1)

        def smoke(w, h, x, y):
            sway = lambda name, seconds, dx, alpha, after: (
                f'\t\t\tstate = {{ name = "{name}" duration = {seconds} animation = {{ position = {{ {x+dx} {y} }} }} '
                f'animation = {{ alpha = {alpha} }} bezier = {{ 0.4 0 0.6 1 }} next = "{after}" }}\n')
            return (f'\t\ticon = {{\n\t\t\tposition = {{ {x} {y} }} size = {{ {w} {h} }} texture = "{WORKS_DIR}/plume.dds" visible = "[{smoking}]" alwaystransparent = yes\n'
                    + sway("_show", .01, 0, .9, "lean") + sway("lean", 3.4, 4, .62, "back") + sway("back", 2.9, 0, .9, "lean") + "\t\t}\n")
        out = []
        for size, w, h in (("ruin", 60, 100), ("ruin_near", 150, 250)):
            for work in (*RUINED, "old_city"):
                act = lambda name: f"[GetScriptedGui('{PREFIX}{name}_{work}').Execute( GuiScope.SetRoot( Player.MakeScope ).End )]"
                out.append(f'''	type city_{size}_{work} = city_plot {{
		tooltip = "{PREFIX}ruin_{work}_tt" clicksound = "event:/SFX/UI/Generic/2.0/sfx_ui_button_primary"
		onclick = "{act("ruin")}" onrightclick = "{act("ruin_look")}"
''')
                middle = [n/2 for n in OLD_CITY[1]] if work == "old_city" else cut_center(BY_KEY["shipyard_left" if work == "port" else work])
                scale = NEAR if size == "ruin_near" else 1/PX
                out.append(smoke(w, h, round(middle[0]*scale-w*.22), round(middle[1]*scale-h*.9))+"\t}\n")
        for name, w, h in (("city_char", 48, 80), ("city_char_near", 120, 200)):
            out.append(f"\ttype {name} = icon {{\n\t\talwaystransparent = yes\n"
                       + smoke(w, h, round(24*(NEAR if h > 99 else 1/PX)-w*.22), round(20*(NEAR if h > 99 else 1/PX)-h*.9)) + "\t}\n")
        return "".join(out)

    def remains(self, equals, family, x, y, work, key, number, near):
        """What a plot shows after a fire: the ruin of its own building, or soot over the houses that fill it."""
        out, folder = [], WORKS_DIR
        scale, tail = (NEAR, "_near") if near else (1/PX, "")
        where = share if near else (lambda a, b: f"{{ {round(a)} {round(b)} }}")
        if holds_ruins(work, key):
            middle, paces = cut_center(BY_KEY[key]), cut_size(BY_KEY[key])
            w, h = (-(-round(n*scale)//4)*4 for n in paces)
            out.append(f'''		city_ruin{tail}_{work} = {{ position = {where((x-middle[0])*scale, (y-middle[1])*scale)} size = {where(w, h)} framesize = {{ {w} {h} }} texture = "{folder}/{family}_{key}_ruin{tail}.dds" visible = "[{equals(f"ruin_{work}", number)}]" }}
''')
        if work in CHARRED:
            w, h = (n*1.12 for n in BY_KEY[key].lot)
            out.append(f'''		city_char{tail} = {{ position = {where((x-w/2)*scale, (y-h/2)*scale)} size = {where(w*scale, h*scale)} texture = "{folder}/scorch_{number % 3+1}.dds" visible = "[{equals(f"char_{work}", number)}]" }}
''')
        return "".join(out)

    def behavior(self, work):
        """Tooltip and clicks shared by a building's two buttons, on the city map and up close."""
        if work in SUBURBS:
            return [f'tooltip = "{PREFIX}work_suburb_tt"']
        hint = (f"{PREFIX}{work}_{'tt' if work in ('folk', 'shrine', 'gate') else 'hint'}"
                if work in VISIT_IDS or work in self.ledger.works else f"{PREFIX}work_{work.split('_')[0]}_tt")
        act = lambda name: f"[GetScriptedGui('{PREFIX}{name}_{work}').Execute( GuiScope.SetRoot( Player.MakeScope ).End )]"
        tip = 'tooltipwidget = { city_wonder_tooltip = {} }' if work == "wonder" else f'tooltip = "{hint}"'
        return [tip, 'clicksound = "event:/SFX/UI/Generic/2.0/sfx_ui_button_primary"',
                f'onclick = "{act("focus")}"', f'onrightclick = "{act("look")}"']

    @staticmethod
    def smoke(frame, x, y):
        x, y = x-frame.left-8, y-frame.top-18
        return f'''icon = {{
	size = {{ 16 20 }} texture = "{WORKS_DIR}/smoke.dds" alwaystransparent = yes
	state = {{ name = "_show" duration = 0.01 animation = {{ position = {{ {x} {y} }} }} animation = {{ alpha = 0.75 }} bezier = {{ 0 0 1 1 }} next = "rise" }}
	state = {{ name = "rise" duration = 3.2 animation = {{ position = {{ {x+7} {y-15} }} }} animation = {{ alpha = 0 }} bezier = {{ 0.2 0.4 0.7 1 }} next = "again" }}
	state = {{ name = "again" duration = 0.01 animation = {{ position = {{ {x} {y} }} }} animation = {{ alpha = 0.75 }} bezier = {{ 0 0 1 1 }} next = "rise" }}
}}'''

    def layer(self, equals, near=False):
        """Every plot of every family. Only one family's group is awake at a time."""
        out = []
        for town, (family, scene) in self.families.items():
            plots = [(center[1], center[0], work, key, number)
                     for (t, work), numbers in self.plots.items() if t == town
                     for (key, center), number in numbers.items()]
            tint = f" color = {{ {TINTS[scene]} }}" if scene else ""
            out.append(f'''	widget = {{
		size = {{ 100% 100% }} visible = "[{equals('town', town)}]"
''')
            for y, x, work, key, number in sorted(plots):
                shown = equals(f"lot_{work}", number)
                out.append(self.remains(equals, family, x, y, work, key, number, near))
                name = key if key in SHARED_ART else work
                if near:
                    middle = cut_center(BY_KEY[key])
                    corner = share((x-middle[0])*NEAR, (y-middle[1])*NEAR)
                    width, height = (side*NEAR for side in cut_size(BY_KEY[key]))
                    head, frame = ((f"city_near_{work}", f" framesize = {{ {width} {height} }}") if work in self.focus
                                   else ("icon", " alwaystransparent = yes"))
                    out.append(f'''		{head} = {{ position = {corner} size = {share(width, height)} texture = "{WORKS_DIR}/{family}_{key}_near.dds"{frame}{tint} visible = "[{shown}]" }}
''')
                    if work in self.focus and (work in VISITED or work in PLATES) and self.wandering(work):
                        dx, dy = plate_spot(work, key, self.leans[family] if key.startswith(LEANING) else 0)
                        out.append(f'''		city_plate_{work} = {{ position = {share((x+dx)*NEAR, (y+dy)*NEAR)} visible = "[{shown}]" }}
''')
                else:
                    frame = button_frame(work, key, self.leans[family] if key.startswith(LEANING) else 0)
                    kind = f"{name}_{family}" if key.startswith(LEANING) else name
                    out.append(f'''		city_plot_{kind} = {{ position = {{ {round(x/PX)+frame.left} {round(y/PX)+frame.top} }} texture = "{WORKS_DIR}/{family}_{name}.dds"{tint} visible = "[{shown}]" }}
''')
            if family in self.hamlets:
                (x, y), paces = OLD_CITY
                scale, tail = (NEAR, "_near") if near else (1/PX, "")
                w, h = (-(-round(n*scale)//4)*4 for n in paces)
                spot = (x-paces[0]/2)*scale, (y-paces[1]/2)*scale
                box = (f"position = {share(*spot)} size = {share(w, h)}" if near
                       else f"position = {{ {round(spot[0])} {round(spot[1])} }} size = {{ {w} {h} }}")
                out.append(f'''		city_ruin{tail}_old_city = {{ {box} framesize = {{ {w} {h} }} texture = "{WORKS_DIR}/{family}_old_city{tail}.dds" visible = "[{equals("ruin_old_city", 1)}]" }}
''')
            out.append("\t}\n")
        return "".join(out)

    # Script ---------------------------------------------------------------

    def lay_out(self, index, seas):
        """Country effect: number every plot for the chosen atlas, then clear what was never built."""
        put = lambda name, value: f"set_variable = {{ name = {PREFIX}{name} value = {value} }}"
        out = [f"\n# Country scope, after the atlas is chosen. Buildings stand on numbered plots; 0 is an empty one.\n"
               f"{PREFIX}lay_out = {{\n\t{put('town', 0)}\n\t{put('sea', 0)}\n"]
        out.append("\tscope:omni_city_view_site = { if = { limit = { NOT = { has_variable = omni_city_unsettled } } omni_city_forget_spared = yes } }\n")
        out.extend(f"\t{put('lot_'+work, 0)}\n" for work in self.works)
        out.extend(f"\t{put(name, 0)}\n" for name in self.wreckage())
        out.append(self.scenes.clear())
        for i, (atlas, lots) in enumerate(self.plans.items()):
            test = (f"has_variable = {PREFIX}atlas var:{PREFIX}atlas = {index[atlas]}" if index[atlas]
                    else f"NOT = {{ has_variable = {PREFIX}atlas }}")
            out.append(f"\t{'else_if' if i else 'if'} = {{\n\t\tlimit = {{ {test} }}\n\t\t{put('town', self.town_of[atlas])}\n")
            if seas.get(atlas):
                out.append(f"\t\t{put('sea', seas[atlas])}\n")
            out.extend(f"\t\t{put('lot_'+work, self.plots[self.town_of[atlas], work][lot.key, lot.center])}\n"
                       for work, lot in lots.items())
            out.append(self.scenes.lay_out(atlas))
            out.append("\t}\n")
        for work in self.works:
            if work in SUBURBS:
                test = (f"NOT = {{ scope:omni_city_view_site = {{ OR = {{ total_population >= {SUBURBS[work]} {METROPOLIS} }} }} }}")
            elif work.split("_")[0] in LANDMARKS:
                test = f"NOT = {{ scope:omni_city_view_site = {{ {METROPOLIS} }} }}"
            elif work in VISITED:
                test = f"NOT = {{ has_variable = {PREFIX}{work} }}"
            else:
                test = f"NOT = {{ scope:omni_city_view_site = {{ has_building = {BUILDINGS[work]} }} }}"
            if work not in RUINED:
                out.append(f"\tif = {{ limit = {{ {test} }} {put('lot_'+work, 0)} }}\n")
                continue
            keep = lambda kind, flag: (f"\t\tif = {{ limit = {{ scope:omni_city_view_site = {{ has_variable = omni_{flag}_{work} }} }} "
                                       f"{put(f'{kind}_{work}', f'var:{PREFIX}lot_{work}')} }}\n")
            out.append(f"\tif = {{\n\t\tlimit = {{ {test} }}\n{keep('ruin', 'stood')}"
                       + (keep("char", "charred") if work in CHARRED else "")
                       + (f"\t\tif = {{ limit = {{ NOT = {{ var:{PREFIX}ruin_{work} = 0 }} }} {put('char_'+work, 0)} }}\n" if work in CHARRED else "")
                       + f"\t\t{put('lot_'+work, 0)}\n\t}}\n")
        village = " ".join(f"var:{PREFIX}atlas = {index[atlas]}" for atlas in self.plans if atlas.startswith("village"))
        out.append(f"\tif = {{ limit = {{ scope:omni_city_view_site = {{ has_variable = omni_city_smoking }} }} {put('smoke', 1)} }}\n"
                   f"\tif = {{\n\t\tlimit = {{ has_variable = {PREFIX}atlas OR = {{ {village} }} scope:omni_city_view_site = {{ has_variable = omni_city_razed }} }}\n"
                   f"\t\t{put('ruin_old_city', 1)}\n\t}}\n")
        out.append(self.ledger.count_levels())
        return "".join(out)+"}\n"

    def aim(self, index, spots):
        """Country effects that point the close-up at a building. spots: {work: {atlas: center}} for painted ones."""
        out = [f"\n# Country scope. Close-ups are one large map seen through a window; these choose where it looks.\n"
               f"{PREFIX}look = {{\n\tset_variable = {{ name = {PREFIX}camera_x value = $X$ }}\n"
               f"\tset_variable = {{ name = {PREFIX}camera_y value = $Y$ }}\n}}\n"]
        for work in self.focus:
            out.append(f"\n{PREFIX}aim_{work} = {{\n{self.ledger.weigh(work)}{gather(work)}\t{PREFIX}look_at_{work} = yes\n}}\n"
                       f"{PREFIX}look_at_{work} = {{\n")
            cases = defaultdict(list)
            for atlas, center in spots.get(work, {}).items():
                cases[self.view(work, center)].append(
                    f"has_variable = {PREFIX}atlas var:{PREFIX}atlas = {index[atlas]}" if index[atlas]
                    else f"NOT = {{ has_variable = {PREFIX}atlas }}")
            for (town, name), numbers in self.plots.items():
                if name == work:
                    for (key, center), number in numbers.items():
                        if key.startswith(LEANING):         # look at the end people use, not the middle of the span
                            dx, dy = plate_shift(key, self.leans[self.families[town][0]])
                            center = center[0]+dx, center[1]+dy
                        cases[self.view(work, center)].append(f"var:{PREFIX}town = {town} var:{PREFIX}lot_{work} = {number}")
            for i, (((x, y), aside), tests) in enumerate(sorted(cases.items())):
                joined = "\n".join(f"\t\t\tAND = {{ {test} }}" for test in tests)
                out.append(f"\t{'else_if' if i else 'if'} = {{\n\t\tlimit = {{ OR = {{\n{joined}\n\t\t}} }}\n"
                           f"\t\t{PREFIX}look = {{ X = {x} Y = {y} }}\n"
                           f"\t\tset_variable = {{ name = {PREFIX}card_right value = {aside} }}\n\t}}\n")
            out.append("}\n")
        return "".join(out)

    @staticmethod
    def view(work, center):
        """Camera step for a place, and whether its card must stand at the right to leave the place in sight."""
        if work not in WIDE_CARDS:
            look = look_at(center)
            return look, int(center[0]*NEAR-look[0]*CAMERA < 398)
        look = look_at((center[0]-75, center[1]-20))        # a wide, tall card covers the left
        return look, int(center[0]*NEAR-look[0]*CAMERA < 420)

    @staticmethod
    def wreckage():
        return ["smoke", "ruin_old_city", *(f"ruin_{work}" for work in RUINED), *(f"char_{work}" for work in CHARRED)]

    def variables(self):
        return ["ruin_name", *self.scenes.variables(), *monuments.VARIABLES, *self.wreckage(), "town", "sea", "camera_x", "camera_y", "card_right", "god", *life_variables(), *(f"lot_{work}" for work in self.works), *self.ledger.variables()]

    def localization(self):
        labels = {**self.ledger.localization(), **life_words()}
        for work in RUINED:
            name = f"${PREFIX}{work}$" if work in VISITED else f"${loc_name(work)}$"
            labels[f"ruin_{work}"] = name
            labels[f"ruin_{work}_tt"] = f"#T {name}#!  #R In ruins#!"
        labels["ruin_old_city"] = "The Old City"
        labels["ruin_old_city_tt"] = "#T The Old City#!  #R In ruins#!"
        for work in self.works:
            if work in SUBURBS:
                labels["work_suburb_tt"] = "#T Suburbs#!\\nThe city has outgrown its walls. New streets appear outside them as the population grows."
            elif work.split("_")[0] in LANDMARKS:
                pass                                    # monuments.py names these
            elif work not in VISITED:
                name = loc_name(work)
                labels[f"work_{work}"] = f"${name}$"
                labels[f"work_{work}_about"] = BENEFITS[work]
        labels.update(monuments.localization())
        labels.update(self.scenes.localization())
        return labels


VISIT_IDS = {"library": 1, "market": 2, "arena": 3, "tavern": 4, "guild": 5, "tower": 6, "folk": 7, "academy": 8, "gate": 9, "shrine": 10}
