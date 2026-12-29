"""Build the native Visit City window: its scripts, its maps and the buildings laid over them.

Each city is one painted map of streets and ordinary houses (cultural_atlas.py and friends). Every building a
territory can raise is a separate cutout (works.py) that the window lays over a plot kept for it (lots.py,
townscape.py) once the building exists. Cities of one architecture family share cutouts and, where they can,
plots, so the window stays small. Plots are remembered in plots.json.

    python build.py                 everything, several minutes
    python build.py --scripts       window, effects and text only; run it after editing building modifiers
    python build.py --only tiuban   repaint one map
    python build.py --named          repaint the capital, historic and wonder maps and update their scripts
    python build.py --survey tiuban --only tiuban     move one city's plots after its walls or land have changed
    python build.py --works         repaint the building cutouts, weather and cards
    python build.py --suburb-art    repaint just the population-based suburb cutouts
"""

from argparse import ArgumentParser
from dataclasses import dataclass
from functools import partial
import json
from math import dist
from pathlib import Path
import re
from textwrap import indent

from PIL import Image, ImageDraw

from capital_atlas import CapitalDrawing, SumKhayaDrawing
from province_atlas import ProvinceDrawing
from capital_profiles import CAPITALS
from historic_sites import CIVIC_SITES, HISTORIC_SITES, SUM_KHAYA
import monuments
from inland_drawing import InlandDrawing
from pedestrians import FRAMES, LOOKS, SOLIDS, pedestrian_asset, routes_for, save_solids
from village_atlas import VILLAGES, VillageDrawing
from lots import PX, Lot, Survey, plan_lots, plan_village
from sunlit_ink import SCALE
from wonder_sites import CAPITAL_WONDERS, WONDER_SITES
from city_life import CARD, deity_pictures, person, shared_effects
from townscape import (CAMERA, NEAR, SHEET, SUBURBS, VISIT_IDS, WORKS_DIR, Townscape, cream_plate, look_at, paint_all_ruins, paint_works,
                       plate_type, share)
from ruins import OLD_CITY, RUINED, memory
from weather import paint_weather
from scenes import HELD, MOURNING, SIEGE, Scenes, outdoors, paint_scenes, read_grounds, survey, write_grounds
from works import BUILDINGS, BY_KEY, VISITED, family_of

NAMED_ATLASES = (*CAPITALS, *HISTORIC_SITES, *WONDER_SITES, *CIVIC_SITES, SUM_KHAYA)
WONDER_LABELS = {
    **{c.style.key: CAPITAL_WONDERS[c.territory][0]
       for c in CAPITALS if c.territory in CAPITAL_WONDERS},
    **{c.style.key: c.landmark for c in WONDER_SITES},
    **{c.style.key: c.landmark for c in HISTORIC_SITES if c.territory in (2706, 4864)},
    "tiuban_rebuilt": "Etemenazari",
}
from cultural_styles import GEOGRAPHIES, STYLES
from outlines import SAME_WALLS

# Every culture has two maps with the same landmarks: a town that sprawled, and one laid out in a
# regular ring or square. A territory settles on one the first time anyone visits it.
CULTURE_STYLES = (*STYLES, *(g.style for g in GEOGRAPHIES))
# The smallest peoples, most coasts and every mountain make do with one.
TWO_PLANS = {"arteonian", "high_elven", "forest_elven", "dwarven", "northland", "dragkhanic", "steppe", "adobe", "shellstone",
             "mycelar", "timber_port", "shellstone_port", "dune_city", "mountain_city", "winter_city", "woodland_city", "river_city",
             "zanic", "zanic_port", "werhen", "werhen_port", "domed", "high_elven_port"}
# A city's streets grow from its seed, so the order in which peoples were added must never change it.
SEEDS = {key: 70429+i*221 for i, key in enumerate((
    "arteonian", "high_elven", "forest_elven", "dwarven", "northland", "dragkhanic", "steppe", "adobe", "shellstone", "mycelar",
    "timber_port", "shellstone_port", "dune_city", "mountain_city", "winter_city", "woodland_city", "river_city",
    "zanic", "werhen", "stilt", "nurago", "domed", "hearth", "hull", "hull_port"), 1)}

ROOT = Path(__file__).resolve().parents[2]
MAP_X, MAP_Y = 8, 51
MAP_WIDTH, MAP_HEIGHT = 960, 624
WORLD_WIDTH, WORLD_HEIGHT = 1200, 780
PLACE_SOUNDS = {"library": "scholar", "market": "marketplace", "arena": "unrest", "tavern": "happy", "guild": "trade",
                "tower": "wonder", "folk": "religion", "academy": "scholar", "gate": "marching",
                "shrine": "religion"}
BORN_SMALL = {2604, 4570}        # named places that begin as settlements; the others become villages if razed
GROUND = 16, 10                 # right-click squares across and down the close-up
FLIGHT = 0.7                    # seconds to fly between two views
# Close-up zoom steps: the name, the value of the zoom variable (none is the usual view) and the scale.
ZOOMS = (("", None, 1.0), ("_far", 1, 0.65), ("_close", 2, 1.4))
GLOWS = {"gate": (56, 50), "folk": (48, 44), "library": (72, 62), "wonder": (96, 82)}     # paces, for places painted into a map
WINDOW_HEIGHT = 738
FACE = 12, 640, 60, 90          # the visitor's portrait, standing over the corner of the map
FOOT = 226                      # where footer text begins, right of the portrait and the City Map button
ENTER = 702                     # the button that enters a place
HEADING_GOLD = "0.80 0.68 0.44 1"
BODY_IVORY = "0.87 0.82 0.71 1"
PREFIX = "omni_city_view_"
GOD_NAME = f"[Player.MakeScope.GetVariable('{PREFIX}territory').GetProvince.GetProvincialDeity.GetNameWithNoTooltip]"
TEXTURE_DIR = "gfx/interface/omniluxia/city_view"
ROOT_CONTEXT = "GuiScope.SetRoot( Player.MakeScope ).End"
RIVAL = f"Player.MakeScope.GetVariable('{PREFIX}rival').GetCountry.AccessCoatOfArms"
GENERATED = "# Generated by content_source/city_view/build.py.\n"


@dataclass(frozen=True)
class District:
    key: str
    id: int
    presence: str
    name: str
    center: tuple[int, int]
    radius: tuple[int, int]
    label: tuple[int, int]
    label_width: int
    details: str


DISTRICTS = (
    District("library", 1, "has_building = library_building", "Library", (733, 238), (50, 41),
             (783, 173), 106, "Reading rooms surround the cloister. Browse the local shelves and your collection."),
    District("market", 2, "has_building = commerce_building", "Market", (600, 393), (67, 46),
             (599, 340), 110, "Browse the stalls for goods and equipment or ask the Quartermaster for supplies."),
    District("arena", 3, "has_building = circus_building", "Arena", (858, 455), (77, 54),
             (937, 409), 157, "Choose an arena activity."),
    District("tavern", 4, "has_building = brewery_building", "Tavern", (681, 586), (44, 35),
             (704, 637), 106, "Rest, find a game, or arrange provisions where available."),
    District("guild", 5, "has_building = adventurer_guild_building", "Adventurer's Guild",
             (699, 475), (27, 23), (680, 519), 177, "Meet companions and see which adventures the guild can offer."),
    District("tower", 6, "has_building = mage_tower_building", "Mage Tower",
             (853, 177), (22, 25), (901, 131), 121, "Learn what the tower teaches and browse its local spells."),
    District("folk", 7, "omni_folk_hut_site = yes", "Folk Huts",
             (320, 450), (23, 21), (323, 498), 106, "Ask a local Folk teacher about lessons and discoveries."),
    District("academy", 8, "has_building = magic_academy_building", "Magic Academy",
             (884, 223), (38, 29), (975, 253), 151, "Visit the academy or manage an ongoing course of magical study."),
    District("gate", 9, "", "City Gate", (287, 404), (48, 33), (247, 345), 104,
             "Look for the Black Market, requisition supplies, or forage in hostile territory."),
)


ENTRY_LABELS = {
    "library": "Enter Library",
    "market": "Visit Market",
    "tavern": "Enter Tavern",
    "guild": "Visit Adventurer's Guild",
    "tower": "Visit Mage Tower",
    "folk": "Visit Folk Huts",
    "academy": "Visit Magic Academy",
    "gate": "Approach the Guards",
}

# Normal, hover, pressed, and disabled frames, arranged left to right.
FOOTER_PALETTES = {
    "primary": (
        ((111, 44, 34), (70, 24, 22), (169, 126, 66)),
        ((139, 58, 43), (90, 29, 25), (214, 166, 91)),
        ((83, 33, 27), (59, 22, 20), (148, 109, 59)),
        ((63, 49, 44), (46, 37, 34), (102, 83, 65)),
    ),
    "secondary": (
        ((49, 42, 37), (35, 30, 28), (113, 95, 68)),
        ((65, 53, 43), (47, 38, 32), (156, 129, 83)),
        ((35, 30, 28), (27, 24, 23), (104, 86, 64)),
        ((46, 42, 40), (36, 33, 32), (76, 68, 59)),
    ),
}


def footer_assets():
    for role, states in FOOTER_PALETTES.items():
        image = Image.new("RGBA", (800, 200))
        draw = ImageDraw.Draw(image)
        for frame, (top, bottom, rim) in enumerate(states):
            left = frame * 200
            for y in range(200):
                shade = tuple(round(a + (b - a) * y / 199) for a, b in zip(top, bottom))
                draw.line((left, y, left + 199, y), fill=(*shade, 255))
            draw.rectangle((left, 0, left + 199, 199), outline=(*bottom, 255))
            draw.rectangle((left + 1, 1, left + 198, 198), outline=(*rim, 255))
        image.save(ROOT / TEXTURE_DIR / f"footer_{role}.dds")


def control_assets():
    """Name plates for the close-up, and the pictures on the two buttons beside the zoom."""
    folder = ROOT / TEXTURE_DIR
    cream_plate((64, 64), 0).save(folder / "name_plate.dds")
    with Image.open(folder / "footer_primary.dds") as footer:
        footer.convert("RGBA").crop((0, 0, 200, 200)).save(folder / "name_plate_visit.dds")
    big, gold = 8, (250, 219, 150, 255)
    def picture_of(draw_it, name):
        image = Image.new("RGBA", (24*big, 24*big), (*gold[:3], 0))
        draw_it(ImageDraw.Draw(image), lambda *numbers: tuple(round(n*big) for n in numbers))
        image.resize((24, 24), Image.Resampling.LANCZOS).save(folder / f"{name}.dds")
    def whole_map(draw, at):                        # four corners around a small city
        for x, sx in ((2, 1), (22, -1)):
            for y, sy in ((3, 1), (21, -1)):
                draw.line([at(x+sx*6, y), at(x, y), at(x, y+sy*6)], fill=gold, width=2*big, joint="curve")
        draw.rectangle((*at(8.5, 9), *at(15.5, 15)), fill=gold)
    def name_tag(draw, at):
        draw.rounded_rectangle((*at(2, 6), *at(22, 18)), radius=2*big, outline=gold, width=2*big)
        draw.line([at(6, 12), at(18, 12)], fill=gold, width=2*big)
    def no_name_tag(draw, at):
        name_tag(draw, at)
        draw.line([at(4, 22), at(20, 2)], fill=(120, 40, 32, 255), width=5*big)
        draw.line([at(4, 22), at(20, 2)], fill=gold, width=2*big)
    for draw_it, name in ((whole_map, "control_reset"), (name_tag, "control_names_on"), (no_name_tag, "control_names_off")):
        picture_of(draw_it, name)


def wonder_card_asset():
    """Parchment nameplate behind wonder names, and the same plate lit for the pointer."""
    image = Image.new("RGBA", (128, 64))
    draw = ImageDraw.Draw(image)
    for left, face, rim, edge in ((0, (246, 234, 204), (74, 48, 28), (176, 134, 68)), (64, (255, 246, 214), (140, 88, 30), (238, 186, 84))):
        draw.rectangle((left, 0, left+63, 63), fill=(*face, 255), outline=(*rim, 255))
        draw.rectangle((left+1, 1, left+62, 62), outline=(*edge, 255))
    image.save(ROOT / TEXTURE_DIR / "wonder_card.dds")


def write(relative, data, bom=False):
    """Leave a file alone when nothing in it changed: the running game reloads whatever is written."""
    path, fresh = ROOT / relative, data.encode("utf-8-sig" if bom else "utf-8")
    if not path.exists() or path.read_bytes() != fresh:
        path.write_bytes(fresh)


def wonder_center(drawing):
    center = drawing.capital.center
    if drawing.extra_wonder:
        _, kind, extra_center = drawing.extra_wonder
        if kind == "library":
            center = drawing.sites["library"][:2]
        elif extra_center:
            center = extra_center
    return drawing.point(*center)


def gate_card(drawing):
    """Sheet-space box of the City Gate label."""
    x, y = drawing.point(*drawing.sites["gate"][:2])
    return x, y-52, VISITED["gate"]*PX, 24*PX


def wonder_card(key, drawing):
    """Sheet-space box of a great wonder's caption, clear of the City Gate label."""
    width, height = (max(86, round(len(WONDER_LABELS[key])*7.5)+12))*PX, 26*PX
    x, y = wonder_center(drawing)
    x = min(max(x, width/2+8), WORLD_WIDTH-width/2-8)
    gx, gy, gw, gh = gate_card(drawing)
    own_label = drawing.extra_wonder and drawing.extra_wonder[1] == "library"     # its button sits above it
    for rise in (70, 90) if own_label else (-62, 66, -84, 88):
        clear = abs(x-gx) > (width+gw)/2+6 or abs(y+rise-gy) > (height+gh)/2+4
        if clear and height < y+rise < WORLD_HEIGHT-height:
            return x, y+rise, width, height
    raise ValueError(f"No room to caption the wonder of {key}")


def atlas_assets(key, base):
    """One sheet for the whole city, and the same sheet larger for every close-up to look into."""
    folder = ROOT / TEXTURE_DIR
    folder.mkdir(parents=True, exist_ok=True)
    if base.size != (WORLD_WIDTH*SCALE, WORLD_HEIGHT*SCALE):
        raise ValueError(f"Unexpected atlas dimensions {base.size}")
    for name, scale in (("overview", 1), ("near", NEAR)):
        base.resize((WORLD_WIDTH*scale, WORLD_HEIGHT*scale), Image.Resampling.LANCZOS).save(
            folder / f"{key}_{name}.dds", pixel_format="DXT1")


SITE = f"Player.MakeScope.GetVariable('{PREFIX}territory').GetProvince"


def variable(name):
    return f"Player.MakeScope.Var('{PREFIX}{name}')"


def has(name):
    return f"{variable(name)}.IsSet"


def in_village():
    first = 1 + len(CULTURE_STYLES) + len(NAMED_ATLASES)
    return f"GreaterThan_CFixedPoint( {variable('atlas')}.GetValue, '(CFixedPoint){first-1}' )"


def siege_smoke(w, h, x, y):
    """The same dark column that stands over a sacked quarter."""
    sway = lambda name, seconds, dx, alpha, after: (
        f'\t\t\tstate = {{ name = "{name}"{" trigger_on_create = yes" if name == "start" else ""} duration = {seconds} animation = {{ position = {{ {x+dx} {y} }} }} '
        f'animation = {{ alpha = {alpha} }} bezier = {{ 0.4 0 0.6 1 }} next = "{after}" }}\n')
    return (f'\t\ticon = {{\n\t\t\tposition = {{ {x} {y} }} size = {{ {w} {h} }} texture = "{WORKS_DIR}/plume.dds" alwaystransparent = yes\n'
            + sway("start", .01, 0, .8, "lean") + sway("lean", 3.4, 4, .5, "back") + sway("back", 2.9, 0, .8, "lean") + "\t\t}\n")


def hear(sound, visible=None):
    """Plays one of the game's own two-dimensional sounds each time its surroundings appear."""
    shown = f' visible = "[{visible}]"' if visible else ""
    return (f'\t\twidget = {{ size = {{ 1 1 }} alwaystransparent = yes{shown} state = {{ name = "_show" '
            f'start_sound = {{ soundeffect = "event:/SFX/Events/Generic/sfx_event_generic_{sound}" }} }} }}\n')


def arrival(province):
    """The camera comes down to the city itself, so the map's own birds, crowds, forges and surf play for as long
    as the window is open. A murmur of the market or the harbor covers the approach."""
    afloat = f"GreaterThan_CFixedPoint( {variable('sea')}.GetValue, '(CFixedPoint)0' )"
    return (f'\t\twidget = {{ size = {{ 1 1 }} alwaystransparent = yes state = {{ name = "_show" on_start = "[PanToProvince( {province} )]" }} }}\n'
            + hear("naval", afloat) + hear("marketplace", f"Not( Or( {afloat}, {in_village()} ) )")
            + hear("war", f"Or( {equals('smoke', 1)}, {equals('scene', SIEGE)} )")
            + hear("happy", f"And( GreaterThan_CFixedPoint( {variable('scene')}.GetValue, '(CFixedPoint){HELD}' ), Not( {equals('scene', MOURNING)} ) )"))


def equals(name, value):
    return f"EqualTo_CFixedPoint( {variable(name)}.GetValue, '(CFixedPoint){value}' )"


def execute(action):
    return f"GetScriptedGui('{PREFIX}{action}').Execute( {ROOT_CONTEXT} )"


def action_button(x, y, width, action, text, tooltip, valid=None, *, primary=False, shortcut=""):
    enabled = f'\n\t\t\tenabled = "[{valid}]"' if valid else ""
    role = "primary" if primary else "secondary"
    key = f' shortcut = "{shortcut}"' if shortcut else ""
    return f'''		city_atlas_footer_{role} = {{
			position = {{ {x} {y} }} size = {{ {width} 38 }}
			blockoverride "Execute" {{ onclick = "[{execute(action)}]"{key} }}{enabled}
			blockoverride "Hint" {{ tooltip = "{tooltip}" }}
			blockoverride "Label" {{ text = "{text}" }}
		}}
'''


def picture(texture, position, size, visible=None):
    shown = f' visible = "[{visible}]"' if visible else ""
    return (f'\t\ticon = {{ position = {{ {position[0]} {position[1]} }} size = {{ {size[0]} {size[1]} }} '
            f'texture = "{TEXTURE_DIR}/{texture}.dds"{shown} alwaystransparent = yes }}\n')


def chosen(index):
    return equals("atlas", index) if index else f"Not( {has('atlas')} )"


def base_maps(keys, name, size):
    """The painted sheet under everything else. Cultures with two plans keep both side by side."""
    out = []
    for index, key in enumerate(keys):
        if key in TWO_PLANS:
            for atlas, plan in ((key, f"Not( {has('regular')} )"), (f"{key}_regular", has("regular"))):
                out.append(picture(f"{atlas}_{name}", (0, 0), size, f"And( {chosen(index)}, {plan} )"))
        else:
            out.append(picture(f"{key}_{name}", (0, 0), size, chosen(index)))
    return "".join(out)


def map_labels(index, sheet):
    """Labels for what is painted into the map itself: the gate, the wonder, and a village's Folk hut."""
    out = [f'\t\twidget = {{\n\t\t\tsize = {{ {MAP_WIDTH} {MAP_HEIGHT} }} visible = "[{chosen(index)}]"\n']
    gx, gy = (round(v/PX) for v in sheet.painted["gate"])
    out.append(f"\t\t\tcity_gate_banner = {{ position = {{ {gx-16} {gy-20} }} }}\n")
    if sheet.wonder:
        x, y, w, h = window_box(sheet.wonder)
        out.append(f'''			city_atlas_wonder_card = {{
				position = {{ {x} {y} }} size = {{ {w} {h} }} visible = "[{has('wonder')}]"
				blockoverride "Label" {{ text = "{PREFIX}wonder_caption_{sheet.key}" }}
				onclick = "[{execute('focus_wonder')}]" onrightclick = "[{execute('look_wonder')}]"
			}}
''')
    for work, (cx, cy) in sheet.painted.items():
        x, y, w, h = window_box((cx, cy-52, VISITED[work]*PX, 24*PX))
        out.append(f'''			city_atlas_button = {{
				position = {{ {x} {y} }} size = {{ {w} {h} }} visible = "[{has(work)}]"
				blockoverride "Execute" {{ onclick = "[{execute('focus_' + work)}]" }}
				blockoverride "Hint" {{ tooltip = "{PREFIX}{work}_{'hint' if work == 'library' else 'tt'}" }}
				blockoverride "Label" {{ text = "{PREFIX}{'watch_post' if work == 'gate' and sheet.key.startswith('village') else work}" }}
			}}
''')
    return "".join(out) + "\t\t}\n"


def window_box(box):
    x, y, w, h = box
    return round((x-w/2)/PX), round((y-h/2)/PX), round(w/PX), round(h/PX)


def painted_places(index, sheet):
    """Close-up buttons over the places that belong to the map itself. Each one lights a gold ring."""
    out = []
    spots = [(work, center, has(work)) for work, center in sheet.painted.items()]
    if sheet.wonder:
        spots.append(("wonder", sheet.wonder_at, has("wonder")))
    for work, (x, y), present in spots:
        rx, ry = GLOWS[work]
        bare = ' blockoverride "Plate" { }' if work in ("library", "folk") else ""
        out.append(f'''		city_near_{work} = {{ position = {share((x-rx)*NEAR, (y-ry)*NEAR)} size = {share(rx*2*NEAR, ry*2*NEAR)} framesize = {{ 128 128 }} texture = "{TEXTURE_DIR}/glow.dds" visible = "[And( {chosen(index)}, {present} )]"{bare} }}
''')
        if work == "wonder":
            wx, wy, ww, wh = sheet.wonder
            spot, plate, size = (wx, wy+wh/2), "wonder", f" size = {{ {round(ww/PX)} 24 }}"
            name = f"{PREFIX}wonder_caption_{sheet.key}"
        else:
            spot, plate, size = (x, y-52+12*PX), work, ""
            name = PREFIX+("watch_post" if work == "gate" and sheet.key.startswith("village") else work)
        out.append(f'''		city_plate_{plate} = {{ position = {share(spot[0]*NEAR, spot[1]*NEAR)}{size} visible = "[And( {chosen(index)}, {present} )]" blockoverride "Name" {{ text = "{name}" }} }}
''')
    gx, gy = sheet.painted["gate"]
    out.append(f'\t\tcity_gate_banner = {{ position = {share(gx*NEAR-32, gy*NEAR-40)} size = {share(64, 64)} visible = "[And( {chosen(index)}, {equals("scene", HELD)} )]" }}\n')
    return "".join(out)


def loop(start, end, seconds, delay=0):
    """Endless straight drift. It starts once: from _show, every reopening would add a second loop."""
    wait = f" delay = {delay}" if delay else ""
    return (f'state = {{ name = "drift"{wait} duration = {seconds} animation = {{ position = {{ {end[0]} {end[1]} }} }} bezier = {{ 0 0 1 1 }} next = "rewind" }}\n'
            f'state = {{ name = "rewind" trigger_on_create = yes duration = 0.01 animation = {{ position = {{ {start[0]} {start[1]} }} }} bezier = {{ 0.2 0.6 0.4 1 }} next = "drift" }}\n')


def drifting(texture, size, start, end, seconds, delay=0, visible=None):
    shown = f' visible = "[{visible}]"' if visible else ""
    return (f'\t\ticon = {{\n\t\t\tsize = {{ {size[0]} {size[1]} }} texture = "{TEXTURE_DIR}/{texture}.dds"{shown} alwaystransparent = yes\n'
            + indent(loop(start, end, seconds, delay), "\t"*3) + "\t\t}\n")


def weather(town):
    """Cloud shadow, mist and gulls for open skies; snow in the far north. Two dozen widgets at most."""
    sky = "".join((
        drifting("weather_shadow", (1920, 624), (-960, 0), (0, 0), 95),
        drifting("weather_mist", (1920, 624), (0, 0), (-960, 0), 70),
        drifting("gulls_east", (72, 48), (-90, 470), (1010, 90), 38),
        drifting("gulls_west", (54, 36), (1000, 160), (-70, 560), 52, 9),
    ))
    under = [f"Not( {equals('town', n)} )" for n in town.underground()]
    snow = "".join(drifting("weather_snow", (1440, 1248), (0, -624), (-480, 0), 15, visible=equals("town", n))
                   for n in town.snowbound())
    return f'''	type city_weather = widget {{
		size = {{ {MAP_WIDTH} {MAP_HEIGHT} }} alwaystransparent = yes
		visible = "[{under[0]}]"
{sky}{snow}	}}

'''


def sailing_ship():
    """One patient merchant, who stays away while there is a blockade."""
    out = []
    for sea, x in ((1, 0), (2, MAP_WIDTH-46)):
        out.append(drifting("ship", (48, 72), (x, MAP_HEIGHT+90), (x, -90), 85, 4, f"And( {equals('sea', sea)}, Not( {equals('scene', SIEGE)} ) )"))
    return "".join(out)



def zoom_level(value):
    return f"Not( {has('zoom')} )" if value is None else f"And( {has('zoom')}, {equals('zoom', value)} )"


def walker_states(pace, corners, scale, size, pauses):
    """There and back in pixel keyframes, with a rest at each end.

    The loop starts once, when the widget is made. Started from _show or trigger_when, it would start
    again on every reopening and zoom, and two loops pulling at one figure drag it across the roofs.
    """
    width, height = size
    route = (*corners, *corners[-2::-1])
    states = []
    for step, (start, end) in enumerate(zip(route, route[1:]), 1):
        rest = {1: f" delay = {pauses[0]}", len(corners): f" delay = {pauses[1]}"}.get(step, "")
        begin = " trigger_on_create = yes" if step == 1 else ""
        states.append(f'state = {{ name = "walk_{step}"{begin}{rest} duration = {dist(start, end)/pace:.2f} '
                      f'animation = {{ position = {{ {round(end[0]*scale-width/2)} {round(end[1]*scale-height/2)} }} }} '
                      f'bezier = {{ 0 0 1 1 }} next = "walk_{step % (len(route)-1) + 1}" }}\n')
    return "".join(states)


def walker_icon(person, pace, corners, scale, size, view):
    pauses = 1+person*7 % 5, 2+person*3 % 4
    x, y = (round(p*scale-side/2) for p, side in zip(corners[0], size))
    return (f'icon = {{ position = {{ {x} {y} }} size = {{ {size[0]} {size[1]} }} texture = "{TEXTURE_DIR}/pedestrians_{view}.dds" '
            f'framesize = {{ {FRAMES[view]} {FRAMES[view]} }} frame = {person % LOOKS + 1} alwaystransparent = yes\n'
            + indent(walker_states(pace, corners, scale, size, pauses), "\t") + "}\n")


def pedestrian_type(keys, routes, *, near=False):
    """Only the active atlas and current map view show pedestrians."""
    icons = []
    for city, (key, walks) in enumerate(routes.items()):
        if not walks:
            continue
        base = key.removesuffix("_regular")
        visible = chosen(keys.index(base))
        if base in TWO_PLANS:
            plan = has("regular") if key != base else f"Not( {has('regular')} )"
            visible = f"And( {visible}, {plan} )"
        # Five frames apart, so neighbors in one city never share a color.
        crowd = lambda scale, size, view: "".join(walker_icon(city+5*i, *walk, scale, size, view) for i, walk in enumerate(walks))
        if near:                               # one set of figures for each zoom, with its own pixel route
            people = "".join(f'widget = {{ size = {{ 100% 100% }} visible = "[{zoom_level(value)}]" alwaystransparent = yes\n'
                             + indent(crowd(NEAR*zoom, (round(10*zoom),)*2, "near"), "\t") + "}\n"
                             for _, value, zoom in ZOOMS)
        else:
            people = crowd(MAP_WIDTH/WORLD_WIDTH, (6, 6), "overview")
        icons.append(f'\t\twidget = {{ size = {{ 100% 100% }} visible = "[{visible}]" alwaystransparent = yes\n'
                     + indent(people, "\t"*3) + "\t\t}\n")
    visible = f"Not( {equals('scene', SIEGE)} )"
    if near:
        visible = f"And( {has('focus')}, {visible} )"
    view = "near" if near else "overview"
    return f'''	type city_pedestrians_{view} = widget {{
		size = {{ 100% 100% }} alwaystransparent = yes
		visible = "[{visible}]"
{"".join(icons)}	}}
'''


def arena_controls():
    """One button for each activity. Each closes the map and opens its own window (omni_city_view.13)."""
    buttons = "".join(action_button(FOOT + i * 146, 684, 140, f"arena_{action}", f"{PREFIX}arena_{action}", f"{PREFIX}arena_{action}_tt",
                                    f"GetScriptedGui('{PREFIX}arena_{action}').IsValid( {ROOT_CONTEXT} )", primary=True)
                      for i, action in enumerate(("duel", "watch", "joust", "race", "tournament")))
    return f'''		widget = {{
			size = {{ 976 {WINDOW_HEIGHT} }}
			visible = "[{equals('arena', 1)}]"
{indent(buttons, chr(9))}		}}
'''


def city_line(x, y, width, extra=""):
    """People, civilization and building slots: what a card about one building cannot say."""
    return (f'\t\ttextbox = {{ datacontext = "[{SITE}]" position = {{ {x} {y} }} size = {{ {width} 20 }} using = BaseFontM fontsize = 14 '
            f'fontsize_min = 10 fontcolor = {{ {BODY_IVORY} }} align = left|vcenter text = "{PREFIX}city_line" tooltip = "{PREFIX}city_line_tt"{extra} }}\n')


def card_close():
    return f'''city_atlas_card_close = {{
	position = {{ -6 6 }} size = {{ 18 18 }}
	parentanchor = top|right widgetanchor = top|right
	tooltip = "{PREFIX}dismiss_card_tt"
	onclick = "[{execute('dismiss_card')}]"
}}
'''


def district_panel(district, town):
    label = PREFIX + district.key
    enter = arena_controls() if district.key == "arena" else action_button(ENTER, 684, 254, "enter_" + district.key,
                          PREFIX + "enter_" + district.key, label + "_tt",
                          equals(district.key, 1), primary=True)
    names = [(label, "")]
    if district.key == "gate":                  # a village has guards on the road instead
        names = [(label, f' visible = "[Not( {in_village()} )]"'), (PREFIX + "watch_post", f' visible = "[{in_village()}]"')]
    # A place with a card is named there, so its footer describes the city instead. The arena's buttons need the room.
    arena_shut = f' visible = "[Not( {equals("arena", 1)} )]"' if district.key == "arena" else ""
    if district.key in town.ledger.works:
        names = []
    shut = "" if district.key != "market" else f'''		textbox = {{
			position = {{ {FOOT} 702 }} size = {{ {ENTER-FOOT-12} 34 }}
			multiline = yes
			using = BaseFontM fontsize = 13 fontcolor = {{ {BODY_IVORY} }} align = left|vcenter
			visible = "[{equals(district.key, 3)}]"
			text = "{label}_closed" alwaystransparent = yes
		}}
'''
    open_copy = "" if district.key == "arena" else f'''		textbox = {{
			position = {{ {FOOT} 702 }} size = {{ {ENTER-FOOT-12} 34 }}
			multiline = yes
			using = BaseFontM fontsize = 13 fontcolor = {{ {BODY_IVORY} }} align = left|vcenter
			visible = "[{equals(district.key, 1)}]"
			text = "{label}_tt" alwaystransparent = yes
		}}
'''
    details = "".join(f'''		textbox = {{
			position = {{ {FOOT} 683 }} size = {{ {ENTER-FOOT-12} 20 }}
			using = HeaderFont fontsize = 17 fontcolor = {{ {HEADING_GOLD} }} align = left|vcenter
			text = "{name}"{shown} alwaystransparent = yes
		}}
''' for name, shown in names) + (city_line(FOOT, 683, ENTER-FOOT-12, arena_shut) if district.key in town.ledger.works else "") + hear(PLACE_SOUNDS[district.key]) + open_copy + f'''		textbox = {{
			position = {{ {FOOT} 702 }} size = {{ {ENTER-FOOT-12} 34 }}
			multiline = yes
			using = BaseFontM fontsize = 13 fontcolor = {{ {BODY_IVORY} }} align = left|vcenter
			visible = "[{equals(district.key, 2)}]"
			text = "{label}_restricted" alwaystransparent = yes
		}}
		textbox = {{
			position = {{ {FOOT} 702 }} size = {{ {ENTER-FOOT-12} 34 }}
			multiline = yes
			using = BaseFontM fontsize = 13 fontcolor = {{ {BODY_IVORY} }} align = left|vcenter
			visible = "[Not( {has(district.key)} )]"
			text = "{label}_missing" alwaystransparent = yes
		}}
'''
    return f'''		widget = {{
			size = {{ 976 {WINDOW_HEIGHT} }}
			visible = "[{equals('focus', district.id)}]"
{indent(details + shut + enter + card_side(town.ledger.card(district.key, TEXTURE_DIR, variable, equals, card_close())), chr(9))}		}}
'''


def ground():
    """Right-click anywhere on the city to bring that spot to the middle. Left clicks fall through to the window."""
    out = []
    for row in range(GROUND[1]):
        for column in range(GROUND[0]):
            wide, high = 100/GROUND[0], 100/GROUND[1]
            out.append(f'''		city_ground = {{ position = {{ {column*wide:.4f}% {row*high:.4f}% }} size = {{ {wide:.4f}% {high:.4f}% }} onrightclick = "[{execute(f'stroll_{column}_{row}')}]" }}
''')
    return "".join(out)


def flight(prop, home, stops):
    """States that move the view: home while the whole city shows, then to whichever stop is chosen."""
    move = lambda name, test, x, y: (f'state = {{ name = "{name}" trigger_when = "[{test}]" duration = {FLIGHT} '
                                     f'animation = {{ {prop} = {{ {x} {y} }} }} bezier = {{ 0.35 0 0.2 1 }} }}\n')
    return move("home", f"Not( {has('focus')} )", *home) + "".join(
        move(f"stop_{i}", test, *stop) for i, (test, stop) in enumerate(stops))


def closeup(sheets, town):
    """The living city. It lies under the overview at the same size, grows when a place is chosen, and glides
    from place to place. Everything on it is placed by shares of the sheet, so it all grows together."""
    wide, high = SHEET
    across, down = (wide-MAP_WIDTH)//CAMERA, (high-MAP_HEIGHT)//CAMERA
    near = lambda test: f"And( {has('focus')}, {test} )"

    def offset(n, view, sheet, scale):
        """Keeps the camera stop in the middle at any zoom, without showing past the edge of the sheet."""
        return round(min(0, max(view-scale*sheet, view/2-scale*(view/2+n*CAMERA))))

    def stops(prop, home, place):
        move = lambda name, test, x, y: (f'state = {{ name = "{name}" trigger_when = "[{test}]" duration = {FLIGHT} '
                                         f'animation = {{ {prop} = {{ {x} {y} }} }} bezier = {{ 0.35 0 0.2 1 }} }}\n')
        return move("home", f"Not( {has('focus')} )", *home) + "".join(
            move(f"stop_{name}{suffix}", near(test), *spot) for suffix, value, scale in ZOOMS
            for name, test, spot in place(value, scale))

    slide_x = stops("position", (0, 0), lambda value, scale: [
        (n, f"And( {equals('camera_x', n)}, {zoom_level(value)} )", (offset(n, MAP_WIDTH, wide, scale), 0))
        for n in range(across+1)])
    slide_y = stops("position", (0, 0), lambda value, scale: [
        (n, f"And( {equals('camera_y', n)}, {zoom_level(value)} )", (0, offset(n, MAP_HEIGHT, high, scale)))
        for n in range(down+1)])
    grow = stops("size", (MAP_WIDTH, MAP_HEIGHT), lambda value, scale: [
        (0, zoom_level(value), (round(wide*scale), round(high*scale)))])
    room_wide, room_high = (round(side*max(scale for *_, scale in ZOOMS)) for side in SHEET)
    # Left to right along the bottom, where no card can cover them: names, whole city, out, in.
    buttons = "".join(f'''				city_atlas_button = {{
					position = {{ {MAP_WIDTH-52-44*slot} {MAP_HEIGHT-52} }} size = {{ 40 40 }}
					enabled = "[GetScriptedGui('{PREFIX}{name}').IsValid( {ROOT_CONTEXT} )]"
					blockoverride "Execute" {{ onclick = "[{execute(name)}]" }}
					blockoverride "Hint" {{ tooltip = "{PREFIX}{hint}_tt" }}
					blockoverride "FooterTypography" {{ fontsize = 24 }}
					blockoverride "Label" {{ {sign} }}
				}}
''' for name, sign, hint, slot in (("zoom_in", 'text = "+"', "zoom_in", 0), ("zoom_out", 'text = "-"', "zoom_out", 1),
                                    ("overview", "", "overview", 2), ("names", "", "names", 3)))
    symbol = lambda art, slot, visible="": (f'\t\t\t\ticon = {{ position = {{ {MAP_WIDTH-44-44*slot} {MAP_HEIGHT-44} }} size = {{ 24 24 }} '
                                            f'texture = "{TEXTURE_DIR}/control_{art}.dds"{visible} alwaystransparent = yes }}\n')
    buttons += (symbol("reset", 2) + symbol("names_on", 3, f' visible = "[Not( {has("names_off")} )]"')
                + symbol("names_off", 3, f' visible = "[{has("names_off")}]"'))
    keys = [sheet.key for sheet in sheets]
    contents = (base_maps(keys, "near", ("100%", "100%")) + ground() + "\t\tcity_pedestrians_near = {}\n"
                + "".join(painted_places(i, sheet) for i, sheet in enumerate(sheets)) + town.scenes.layer(equals, share, near=True)
                + town.layer(equals, near=True))
    return f'''		widget = {{
			position = {{ {MAP_X} {MAP_Y} }} size = {{ {MAP_WIDTH} {MAP_HEIGHT} }} scissor = yes
			widget = {{
				size = {{ {room_wide} {room_high} }} allow_outside = yes
{indent(slide_x, chr(9)*4)}				widget = {{
					size = {{ {room_wide} {room_high} }} allow_outside = yes
{indent(slide_y, chr(9)*5)}					widget = {{
						size = {{ {MAP_WIDTH} {MAP_HEIGHT} }}
{indent(grow, chr(9)*6)}{indent(contents, chr(9)*4)}					}}
				}}
			}}
			widget = {{
				size = {{ {MAP_WIDTH} {MAP_HEIGHT} }} visible = "[{has('focus')}]" alwaystransparent = yes
				city_weather = {{}}
			}}
			widget = {{
				size = {{ {MAP_WIDTH} {MAP_HEIGHT} }} visible = "[{has('focus')}]"
{buttons}			}}
		}}
'''


def shrine_panel():
    """The zoomed holy site: whose it is, what that god grants, and each treasure kept there."""
    site = f"Player.MakeScope.GetVariable('{PREFIX}territory').GetProvince"

    def words(box, text, size, color, font="BaseFontM", extra="align = left|vcenter", visible=""):
        x, y, w, h = box
        return (f'textbox = {{ position = {{ {x} {y} }} size = {{ {w} {h} }} using = {font} fontsize = {size} fontsize_min = {max(9, size-6)} '
                f'fontcolor = {{ {color} }} {extra} text = "{text}"{visible} alwaystransparent = yes }}\n')

    def panel(width, height):
        return (f'icon = {{ size = {{ {width} {height} }} texture = "{TEXTURE_DIR}/stat_card.dds" spriteType = Corneredtiled '
                'spriteborder = { 6 6 } alwaystransparent = yes }\n')

    treasures, kept = [], []
    for slot in range(3):                           # a holy site has room for three
        item = f"ProvinceTreasures.GetTreasureAt( '(int32){slot}')"
        here = f"ProvinceTreasures.HasValidTreasureAt( '(int32){slot}')"
        kept.append(here)
        treasures.append(f'widget = {{\n\tsize = {{ 330 64 }} visible = "[{here}]"\n'
                         f'\ttooltip = "[{item}.GetName|T] [{item}.GetStateEffectIconCondensed]"\n' + indent(
            panel(330, 64) + f'icon = {{ position = {{ 11 12 }} size = {{ 40 40 }} texture = "[GetTreasureIcon( {item}.Self )]" alwaystransparent = yes }}\n'
            + words((61, 7, 258, 19), f"[{item}.GetName]", 15, "0.98 0.79 0.36 1", "HeaderFont")
            + words((61, 27, 258, 31), f"[{item}.GetStateModifierIconSummary]", 12, BODY_IVORY, extra="multiline = yes align = left|top"), "\t") + "}\n")
    empty = f"And( And( Not( {kept[0]} ), Not( {kept[1]} ) ), Not( {kept[2]} ) )"
    bare = (f'widget = {{\n\tsize = {{ 330 34 }} visible = "[{empty}]"\n'
            + indent(panel(330, 34) + words((12, 0, 306, 34), PREFIX + "shrine_empty", 13, BODY_IVORY), "\t") + "}\n")
    card = (panel(330, 124) + ''
            + "".join(f'icon = {{ position = {{ 11 14 }} size = {{ 78 78 }} texture = "gfx/interface/icons/deities/{god}.dds" visible = "[{equals("god", i)}]" alwaystransparent = yes }}\n'
                      for i, god in enumerate(deity_pictures(ROOT), 1))
            + words((97, 9, 201, 26), "[Deity.GetNameWithNoTooltip]", 21, "0.98 0.79 0.36 1", "HeaderFont")
            + words((97, 35, 222, 17), PREFIX + "shrine_belongs", 13, "0.80 0.85 0.90 1")
            + words((97, 55, 222, 62), "[Deity.GetPassiveEffect]", 13, BODY_IVORY, extra="multiline = yes align = left|top")
            + card_close())
    # Ground at the sheet's left edge cannot be brought to the middle, so its card moves to the right instead.
    aside = f'widget = {{ size = {{ {MAP_WIDTH-354} 1 }} visible = "[{equals("card_right", 1)}]" }}'
    column = f'''		flowcontainer = {{
			position = {{ 20 63 }} ignoreinvisible = yes visible = "[Not( {has('card_dismissed')} )]"
			{aside}
			flowcontainer = {{
			direction = vertical ignoreinvisible = yes spacing = 4
			widget = {{
				datacontext = "[{site}.GetProvincialDeity]"
				size = {{ 330 124 }} tooltip = "[Deity.GetDesc]"
{indent(card, chr(9)*4)}			}}
			flowcontainer = {{
				datacontext = "[{site}.GetTreasureSlots]"
				direction = vertical ignoreinvisible = yes spacing = 4
{indent("".join(treasures) + bare, chr(9)*4)}			}}
			}}
		}}
'''
    footer = indent(words((FOOT, 683, ENTER-FOOT-12, 20), PREFIX + "shrine", 17, HEADING_GOLD, "HeaderFont")
                    + words((FOOT, 704, ENTER-FOOT-12, 24), PREFIX + "shrine_about", 13, BODY_IVORY), "\t\t")
    religion = f'''		city_atlas_footer_primary = {{
			position = {{ 702 684 }} size = {{ 254 38 }}
			blockoverride "Execute" {{
				onclick = "[{execute("close")}]"
				onclick = "[OpenGameView( 'religion' )]"
			}}
			blockoverride "Hint" {{ tooltip = "{PREFIX}enter_shrine_tt" }}
			blockoverride "Label" {{ text = "{PREFIX}enter_shrine" }}
		}}
'''
    return f'''		widget = {{
			size = {{ 976 {WINDOW_HEIGHT} }}
			visible = "[{equals('focus', VISIT_IDS['shrine'])}]"
{indent(hear(PLACE_SOUNDS["shrine"]) + column + footer + religion, chr(9))}		}}
'''


def wonder_panel(town):
    """A great wonder up close: the game's own picture of it, and everything it grants."""
    site = f"Player.MakeScope.GetVariable('{PREFIX}territory').GetProvince"
    back = f'texture = "{TEXTURE_DIR}/stat_card.dds" spriteType = Corneredtiled spriteborder = {{ 6 6 }} alwaystransparent = yes'
    label = lambda x, y, w, h, size, color, text, font, more: (
        f'textbox = {{ position = {{ {x} {y} }} size = {{ {w} {h} }} using = {font} fontsize = {size} fontsize_min = {size-7} '
        f'fontcolor = {{ {color} }} text = "{text}" {more} alwaystransparent = yes }}\n')
    return f'''		widget = {{
			size = {{ 976 {WINDOW_HEIGHT} }} visible = "[{equals('focus', town.focus['wonder'])}]"
{indent(hear("marketplace"), chr(9))}			flowcontainer = {{
				position = {{ 20 63 }} ignoreinvisible = yes visible = "[Not( {has('card_dismissed')} )]"
				widget = {{ size = {{ {MAP_WIDTH-354} 1 }} visible = "[{equals('card_right', 1)}]" }}
				widget = {{
					size = {{ 330 390 }} datacontext = "[{site}]"
					widget = {{
						size = {{ 330 124 }}
						icon = {{ size = {{ 330 124 }} {back} }}
						icon = {{ position = {{ 10 10 }} size = {{ 104 104 }} texture = "[GetGreatWorkImage(Province.GetGreatWork)]" alwaystransparent = yes }}
						widget = {{
							size = {{ 330 124 }} datacontext = "[Province.GetGreatWork]" alwaystransparent = yes
							{label(124, 12, 174, 72, 18, "0.98 0.79 0.36 1", "[GreatWork.GetName]", "HeaderFont", "multiline = yes align = left|top")}							{label(124, 90, 196, 18, 13, "0.80 0.85 0.90 1", PREFIX+"wonder", "BaseFontM", "align = left|vcenter")}						}}
{indent(card_close(), chr(9)*6)}					}}
					widget = {{
						position = {{ 0 128 }} size = {{ 330 262 }} datacontext = "[Province.GetGreatWork]"
						icon = {{ size = {{ 330 262 }} {back} }}
						scrollarea = {{
							position = {{ 12 8 }} size = {{ 312 246 }}
							scrollbarpolicy_horizontal = always_off
							scrollbar_vertical = {{ using = VerticalScrollBar }}
							scrollwidget = {{
								flowcontainer = {{
									direction = vertical spacing = 6 datamodel = "[GreatWork.GetEffects]"
									item = {{
										textbox = {{
											visible = "[GreatWorkEffectSelection.IsSet]"
											autoresize = yes multiline = yes max_width = 296
											using = BaseFontM fontsize = 14 fontcolor = {{ {BODY_IVORY} }} align = left|nobaseline
											text = "[GetGreatWorkEffectTooltip(GreatWorkEffectSelection.GetEffect, GreatWorkEffectSelection.GetEffectTier, {site})]"
										}}
									}}
								}}
							}}
						}}
					}}
				}}
			}}
			{label(FOOT, 683, 956-FOOT, 20, 17, HEADING_GOLD, PREFIX+"wonder", "HeaderFont", "align = left|vcenter")}			{label(FOOT, 704, 956-FOOT, 24, 13, BODY_IVORY, PREFIX+"wonder_about", "BaseFontM", "align = left|vcenter")}		}}
'''


def stroll_panel(town):
    """The footer while looking around with no place chosen."""
    return f'''		widget = {{
			size = {{ 976 {WINDOW_HEIGHT} }} visible = "[{equals('focus', town.stroll)}]" alwaystransparent = yes
			textbox = {{ position = {{ {FOOT} 683 }} size = {{ {956-FOOT} 20 }} using = HeaderFont fontsize = 17 fontcolor = {{ {HEADING_GOLD} }} align = left|vcenter text = "{PREFIX}stroll" alwaystransparent = yes }}
			textbox = {{ position = {{ {FOOT} 704 }} size = {{ {956-FOOT} 24 }} using = BaseFontM fontsize = 13 fontcolor = {{ {BODY_IVORY} }} align = left|vcenter text = "{PREFIX}stroll_about" alwaystransparent = yes }}
		}}
'''


def ruin_panel(town):
    """The card for whatever burned: its name, and what can still be done about it."""
    names = "".join(f'''			textbox = {{ position = {{ 12 8 }} size = {{ {CARD-44} 24 }} using = HeaderFont fontsize = 21 fontsize_min = 14 fontcolor = {{ 0.86 0.80 0.72 1 }} align = left|vcenter text = "{PREFIX}ruin_{work}" visible = "[{equals('ruin_name', i)}]" alwaystransparent = yes }}
''' for i, work in enumerate((*RUINED, "old_city"), 1))
    old = equals("ruin_name", len(RUINED)+1)
    body = "".join(f'''			textbox = {{ position = {{ 12 {y} }} size = {{ {CARD-24} {h} }} multiline = yes using = BaseFontM fontsize = 14 fontcolor = {{ {color} }} align = left|top text = "{PREFIX}{key}" visible = "[{test}]" alwaystransparent = yes }}
''' for y, h, color, key, test in ((52, 56, BODY_IVORY, "ruins_text", f"Not( {old} )"), (52, 56, BODY_IVORY, "old_city_text", old),
                                      (110, 20, "0.95 0.62 0.36 1", "ruins_warm", equals("smoke", 1))))
    card = f'''		widget = {{
			position = {{ 20 63 }} size = {{ {CARD} 136 }}
			icon = {{ size = {{ 100% 100% }} texture = "{TEXTURE_DIR}/stat_card.dds" spriteType = Corneredtiled spriteborder = {{ 6 6 }} alwaystransparent = yes }}
{names}			textbox = {{ position = {{ 12 31 }} size = {{ {CARD-24} 17 }} using = BaseFontM fontsize = 13 fontcolor = {{ 0.92 0.42 0.32 1 }} align = left|vcenter text = "{PREFIX}in_ruins" alwaystransparent = yes }}
{body}{indent(card_close(), chr(9)*3)}		}}
'''
    return f'''		widget = {{
			size = {{ 976 {WINDOW_HEIGHT} }} visible = "[{equals('focus', town.rubble)}]"
{indent(hear("war"), chr(9))}{indent(card_side(card), chr(9))}			textbox = {{ position = {{ {FOOT} 683 }} size = {{ {956-FOOT} 20 }} using = HeaderFont fontsize = 17 fontcolor = {{ {HEADING_GOLD} }} align = left|vcenter text = "{PREFIX}in_ruins" alwaystransparent = yes }}
			textbox = {{ position = {{ {FOOT} 704 }} size = {{ {956-FOOT} 24 }} using = BaseFontM fontsize = 13 fontcolor = {{ {BODY_IVORY} }} align = left|vcenter text = "{PREFIX}stroll_about" alwaystransparent = yes }}
		}}
'''


def card_side(cards):
    """Cards stand at the left, or at the right when they would cover the place they describe."""
    return f'''		flowcontainer = {{
			ignoreinvisible = yes visible = "[Not( {has('card_dismissed')} )]"
			widget = {{ size = {{ {MAP_WIDTH-CARD-24} 1 }} visible = "[{equals('card_right', 1)}]" }}
			widget = {{
				size = {{ {CARD+24} {MAP_Y+MAP_HEIGHT} }}
{indent(cards, chr(9)*2)}			}}
		}}
''' if cards else ""


def plain_panel(work, town):
    """Close-up of a building nobody walks into: its card, and a line about it along the bottom."""
    name = PREFIX + "work_" + work.split("_")[0]
    if work not in town.ledger.works:
        name += "_full"
    if work in town.ledger.works:
        name, about = PREFIX + "work_" + work, PREFIX + f"work_{work}_about"
        card = town.ledger.card(work, TEXTURE_DIR, variable, equals, card_close())
    else:
        about = PREFIX + "landmark_about"
        card = f'''		widget = {{
			position = {{ 20 63 }} size = {{ {CARD} 172 }}
			icon = {{ size = {{ 100% 100% }} texture = "{TEXTURE_DIR}/stat_card.dds" spriteType = Corneredtiled spriteborder = {{ 6 6 }} alwaystransparent = yes }}
			textbox = {{ position = {{ 12 8 }} size = {{ {CARD-44} 24 }} using = HeaderFont fontsize = 21 fontsize_min = 15 fontcolor = {{ 0.98 0.79 0.36 1 }} align = left|vcenter text = "{name}" alwaystransparent = yes }}
			textbox = {{ position = {{ 12 31 }} size = {{ {CARD-24} 17 }} using = BaseFontM fontsize = 13 fontcolor = {{ 0.82 0.60 1.00 1 }} align = left|vcenter text = "{PREFIX}landmark" alwaystransparent = yes }}
			textbox = {{ position = {{ 12 52 }} size = {{ {CARD-24} 112 }} multiline = yes using = BaseFontM fontsize = 14 fontsize_min = 11 fontcolor = {{ {BODY_IVORY} }} align = left|top text = "{PREFIX}work_{work.split("_")[0]}_about" alwaystransparent = yes }}
{indent(card_close(), chr(9)*3)}		}}
'''
    return f'''		widget = {{
			size = {{ 976 {WINDOW_HEIGHT} }}
			visible = "[{equals('focus', town.focus[work])}]"
{indent(city_line(FOOT, 683, 956-FOOT), chr(9))}			textbox = {{ position = {{ {FOOT} 704 }} size = {{ {956-FOOT} 24 }} using = BaseFontM fontsize = 13 fontcolor = {{ {BODY_IVORY} }} align = left|vcenter text = "{about}" alwaystransparent = yes }}
{indent(card_side(card), chr(9))}		}}
'''


def window_script(sheets, town, routes):
    keys = [sheet.key for sheet in sheets]
    overview_people = "\t\tcity_pedestrians_overview = {}\n"
    overview = f'''		widget = {{
			position = {{ {MAP_X} {MAP_Y} }} size = {{ {MAP_WIDTH} {MAP_HEIGHT} }} scissor = yes
			state = {{ name = "_show" duration = 0.01 animation = {{ alpha = 0 }} bezier = {{ 0 0 1 1 }} next = "settle" }}
			state = {{ name = "settle" delay = {FLIGHT} duration = 0.2 animation = {{ alpha = 1 }} bezier = {{ 0 0 1 1 }} }}
{indent(base_maps(keys, "overview", (MAP_WIDTH, MAP_HEIGHT)) + overview_people + sailing_ship() + town.scenes.layer(equals, share)
        + town.layer(equals), chr(9))}			city_weather = {{}}
{indent("".join(map_labels(i, sheet) for i, sheet in enumerate(sheets)), chr(9))}			city_atlas_button = {{
				position = {{ {MAP_WIDTH-52} {MAP_HEIGHT-52} }} size = {{ 40 40 }}
				blockoverride "Execute" {{ onclick = "[{execute('zoom_in')}]" }}
				blockoverride "Hint" {{ tooltip = "{PREFIX}zoom_in_tt" }}
				blockoverride "FooterTypography" {{ fontsize = 24 }}
				blockoverride "Label" {{ text = "+" }}
			}}
		}}
'''
    # The festival the city is holding (common/scripted_effects/omni_festival.txt), at the right of the footer.
    festival = ('''		widget = {
			position = { 500 684 } size = { 460 38 } visible = "[Player.MakeScope.Var('omni_festival_kind').IsSet]"
''' + indent(action_button(0, 0, 460, "festival", "[Player.Custom('omni_festival_plaque')]",
                            "[Player.Custom('omni_festival_plaque_tt')]", primary=True), chr(9)) + "\t\t}\n")
    festival += "".join(f'''		widget = {{
			position = {{ 500 684 }} size = {{ 460 38 }} visible = "[{equals('scene', scene)}]" tooltip = "{PREFIX}{name}_tt"
			icon = {{ size = {{ 460 38 }} texture = "{TEXTURE_DIR}/stat_card.dds" spriteType = Corneredtiled spriteborder = {{ 6 6 }} alwaystransparent = yes }}
			icon = {{
				position = {{ 8 5 }} size = {{ 28 28 }} visible = "[{has('rival')}]" alwaystransparent = yes
				texture = "[{RIVAL}.GetTexture('(int32)56','(int32)56')]" frame = "[{RIVAL}.GetFrame('(int32)56','(int32)56')]" framesize = {{ 56 56 }}
			}}
			textbox = {{ position = {{ 44 0 }} size = {{ 408 38 }} using = HeaderFont fontsize = 18 fontsize_min = 12 fontcolor = {{ 0.95 0.52 0.38 1 }} align = left|vcenter text = "{PREFIX}{name}" visible = "[{has('rival')}]" alwaystransparent = yes }}
			textbox = {{ position = {{ 14 0 }} size = {{ 438 38 }} using = HeaderFont fontsize = 18 fontsize_min = 12 fontcolor = {{ 0.95 0.52 0.38 1 }} align = left|vcenter text = "{PREFIX}{name}_alone" visible = "[Not( {has('rival')} )]" alwaystransparent = yes }}
		}}
''' for scene, name in ((SIEGE, "besieged"), (HELD, "occupied")))
    province = f"Player.MakeScope.GetVariable('{PREFIX}territory').GetProvince"
    visitor = f"Player.MakeScope.GetVariable('{PREFIX}guest').GetCharacter"
    panels = "".join(district_panel(d, town) for d in DISTRICTS) + shrine_panel() + wonder_panel(town) + stroll_panel(town) + ruin_panel(town)
    panels += "".join(plain_panel(work, town) for work in town.plain)
    go_back = action_button(84, 684, 128, "overview", PREFIX + "overview", PREFIX + "overview_tt", shortcut="previous_window")
    # The visitor keeps their corner everywhere.
    fx, fy, fw, fh = FACE
    face = (f'\t\twidget = {{\n\t\t\tsize = {{ 976 {WINDOW_HEIGHT} }} alwaystransparent = yes\n'
            f'\t\t\ticon = {{ position = {{ {fx-3} {fy-3} }} size = {{ {fw+6} {fh+6} }} texture = "{TEXTURE_DIR}/stat_card.dds" spriteType = Corneredtiled spriteborder = {{ 6 6 }} alwaystransparent = yes }}\n'
            + indent(person((fx, fy), (fw, fh), "guest"), chr(9)*3) + "\t\t}\n")
    plaque = f"Or( Player.MakeScope.Var('omni_festival_kind').IsSet, Or( {equals('scene', SIEGE)}, {equals('scene', HELD)} ) )"
    about_city = "".join(f'''			textbox = {{
				datacontext = "[{SITE}]" visible = "[{test}]"
				position = {{ 84 704 }} size = {{ {width} 20 }}
				using = BaseFontM fontsize = 13 fontsize_min = 9 fontcolor = {{ {BODY_IVORY} }} align = left|vcenter
				text = "{PREFIX}city_about" tooltip = "{PREFIX}city_line_tt"
			}}
''' for width, test in ((408, plaque), (580, f"Not( {plaque} )")))
    about_city += f'''			textbox = {{
				visible = "[Not( {plaque} )]"
				position = {{ 670 683 }} size = {{ 286 40 }} multiline = yes
				using = BaseFontM fontsize = 13 fontcolor = {{ 0.66 0.60 0.51 1 }} align = right|vcenter
				text = "{PREFIX}stroll_about" alwaystransparent = yes
			}}
'''
    arms = f"{SITE}.GetOwner.AccessCoatOfArms"
    crest = f'''		country_flag = {{
			position = {{ 14 5 }} visible = "[{SITE}.HasOwner]" tooltip = "[{SITE}.GetOwner.GetDescriptiveName]"
			blockoverride "flag" {{
				texture = "[{arms}.GetTexture('(int32)56','(int32)56')]"
				frame = "[{arms}.GetFrame('(int32)56','(int32)56')]"
				framesize = {{ 56 56 }}
			}}
			blockoverride "size" {{ size = {{ 32 32 }} }}
		}}
		icon = {{
			position = {{ 52 8 }} size = {{ 26 26 }} visible = "[{SITE}.IsCapital]"
			texture = "gfx/interface/icons/shared_icons/country_capital.dds" tooltip = "{PREFIX}capital_tt"
		}}
'''
    footer_types = "".join(f'''	type city_atlas_footer_{role} = city_atlas_button {{
		texture = "{TEXTURE_DIR}/footer_{role}.dds"
		blockoverride "FooterTypography" {{
			fontsize = {17 if role == "primary" else 15}
			fontcolor = {{ {ink} }}
		}}
	}}
''' for role, ink in (("secondary", BODY_IVORY), ("primary", "0.99 0.89 0.64 1")))
    return GENERATED + f'''types OmniCityAtlas {{
	type city_atlas_card_close = button {{
		texture = "gfx/interface/base_parts/white_button_color_200fs.dds"
		spriteType = Corneredtiled spriteborder = {{ 100 100 }}
		gfxtype = framedbuttongfx
		framesize = {{ 100 100 }}
		upframe = 1 overframe = 2 downframe = 3 disableframe = 4
		modify_texture = {{
			name = "Alpha"
			texture = "gfx/interface/base_parts/button_alpha_close.dds"
			blend_mode = alphamultiply
		}}
		clicksound = "event:/SFX/UI/Generic/2.0/sfx_ui_button_close"
	}}

	type city_atlas_button = button {{
		texture = "gfx/interface/omniluxia/arena/ui_button.dds"
		spriteType = Corneredtiled spriteborder = {{ 6 6 }}
		gfxtype = framedbuttongfx framesize = {{ 200 200 }}
		upframe = 1 overframe = 2 downframe = 3 disableframe = 4
		clicksound = "event:/SFX/UI/Generic/2.0/sfx_ui_button_primary"
		block "Execute" {{ }}
		block "Hint" {{ }}
		textbox = {{
			size = {{ 100% 100% }}
			using = BaseFontM fontsize = 15 fontsize_min = 12
			fontcolor = {{ 0.98 0.86 0.59 1 }} align = center|vcenter
			alwaystransparent = yes
			block "FooterTypography" {{ }}
			block "Label" {{ }}
		}}
	}}

{footer_types}
	# The occupier's arms, hung over the gate.
	type city_gate_banner = widget {{
		size = {{ 32 32 }} visible = "[{equals("scene", HELD)}]" alwaystransparent = yes
		icon = {{
			size = {{ 100% 100% }} visible = "[{has("rival")}]" alwaystransparent = yes
			texture = "[{RIVAL}.GetTexture('(int32)56','(int32)56')]" frame = "[{RIVAL}.GetFrame('(int32)56','(int32)56')]" framesize = {{ 56 56 }}
		}}
	}}

	# Names of what is painted into the map itself.
{plate_type("wonder", PREFIX+"wonder", 110, False, f"Not( {has('names_off')} )")}
	# Catches the right button only, so the left one still drags the window.
	type city_ground = button {{
		texture = "gfx/interface/transparent.dds" filter_mouse = right
	}}

	# Hover text of a great wonder: its name, then the description and bonuses the game itself gives it.
	type city_wonder_tooltip = flowcontainer {{
		using = GeneralTooltipSetup direction = vertical ignoreinvisible = yes
		container = {{
			widget = {{ using = DefaultTooltipBackground size = {{ 100% 100% }} }}
			flowcontainer = {{
				direction = vertical ignoreinvisible = yes spacing = 6 margin = {{ 18 16 }}
				datacontext = "[Player.MakeScope.GetVariable('omni_city_view_territory').GetProvince.GetGreatWork]"
				textbox = {{
					autoresize = yes multiline = yes max_width = 380
					using = HeaderFont fontsize = 18 fontcolor = {{ 0.98 0.79 0.36 1 }} align = left|nobaseline
					text = "[GreatWork.GetName]"
				}}
				flowcontainer = {{
					direction = vertical ignoreinvisible = yes spacing = 6 datamodel = "[GreatWork.GetEffects]"
					item = {{
						textbox = {{
							visible = "[GreatWorkEffectSelection.IsSet]"
							autoresize = yes multiline = yes max_width = 380
							using = BaseFontM fontsize = 15 align = left|nobaseline
							text = "[GetGreatWorkEffectTooltip(GreatWorkEffectSelection.GetEffect, GreatWorkEffectSelection.GetEffectTier, Player.MakeScope.GetVariable('omni_city_view_territory').GetProvince)]"
						}}
					}}
				}}
			}}
		}}
	}}

	type city_atlas_wonder_card = button {{
		texture = "{TEXTURE_DIR}/wonder_card.dds"
		spriteType = Corneredtiled spriteborder = {{ 6 6 }}
		gfxtype = framedbuttongfx framesize = {{ 64 64 }}
		upframe = 1 overframe = 2 downframe = 2 disableframe = 1
		clicksound = "event:/SFX/UI/Generic/2.0/sfx_ui_button_primary"
		tooltipwidget = {{ city_wonder_tooltip = {{}} }}
		textbox = {{
			size = {{ 100% 100% }}
			using = HeaderFont fontsize = 15 fontsize_min = 12
			fontcolor = {{ 0.19 0.12 0.07 1 }} align = center|vcenter
			alwaystransparent = yes
			block "Label" {{ }}
		}}
	}}

{weather(town)}{pedestrian_type(keys, routes)}{pedestrian_type(keys, routes, near=True)}{town.scenes.types(equals, has, WORKS_DIR, siege_smoke)}{town.types(equals)}{town.ruin_types(equals)}
	type omni_city_view_window = base_window {{
		name = "omni_city_view_window"
		layer = top
		size = {{ 976 {WINDOW_HEIGHT} }}
		movable = yes
		visible = "[And( Player.Exists, {has('guest')} )]"

		top_window_header_for_layout_centered = {{
			position = {{ 0 0 }} size = {{ 100% 40 }}
			parentanchor = top|left widgetanchor = top|left
			blockoverride "Title_text" {{ text = "[{province}.GetName]" }}
		}}
{crest}{arrival(province)}		icon = {{
			position = {{ {MAP_X} {MAP_Y + MAP_HEIGHT} }} size = {{ {MAP_WIDTH} 55 }}
			texture = "gfx/icons/browser/white.dds"
			color = {{ 0.14 0.12 0.11 1 }} alwaystransparent = yes
		}}
		icon = {{
			position = {{ {MAP_X} {MAP_Y + MAP_HEIGHT} }} size = {{ {MAP_WIDTH} 1 }}
			texture = "gfx/icons/browser/white.dds"
			color = {{ 0.55 0.44 0.28 1 }} alwaystransparent = yes
		}}
{closeup(sheets, town)}		widget = {{
			size = {{ 976 {WINDOW_HEIGHT} }}
			visible = "[Not( {has('focus')} )]"
{indent(overview, chr(9))}			textbox = {{
				position = {{ 84 683 }} size = {{ 408 20 }}
				using = HeaderFont fontsize = 17 fontsize_min = 12 fontcolor = {{ {HEADING_GOLD} }} align = left|vcenter
				text = "[{visitor}.GetNameWithNoTooltip]" alwaystransparent = yes
			}}
{about_city}{indent(festival, chr(9))}		}}
{panels}		widget = {{
			size = {{ 214 {WINDOW_HEIGHT} }}
			visible = "[{has('focus')}]"
{indent(go_back, chr(9))}		}}
{face}		button_close = {{
			name = "omni_city_view_close_button"
			position = {{ -12 8 }}
			parentanchor = top|right widgetanchor = top|right
			tooltip = "CLOSE"
			onclick = "[{execute('close')}]"
		}}
	}}
}}
'''


def gui_actions(town):
    def button(name, validity, effect):
        return f'''{PREFIX}{name} = {{
	scope = country
	is_valid = {{ {validity} }}
	effect = {{ hidden_effect = {{ {effect} }} }}
	ai_is_valid = {{ always = no }}
}}
'''
    open_now = f"has_variable = {PREFIX}guest has_variable = {PREFIX}territory"
    whole_city = (f"omni_arena_forget = {{ VAR = {PREFIX}focus }} "
                  f"omni_arena_forget = {{ VAR = {PREFIX}zoom }}")
    at_zoom = lambda value: f"has_variable = {PREFIX}zoom var:{PREFIX}zoom = {value}"
    middle = look_at((WORLD_WIDTH/2, WORLD_HEIGHT/2))
    out = [
        button("close", "always = yes", f"{PREFIX}close = yes"),
        button("dismiss_card", f"{open_now} has_variable = {PREFIX}focus",
               f"set_variable = {{ name = {PREFIX}card_dismissed value = 1 }}"),
        button("overview", open_now, whole_city),
        # One step at a time: the whole city (no focus), far, usual (no variable), close.
        button("zoom_in", f"{open_now} NOT = {{ AND = {{ {at_zoom(2)} }} }}",
               f"if = {{ limit = {{ NOT = {{ has_variable = {PREFIX}focus }} }} {PREFIX}stroll_to = {{ FOCUS = {town.stroll} }} "
               f"set_variable = {{ name = {PREFIX}zoom value = 1 }} {PREFIX}look = {{ X = {middle[0]} Y = {middle[1]} }} }} "
               f"else_if = {{ limit = {{ {at_zoom(1)} }} remove_variable = {PREFIX}zoom }} "
               f"else = {{ set_variable = {{ name = {PREFIX}zoom value = 2 }} }}"),
        button("zoom_out", f"{open_now} has_variable = {PREFIX}focus",
               f"if = {{ limit = {{ {at_zoom(1)} }} {whole_city} }} "
               f"else_if = {{ limit = {{ {at_zoom(2)} }} remove_variable = {PREFIX}zoom }} "
               f"else = {{ set_variable = {{ name = {PREFIX}zoom value = 1 }} }}"),
        # The player's choice outlasts the visit.
        button("names", open_now, f"if = {{ limit = {{ has_variable = {PREFIX}names_off }} remove_variable = {PREFIX}names_off }} "
                                  f"else = {{ set_variable = {{ name = {PREFIX}names_off value = 1 }} }}"),
    ]
    for name, event in (("more", "omni_city_view.2"), ("items", "omni_items.1")):
        out.append(button(name, open_now + " exists = current_ruler",
                          f"{PREFIX}save_visit = yes {PREFIX}close = yes current_ruler = {{ trigger_event = {{ id = {event} }} }}"))
    out.append(button("festival", open_now + " has_variable = omni_festival_kind exists = current_ruler",
                      f"{PREFIX}save_visit = yes {PREFIX}close = yes omni_festival_find = {{ SITE = scope:omni_city_view_site }} "
                      "current_ruler = { omni_festival_tell = yes }"))
    out.append(button("focus_shrine", open_now + f" has_variable = {PREFIX}shrine",
                      f"{PREFIX}stroll_to = {{ FOCUS = {VISIT_IDS['shrine']} }} {PREFIX}aim_shrine = yes"))
    out.append(button("focus_wonder", open_now + f" has_variable = {PREFIX}wonder",
                      f"{PREFIX}stroll_to = {{ FOCUS = {town.focus['wonder']} }} {PREFIX}aim_wonder = yes"))
    stroll = f"{PREFIX}stroll_to = {{ FOCUS = {town.stroll} }}"
    for work in town.focus:
        out.append(button(f"look_{work}", open_now, f"{stroll} {PREFIX}look_at_{work} = yes"))
    # A ruin has no plot of its own any more, so it borrows the old number for as long as the view needs it.
    x, y = look_at(OLD_CITY[0])
    for i, work in enumerate((*RUINED, "old_city"), 1):
        look = (f"{PREFIX}look = {{ X = {x} Y = {y} }} set_variable = {{ name = {PREFIX}card_right value = 1 }}" if work == "old_city" else
                f"set_variable = {{ name = {PREFIX}lot_{work} value = var:{PREFIX}ruin_{work} }} {PREFIX}look_at_{work} = yes "
                f"set_variable = {{ name = {PREFIX}lot_{work} value = 0 }}")
        valid = open_now + f" has_variable = {PREFIX}ruin_{work} NOT = {{ var:{PREFIX}ruin_{work} = 0 }}"
        out.append(button(f"ruin_{work}", valid, f"{PREFIX}stroll_to = {{ FOCUS = {town.rubble} }} "
                          f"set_variable = {{ name = {PREFIX}ruin_name value = {i} }} {look}"))
        out.append(button(f"ruin_look_{work}", valid, f"{stroll} {look}"))
    for row in range(GROUND[1]):
        for column in range(GROUND[0]):
            x, y = look_at(((column+.5)*WORLD_WIDTH/GROUND[0], (row+.5)*WORLD_HEIGHT/GROUND[1]))
            out.append(button(f"stroll_{column}_{row}", open_now, f"{stroll} {PREFIX}look = {{ X = {x} Y = {y} }}"))
    for work in town.plain:
        out.append(button(f"focus_{work}", open_now + f" has_variable = {PREFIX}lot_{work} NOT = {{ var:{PREFIX}lot_{work} = 0 }}",
                          f"{PREFIX}stroll_to = {{ FOCUS = {town.focus[work]} }} {PREFIX}aim_{work} = yes"))
    for d in DISTRICTS:
        out.append(button(f"focus_{d.key}", open_now + f" has_variable = {PREFIX}{d.key}",
                          f"{PREFIX}stroll_to = {{ FOCUS = {d.id} }} {PREFIX}aim_{d.key} = yes"))
        if d.key == "arena":
            continue
        out.append(button(f"enter_{d.key}", open_now + f" exists = current_ruler has_variable = {PREFIX}{d.key} var:{PREFIX}{d.key} = 1",
                          f"{PREFIX}save_visit = yes current_ruler = {{ trigger_event = {{ id = omni_city_view.{10 + d.id} }} }}"))
    return GENERATED + "\n".join(out)


def status_effects(town):
    out = [GENERATED, f"{PREFIX}clear_destinations = {{\n"]
    for d in DISTRICTS:
        out.append(f"\tomni_arena_forget = {{ VAR = {PREFIX}{d.key} }}\n")
    out.extend(f"\tomni_arena_forget = {{ VAR = {PREFIX}{name} }}\n" for name in ("card_dismissed", "wonder", "shrine", *town.variables()))
    out.append(f"}}\n\n# Ruler event scope. Snapshot only this territory on open or return.\n{PREFIX}snapshot = {{\n")
    for d in DISTRICTS:
        var = PREFIX + d.key
        presence = f"\n\t\t\tscope:omni_city_view_site = {{ {d.presence} }}" if d.presence else ""
        out.append(f'''	if = {{
		limit = {{{presence}
			scope:omni_city_visitor = {{ {PREFIX}guest_is_here = yes }}
			{PREFIX}can_{d.key} = yes
		}}
		employer = {{ set_variable = {{ name = {var} value = 1 }} }}
	}}
''')
        if d.key == "market":
            out.append(f'''	else_if = {{
		limit = {{ scope:omni_city_view_site = {{ {d.presence} omni_festival_market_is_closed = yes }} }}
		employer = {{ set_variable = {{ name = {var} value = 3 }} }}
	}}
''')
        if d.presence:
            out.append(f'''	else_if = {{
		limit = {{ scope:omni_city_view_site = {{ {d.presence} }} }}
		employer = {{ set_variable = {{ name = {var} value = 2 }} }}
	}}
''')
    out.append(f'''	if = {{
		limit = {{ scope:omni_city_view_site = {{ has_great_work = yes }} }}
		employer = {{ set_variable = {{ name = {PREFIX}wonder value = 1 }} }}
	}}
	if = {{
		limit = {{ scope:omni_city_view_site = {{ is_holy_site = yes }} }}
		employer = {{ set_variable = {{ name = {PREFIX}shrine value = 1 }} }}
		{PREFIX}find_god = yes
	}}
}}

# Ruler event scope. Numbers the picture of the god this holy site belongs to.
{PREFIX}find_god = {{
''')
    for i, gods in enumerate(deity_pictures(ROOT).values(), 1):
        rows = "\n".join(f"\t\t\t\tprovince_deity = deity:{god}" for god in gods)
        out.append(f'''	{"else_if" if i > 1 else "if"} = {{
		limit = {{
			scope:omni_city_view_site = {{
				exists = province_deity
				OR = {{
{rows}
				}}
			}}
		}}
		employer = {{ set_variable = {{ name = {PREFIX}god value = {i} }} }}
	}}
''')
    out.append(f'''}}

# Country scope, once the map is laid out. Someone coming back out of a place finds the map where they left it.
{PREFIX}resume = {{
	if = {{
		limit = {{
			has_variable = {PREFIX}return has_variable = {PREFIX}return_site
			var:{PREFIX}return_site = {{ this = scope:omni_city_view_site }}
		}}
''')
    out.extend(f"\t\t{'else_if' if i else 'if'} = {{ limit = {{ var:{PREFIX}return = {d.id} has_variable = {PREFIX}{d.key} }} "
               f"set_variable = {{ name = {PREFIX}focus value = {d.id} }} {PREFIX}aim_{d.key} = yes }}\n" for i, d in enumerate(DISTRICTS))
    out.append(f'''	}}
	{PREFIX}forget_place = yes
''')
    out.append("}\n"+shared_effects()+memory(BUILDINGS))
    return "".join(out)


def atlas_selection(town, sheets):
    group_keys = set()
    for path in (ROOT / "common/cultures").glob("*.txt"):
        group_keys.update(re.findall(r"(?m)^([a-zA-Z_][\w]*)\s*=\s*\{", path.read_text(encoding="utf-8-sig")))
    assigned = set()
    out = [GENERATED, "# Ruler event scope. Select from the visited territory once per open.\n",
           f"{PREFIX}select_atlas = {{\n"]
    for i, style in enumerate(STYLES, 1):
        groups = style.groups.split()
        if set(groups) - group_keys or assigned.intersection(groups):
            raise ValueError(f"Unknown or duplicate culture groups for {style.key}")
        assigned.update(groups)
        conditional = "if" if i == 1 else "else_if"
        checks = "\n".join(f"\t\t\t\t\tprovince_dominant_culture_group = {g}" for g in groups)
        out.append(f'''	{conditional} = {{
		limit = {{
			scope:omni_city_view_site = {{
				OR = {{
{checks}
				}}
			}}
		}}
		employer = {{ set_variable = {{ name = {PREFIX}atlas value = {i} }} }}
	}}
''')
    for i, geography in enumerate(GEOGRAPHIES, len(STYLES)+1):
        style = geography.style
        culture_id = next(j for j, s in enumerate(STYLES, 1) if s.groups == style.groups)
        conditional = "if" if i == len(STYLES)+1 else "else_if"
        conditions = "\n".join(f"\t\t\t\t{condition}" for condition in geography.conditions)
        match = f"AND = {{ has_variable = {PREFIX}atlas var:{PREFIX}atlas = {culture_id} }}"
        if geography.general:
            match = f"OR = {{ NOT = {{ has_variable = {PREFIX}atlas }} {match} }}"
        out.append(f'''	{conditional} = {{
		limit = {{
			scope:omni_city_view_site = {{
{conditions}
			}}
			employer = {{ {match} }}
		}}
		employer = {{ set_variable = {{ name = {PREFIX}atlas value = {i} }} }}
	}}
''')
    out.append(f'''	# Two in three ordinary cities sprawl; the rest keep a regular circuit. The territory remembers.
	scope:omni_city_view_site = {{
		if = {{
			limit = {{ NOT = {{ has_variable = {PREFIX}plan }} }}
			random_list = {{
				2 = {{ set_variable = {{ name = {PREFIX}plan value = 1 }} }}
				1 = {{ set_variable = {{ name = {PREFIX}plan value = 2 }} }}
			}}
		}}
	}}
	if = {{
		limit = {{ scope:omni_city_view_site = {{ var:{PREFIX}plan = 2 }} }}
		employer = {{ set_variable = {{ name = {PREFIX}regular value = 1 }} }}
	}}
''')
    capital_offset = len(STYLES) + len(GEOGRAPHIES) + 1
    for i, capital in enumerate(NAMED_ATLASES, capital_offset):
        conditional = "if" if i == capital_offset else "else_if"
        wonder = capital.territory in CAPITAL_WONDERS or capital in WONDER_SITES
        standing = "" if wonder or capital.state or capital.territory in BORN_SMALL else "NOT = { has_province_rank = settlement }"
        out.append(f'''	{conditional} = {{
		limit = {{
			scope:omni_city_view_site = {{ this = p:{capital.territory} {capital.state or standing} }}
		}}
		employer = {{ set_variable = {{ name = {PREFIX}atlas value = {i} }} }}
	}}
''')
    village_offset = capital_offset + len(NAMED_ATLASES)
    other_destinations = "\n".join(f"\t\t\t\t\thas_variable = {PREFIX}{d.key}"
                                   for d in DISTRICTS if d.key not in ("folk", "gate"))
    for i, village in enumerate(VILLAGES, village_offset):
        # This chain extends the named-site chain so historic settlements keep
        # their bespoke maps. Culture and geography are otherwise superseded.
        terrain_checks = " ".join(f"terrain = {terrain}" for terrain in village.terrains)
        terrain = f"\n\t\t\t\tOR = {{ {terrain_checks} }}" if terrain_checks else ""
        out.append(f'''	else_if = {{
		limit = {{
			scope:omni_city_view_site = {{
				has_province_rank = settlement{terrain}
			}}
			employer = {{
				NOR = {{
{other_destinations}
				}}
			}}
		}}
		employer = {{ set_variable = {{ name = {PREFIX}atlas value = {i} }} }}
	}}
''')
    out.append(f"\temployer = {{ {PREFIX}lay_out = yes {PREFIX}set_scene = yes {PREFIX}set_monuments = yes {PREFIX}resume = yes }}\n}}\n")
    index = {sheet.key: i for i, sheet in enumerate(sheets)}
    spots = {work: {sheet.key: sheet.painted[work] for sheet in sheets if work in sheet.painted} for work in VISITED}
    spots["wonder"] = {sheet.key: sheet.wonder_at for sheet in sheets if sheet.wonder}
    out.append(town.lay_out(index, {sheet.key: sheet.sea for sheet in sheets}))
    out.append(town.aim(index, spots))
    out.append(town.scenes.script())
    return "".join(out)


ARENA_EVENT = '''
# One of the arena's five buttons. Like every other place, the map closes and the activity opens in its own window.
omni_city_view.13 = {
	type = country_event
	hidden = yes
	immediate = {
		if = {
			limit = {
				omni_city_view_arena_visit_valid = yes
				has_variable = omni_city_view_arena_activity
				OR = {
					AND = { var:omni_city_view_arena_activity = 1 omni_city_view_arena_can_duel = yes }
					AND = {
						OR = {
							var:omni_city_view_arena_activity = 2
							var:omni_city_view_arena_activity = 3
							var:omni_city_view_arena_activity = 4
						}
						omni_city_view_arena_local = yes
					}
					AND = { var:omni_city_view_arena_activity = 5 omni_city_view_arena_can_host = yes }
				}
			}
			if = {
				limit = { omni_city_view_arena_local = yes }
				scope:omni_city_visitor = { omni_tutorial_mark = { FLAG = leisure_visited } }
			}
			omni_city_view_remember_place = yes
			omni_city_view_close = yes
			omni_city_view_go_arena = yes
		}
		omni_arena_forget = { VAR = omni_city_view_arena_activity }
	}
}
'''


def events():
    out = [GENERATED + '''
namespace = omni_city_view

# Entry and return point. Keep character events on the player ruler.
omni_city_view.1 = {
	type = character_event
	hidden = yes
	immediate = { omni_city_view_open = yes }
}

# The arrival/event menu stays available for the visit's prose and situational options.
omni_city_view.2 = {
	type = character_event
	hidden = yes
	immediate = {
		if = {
			limit = {
				exists = scope:omni_city_visitor
				exists = scope:omni_city_view_site
				scope:omni_city_visitor = { omni_city_view_guest_is_here = yes }
			}
			trigger_event = { id = omni_items.7 }
		}
		else = { omni_city_view_open = yes }
	}
}

# Three months after a sack or a disaster: whatever is still standing was spared.
omni_city_view.90 = {
	type = province_event
	hidden = yes
	immediate = { omni_city_forget_spared = yes }
}

# How many scrolls the country owns, for the library's card.
omni_city_view.91 = {
	type = country_event
	hidden = yes
	immediate = { omni_city_view_count_scrolls_now = yes }
}
''']
    for d in DISTRICTS:
        if d.key == "arena":                # five buttons, one event
            out.append(ARENA_EVENT)
            continue
        out.append(f'''
omni_city_view.{10 + d.id} = {{
	type = character_event
	hidden = yes
	immediate = {{
		if = {{
			limit = {{
				exists = scope:omni_city_visitor
				exists = scope:omni_city_view_site
				scope:omni_city_visitor = {{ {PREFIX}guest_is_here = yes }}
				{PREFIX}can_{d.key} = yes
			}}
			employer = {{ {PREFIX}remember_place = yes {PREFIX}close = yes }}
			{PREFIX}go_{d.key} = yes
		}}
		else = {{ {PREFIX}open = yes }}
	}}
}}
''')
    return "".join(out)


def localization(town):
    people = "#Y [Province.GetPopulation('total')]/[Province.GetPopulationCapacityValue]#! People"
    civilization = "#Y [Province.GetCivilizationValue|0]/[Province.GetLocalCivilizationCap|0]#! Civilization"
    slots = "#Y [Province.GetTotalAmountOfBuildingLevels]/[Province.GetAllowedAmountOfBuildingLevels]#! Buildings"
    labels = {
        "arena_duel": "Duel",
        "arena_duel_tt": "Choose a bout, weapon and wager before stepping into the ring.",
        "arena_watch": "Watch Gladiators",
        "arena_watch_tt": "Pick a fighter and set an optional wager before watching the bout.",
        "arena_joust": "Joust",
        "arena_joust_tt": "Choose whether to watch or ride, then set an optional wager.",
        "arena_race": "Races",
        "arena_race_tt": "Choose the race, watch or ride, and set an optional wager.",
        "arena_tournament": "Royal Tournament",
        "arena_tournament_tt": "Requires your ruler in an owned city at peace, 100 personal gold, and no tournament cooldown. Calling it off after the announcement costs popularity.",
        "overview": "‹  City Map",
        "dismiss_card_tt": "Close details",
        "overview_tt": "Return to the full city map.\\n#Y Backspace#! does the same.",
        "zoom_in_tt": "Look closer.",
        "zoom_out_tt": "Step back. The last step shows the whole city.",
        "names_tt": "Show or hide the names of the buildings.",
        "capital_tt": "The capital of its country.",
        "city_line": f"{people}     {civilization}     {slots}",
        "city_line_tt": f"#T [Province.GetName]#!\\n{people}\\n{civilization}\\n{slots}",
        "city_about": f"[Province.GetRank.GetName]  ·  [Province.GetCulture.GetName]     {people}     {civilization}     {slots}",
        "more": "More Visits",
        "more_tt": "Read the arrival account and see other visits and local actions.",
        "watch_post": "Watch Post",
        "landmark": "Landmark of a metropolis",
        "landmark_about": "Raised when the city became a metropolis.",
        "shrine": "Holy Site",
        "shrine_tt": f"#T Holy Site#!  #Y {GOD_NAME}#!\\nPilgrims come from other provinces with offerings, and most of them leave with a small clay copy of the altar.\\n\\n#G Look closer to see the treasures kept here.#!",
        "shrine_belongs": "The god of this holy site",
        "shrine_empty": "No treasures are kept here yet.",
        "shrine_about": "Treasures kept at a holy site bless the whole province around it.",
        "enter_shrine": "Open Religion  ›",
        "enter_shrine_tt": "Close the map and open the religion screen, where treasures are moved between holy sites.",
        "wonder": "Great Wonder",
        "wonder_about": "A great wonder keeps blessing whoever holds the land it stands on.",
        "stroll": "Looking Around",
        "stroll_about": "Right-click anywhere to move there. Click a building to visit it.",
        "in_ruins": "In ruins",
        "ruins_text": "Nobody has come for the stone yet. Build it again and the ground will be cleared.",
        "old_city_text": "A city stood here. The village uses its bricks, and nobody grazes a goat there after dark.",
        "ruins_warm": "The beams are still warm.",
        "items": "Items",
        "items_tt": "Open the existing character items menu.",
    }
    for d in DISTRICTS:
        if d.key != "arena":
            labels["enter_" + d.key] = ENTRY_LABELS[d.key] + "  ›"
        labels[d.key] = d.name
        labels[d.key + "_tt"] = d.details
        missing = {
            "arena": "There is no circus building in this territory.",
            "folk": "There is no Folk teacher in this territory.",
            "gate": "There is no hostile visit here.",
        }
        labels[d.key + "_missing"] = missing.get(d.key, f"This territory has no {d.name.lower()} to visit.")
        labels[d.key + "_restricted"] = (
            "The arena is closed to this visitor. Eligible commanders can enter masked in hostile territory."
            if d.key == "arena"
            else "This building exists. The visitor must be here and have access to this territory."
        )
    labels["market_closed"] = "[Player.Custom('omni_festival_market_note')]"
    labels.update(town.localization())
    labels.update({f"wonder_caption_{key}": name for key, name in WONDER_LABELS.items()})
    return "l_english:\n" + "".join(f' {PREFIX}{key}:0 "{value}"\n' for key, value in labels.items())


def review_sheets(directory, keys):
    """Contact sheets of the painted maps, twelve to a page."""
    directory.mkdir(parents=True, exist_ok=True)
    for page, start in enumerate(range(0, len(keys), 12), 1):
        board = Image.new("RGB", (1530, 4*354), "#342c24")
        draw = ImageDraw.Draw(board)
        for i, key in enumerate(keys[start:start+12]):
            x, y = i % 3*510+8, i//3*354+6
            draw.text((x, y), key, fill="#f3dfb7", font_size=14)
            with Image.open(ROOT / TEXTURE_DIR / f"{key}_overview.dds") as atlas:
                board.paste(atlas.resize((494, 321), Image.Resampling.LANCZOS), (x, y+20))
        board.save(directory / f"city-maps-{page}.png")


def wonder_boxes(drawing):
    """Plan footprints of monuments already painted into the map."""
    if not hasattr(drawing, "capital"):
        return []
    drawing.grow()
    boxes = [(*drawing.capital.center, 142, 106)]
    if drawing.royal:
        x, y, _ = drawing.royal
        ux, uy = drawing.up(x, y)
        across = abs(ux) < abs(uy)
        boxes.append((x-ux*12, y-uy*12, 104 if across else 44, 44 if across else 104))
    if drawing.extra_wonder:
        _, kind, center = drawing.extra_wonder
        if kind == "library":
            boxes.append((*drawing.sites["library"][:2], 116, 92))
        elif center:
            boxes.append((*center, 112, 84))
    return boxes


def survey_cities():
    """Plan plots for every city, steering sister cities onto shared positions."""
    drawings, plans, reuse = dict(every_drawing()), {}, {}
    for key in drawings:
        if key.endswith("_regular"):
            continue
        drawing = drawings[key]()
        if key.startswith("village"):
            plans[key] = plan_village(drawing)
            continue
        group = [drawing, drawings[f"{key}_regular"]()] if key in TWO_PLANS else [drawing]
        family = family_of(drawing.style)
        mine = reuse.setdefault(family, {})
        x, y = drawing.point(*drawing.sites["library"][:2])
        cards = [gate_card(drawing), *([(x, y-52, VISITED["library"]*PX, 24*PX)] if key == "durobaeraste" else []), *([wonder_card(key, drawing)] if key in WONDER_LABELS else [])]
        plans[key], settled = plan_lots(group, wonder_boxes(drawing), cards, mine)
        if key == "durobaeraste":
            del plans[key]["library"]       # its library is the wonder itself
        for work, spot in settled.items():
            points = mine.setdefault(work, {})
            points[spot] = points.get(spot, 90)+4
    return plans


def resurvey(plans, keys):
    """Plan just these cities again, steering them onto plots their sister cities already use."""
    drawings = dict(every_drawing())
    families = {key: family_of(drawings[key]().style) for key in {**plans, **dict.fromkeys(keys)}
                if key != "inland" and not key.startswith("village")}
    for key in keys:
        drawing = drawings[key]()
        group = [drawing, drawings[f"{key}_regular"]()] if key in TWO_PLANS else [drawing]
        survey, reuse = Survey([drawings[key]()], []), {}
        for other, lots in plans.items():
            if other != key and families.get(other) == families[key]:
                for work, lot in lots.items():
                    points = reuse.setdefault(work, {})
                    spot = tuple(round(float(v)) for v in survey.straighten(lot.center))
                    points[spot] = points.get(spot, 90)+4
        x, y = drawing.point(*drawing.sites["library"][:2])
        cards = [gate_card(drawing), *([(x, y-52, VISITED["library"]*PX, 24*PX)] if key == "durobaeraste" else []),
                 *([wonder_card(key, drawing)] if key in WONDER_LABELS else [])]
        plans[key], _ = plan_lots(group, wonder_boxes(drawing), cards, reuse)
        if key == "durobaeraste":
            del plans[key]["library"]       # its library is the wonder itself
    return plans


def write_plots(path, plans):
    rows = [f'"{key}": ' + json.dumps({work: [lot.key, *lot.center] for work, lot in lots.items()}) for key, lots in plans.items()]
    path.write_text("{\n" + ",\n".join(rows) + "\n}\n", encoding="utf-8", newline="\n")


def saved_plots(fresh=None):
    """Plots stay where they are between builds. Pass --survey to plan them again."""
    path = ROOT / "content_source/city_view/plots.json"
    if fresh:
        write_plots(path, resurvey(saved_plots(), fresh))
    elif fresh is not None or not path.exists():
        write_plots(path, survey_cities())
    return {key: {work: Lot(art, (x, y)) for work, (art, x, y) in lots.items()}
            for key, lots in json.loads(path.read_text(encoding="utf-8")).items()}


def saved_grounds(plans, drawings, fresh=()):
    """Open ground outside each city, for whoever is camped or dancing on it. Cities new to the list are surveyed."""
    path = ROOT / "content_source/city_view/grounds.json"
    grounds = read_grounds(path) if path.exists() else {}
    wanted = [key for key in plans if key in fresh or key not in grounds]
    if wanted:
        reuse = {}
        for key, spots in grounds.items():
            for name, spot in spots.items() if key not in wanted else ():
                kind = name.rsplit("_", 1)[0]
                pool = reuse.setdefault(kind, {})
                pool[spot] = min(60, pool.get(spot, 24)+2)
        for key in wanted:
            group = [drawings[key]()] + ([drawings[f"{key}_regular"]()] if key in TWO_PLANS else [])
            grounds[key] = survey(group, plans[key], reuse)
        write_grounds(path, {key: grounds[key] for key in plans})
    return grounds


@dataclass(frozen=True)
class Sheet:
    """What the window needs to know about one painted map."""
    key: str
    painted: dict               # places drawn into the map itself: {work: sheet position}
    wonder: tuple               # caption box, or empty
    wonder_at: tuple            # middle of the wonder, or empty
    sea: int                    # 1 or 2 when ships can sail the left or right edge


def survey_sheet(key, drawing, lots):
    painted = {work: drawing.point(*drawing.sites[work][:2]) for work in ("gate", "library", "folk")
               if work in drawing.sites and work not in lots}
    monument = (wonder_card(key, drawing), wonder_center(drawing)) if key in WONDER_LABELS else ((), ())
    return Sheet(key, painted, *monument, drawing.sailing_lane())


def every_drawing():
    """Yield (key, factory) for each atlas in window order."""
    yield "inland", lambda: InlandDrawing(ROOT / "content_source/city_view/inland-atlas.html", DISTRICTS)
    for style in CULTURE_STYLES:
        yield style.key, partial(ProvinceDrawing, style, SEEDS[SAME_WALLS.get(style.key, style.key)])
    for capital in NAMED_ATLASES:
        yield capital.style.key, partial(SumKhayaDrawing if capital is SUM_KHAYA else CapitalDrawing, capital)
    for village in VILLAGES:
        yield village.style.key, partial(VillageDrawing, village)
    for style in CULTURE_STYLES:
        if style.key in TWO_PLANS:
            yield f"{style.key}_regular", partial(ProvinceDrawing, style, SEEDS[SAME_WALLS.get(style.key, style.key)], regular=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--review-dir", type=Path, help="Write contact sheets of the maps here.")
    atlases = parser.add_mutually_exclusive_group()
    atlases.add_argument("--only", nargs="+", metavar="ATLAS",
                         help="Repaint just these maps, e.g. bharamunta, and leave everything else alone.")
    atlases.add_argument("--named", action="store_true", help="Repaint the named city maps and update their scripts.")
    parser.add_argument("--works", action="store_true", help="Repaint just the building cutouts and weather.")
    parser.add_argument("--suburb-art", action="store_true", help="Repaint just the suburb cutouts.")
    parser.add_argument("--ruins", action="store_true", help="Repaint just the ruins and their smoke.")
    parser.add_argument("--scenes", nargs="*", metavar="ATLAS",
                        help="Repaint camps and fairs, and find ground for them outside every city, or just the ones named.")
    parser.add_argument("--scripts", action="store_true", help="Rewrite the scripts without repainting anything.")
    parser.add_argument("--survey", nargs="*", metavar="ATLAS",
                        help="Choose new plots before building: for every city, or for just the ones named.")
    args = parser.parse_args()
    drawings = dict(every_drawing())
    unknown = set(args.only or ()) - set(drawings)
    if unknown:
        raise SystemExit(f"Unknown atlas: {', '.join(sorted(unknown))}. Choose from: {', '.join(drawings)}")
    plans = saved_plots(args.survey)
    if args.suburb_art:
        wanted = {(family_of(drawings[key]().style), work, lot.key) for key, lots in plans.items()
                  for work, lot in lots.items() if work in SUBURBS}
        paint_works(ROOT, wanted)
        return
    named_keys = [capital.style.key for capital in NAMED_ATLASES]
    whole = not (args.only or args.named or args.works or args.ruins or args.scripts or args.scenes is not None)
    if args.scenes is not None or whole:
        paint_scenes(ROOT / WORKS_DIR)
        saved_grounds(plans, drawings, args.scenes or list(plans))
        print("painted the camps and the fairs", flush=True)
        if args.scenes is not None:
            return
    if args.only or args.named or whole:
        for key in args.only or (named_keys if args.named else drawings):
            drawing = drawings[key]()
            drawing.reserve(plans[key.removesuffix("_regular")], BY_KEY)
            atlas_assets(key, drawing.render())
            save_solids(key, drawing)
            print("painted", key, flush=True)
    if args.only:
        if args.review_dir:
            review_sheets(args.review_dir, args.only)
        return
    sheets, styles, routes, grounds = [], {}, {}, saved_grounds(plans, drawings)
    for key in drawings:
        drawing = drawings[key]()           # one at a time; each holds a full-size canvas
        if not key.endswith("_regular"):
            sheets.append(survey_sheet(key, drawing, plans[key]))
            styles[key] = drawing.style
        city = key.removesuffix("_regular")
        if not (SOLIDS / f"{key}.png").exists():
            painted = drawings[key]()
            painted.reserve(plans[city], BY_KEY)
            painted.render()
            save_solids(key, painted)
        routes[key] = routes_for(key, drawing, plans[city], ROOT / TEXTURE_DIR / f"{key}_near.dds",
                                 outdoors(grounds.get(city, {})), ROOT / WORKS_DIR)
    town = Townscape(ROOT, {key: plans[key] for key in styles}, styles, Scenes(grounds))
    if args.works or whole:
        footer_assets()
        wonder_card_asset()
        control_assets()
        paint_works(ROOT, town.wanted())
        paint_weather(ROOT / TEXTURE_DIR)
        print("painted the buildings and weather", flush=True)
    if args.ruins or whole:
        paint_all_ruins(ROOT, town.wanted(), town.hamlets)
        print("painted the ruins", flush=True)
    if args.works or args.ruins:
        return
    pedestrian_asset(ROOT / TEXTURE_DIR)
    write("gui/omni_city_view.gui", window_script(sheets, town, routes))
    write("common/scripted_effects/omni_city_view_atlas.txt", atlas_selection(town, sheets), bom=True)
    write("common/scripted_guis/omni_city_view.txt", gui_actions(town), bom=True)
    write("common/scripted_effects/omni_city_view_destinations.txt", status_effects(town), bom=True)
    write("events/omni_city_view.txt", events(), bom=True)
    write("common/customizable_localization/omni_monuments.txt", GENERATED+monuments.customizable(), bom=True)
    write("common/scripted_effects/omni_monuments.txt", GENERATED+monuments.effects(), bom=True)
    write("common/on_action/omni_monuments.txt", GENERATED+monuments.ON_ACTIONS, bom=True)
    write("localization/english/mechanics/omni_city_view_l_english.yml", localization(town), bom=True)
    if args.review_dir:
        review_sheets(args.review_dir, named_keys if args.named else list(drawings))


if __name__ == "__main__":
    main()
