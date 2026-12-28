"""City outlines that grew instead of being drawn with a compass.

A plan starts from the culture's ideal wall, loses the bites in `cuts`, gains
the wards in `adds`, and always wraps around every landmark. Coordinates are
local paces with the main gate at (-346, -18), like SITES.
"""
from dataclasses import dataclass, replace
from math import cos, hypot, pi, sin
from random import Random

import cv2
import numpy as np

GATE = (-346, -18)
ORIGIN, SPAN = (700, 460), (1400, 920)


@dataclass(frozen=True)
class Plan:
    cuts: tuple = ()
    adds: tuple = ()
    lanes: tuple = ()               # streets that serve the added wards
    inner_wall: tuple = ()          # an older circuit swallowed by the city
    castra: tuple | None = None     # x, y, angle of a legionary fort in the wall
    citadel: tuple | None = None    # keep on the heights, with crags below it
    dome: tuple | None = None       # great domed fane at a headland
    water: tuple = ()               # an inlet or strait lapping the sea walls


PLANS = {
    # Rome: rambling Aurelian circuit, the Praetorian camp breaking its line, a tongue across the low ground.
    "aurelian": Plan(
        cuts=(((-380, -290), (-215, -290), (-205, -205), (-290, -120), (-380, -95)),
              ((-105, -300), (5, -300), (15, -212), (-75, -200)),
              ((400, -118), (400, 48), (285, 20), (262, -70)),
              ((-15, 300), (120, 300), (60, 238), (-25, 205)),
              ((-380, 150), (-265, 150), (-215, 210), (-250, 300), (-380, 300))),
        adds=(((228, -262), (352, -298), (386, -188), (262, -150)),
              ((140, 180), (262, 150), (372, 292), (340, 330), (232, 268)),
              ((-215, 150), (-70, 180), (-104, 352), (-160, 338), (-232, 236))),
        lanes=((9, ((175, -110), (240, -185), (330, -235))), (9, ((225, 150), (268, 215), (344, 304))),
               (9, ((-150, 130), (-148, 225), (-132, 332))), (7, ((-205, 215), (-140, 238), (-92, 222))),
               (7, ((206, 232), (262, 236), (318, 234)))),
        castra=(308, -222, -.28)),
    # Constantinople: a headland narrowing to the palace point, water on two sides, new land walls beyond the old.
    "headland": Plan(
        cuts=(((-250, -300), (150, -300), (92, -222), (-60, -200), (-205, -212)),
              ((120, 300), (400, 300), (400, 128), (292, 158), (190, 246)),
              ((-380, 190), (-300, 175), (-255, 300), (-380, 300))),
        adds=(((235, -205), (392, -164), (482, -92), (474, -38), (392, 44), (262, 142)),
              ((-268, 170), (-60, 190), (-30, 300), (-150, 338), (-262, 296))),
        lanes=((11, ((300, -18), (380, -48), (452, -68))), (8, ((214, -112), (300, -118), (402, -122))),
               (8, ((262, 62), (330, 22), (398, -4))), (9, ((-160, 130), (-150, 220), (-140, 324))),
               (7, ((-252, 238), (-150, 252), (-40, 246)))),
        inner_wall=((-292, 176), (-200, 198), (-104, 206), (-12, 246)),
        dome=(408, -66),
        water=((-440, -420), (-440, -318), (-300, -286), (-90, -262), (170, -262), (330, -226), (470, -150),
               (520, -60), (440, 60), (398, 180), (430, 420), (700, 420), (700, -420))),
    # Antioch: walls that climb the mountain to a citadel, shutting crags and goats inside with the citizens.
    "mountain_ward": Plan(
        cuts=(((-380, -300), (-232, -300), (-225, -205), (-300, -150), (-380, -120)),
              ((400, -60), (400, 70), (292, 40), (282, -40)),
              ((-60, 300), (60, 300), (40, 246), (-40, 224)),
              ((300, 300), (400, 300), (400, 150), (322, 150), (262, 230))),
        adds=(((-92, -190), (-66, -300), (18, -356), (122, -352), (214, -300), (268, -190)),
              ((-262, 130), (-110, 170), (-150, 318), (-232, 300), (-292, 214))),
        lanes=((8, ((66, -200), (34, -262), (66, -322))), (9, ((-190, 130), (-196, 214), (-190, 300))),
               (7, ((-262, 222), (-190, 234), (-132, 226)))),
        citadel=(72, -318)),
    # A prosperous town that walled its suburb and never tore down the old rampart.
    "annexed": Plan(
        cuts=(((-380, -300), (-262, -300), (-240, -212), (-330, -140), (-380, -140)),
              ((-60, 300), (62, 300), (34, 236), (-46, 214)),
              ((-380, 300), (-250, 300), (-262, 190), (-380, 140))),
        adds=(((236, -196), (392, -218), (472, -126), (452, 44), (486, 128), (388, 206), (252, 168)),
              ((-150, -230), (-20, -230), (-44, -318), (-120, -326))),
        lanes=((13, ((300, -18), (392, -30), (462, -46))), (8, ((388, -206), (378, -110), (396, 12), (398, 190))),
               (7, ((300, 104), (372, 112), (462, 124))), (7, ((280, -130), (362, -128), (454, -116))),
               (8, ((-86, -206), (-82, -256), (-84, -314)))),
        inner_wall=((298, -196), (322, -110), (326, -18), (318, 76), (302, 172))),
    # Wards strung along old paths, each with its own bulge of palisade.
    "straggling": Plan(
        cuts=(((-380, -300), (-222, -300), (-216, -214), (-262, -150), (-330, -92), (-380, -92)),
              ((-72, -300), (20, -300), (10, -214), (-62, -206)),
              ((400, -130), (400, 34), (290, 26), (252, -56), (268, -122)),
              ((-60, 300), (44, 300), (26, 222), (-36, 190)),
              ((-380, 48), (-306, 48), (-296, 150), (-190, 178), (-190, 300), (-380, 300))),
        adds=(((108, -214), (232, -204), (262, -316), (196, -330), (130, -296)),
              ((236, 60), (330, 84), (452, 168), (420, 224), (252, 178))),
        lanes=((9, ((172, -196), (190, -256), (202, -328))), (9, ((266, 116), (338, 148), (428, 194))),
               (7, ((134, -262), (188, -270), (240, -262))))),
    # A river-bend town: one flank swells out, the other is pinched to a waist.
    "crescent": Plan(
        cuts=(((-150, 300), (70, 300), (46, 226), (-30, 176), (-118, 190)),
              ((-380, -300), (-256, -300), (-244, -206), (-380, -96)),
              ((280, -300), (400, -300), (400, -140), (268, -204))),
        adds=(((-110, -190), (-120, -292), (20, -330), (150, -296), (176, -190)),
              ((250, -120), (396, -96), (424, 40), (376, 166), (252, 150)),
              ((60, 200), (196, 176), (214, 316), (122, 334))),
        lanes=((9, ((14, -196), (16, -250), (12, -318))), (8, ((-92, -262), (16, -272), (138, -262))),
               (10, ((286, -18), (352, 10), (412, 32))), (8, ((342, -84), (360, 36), (348, 146))),
               (8, ((132, 214), (156, 262), (162, 320))))),
    # Bastion town with an outwork thrown forward to cover the weak approach.
    "outwork": Plan(
        cuts=(((-380, -300), (-250, -300), (-236, -214), (-326, -140), (-380, -140)),
              ((286, 300), (400, 300), (400, 96), (300, 140), (252, 226)),
              ((-150, 300), (30, 300), (18, 232), (-128, 214))),
        adds=(((230, -140), (392, -196), (462, -84), (374, 32), (262, 18)),
              ((-60, -230), (76, -230), (58, -306), (6, -344), (-44, -306))),
        lanes=((9, ((300, -30), (360, -66), (440, -88))), (8, ((8, -206), (8, -262), (7, -330)))),
        castra=(352, -96, -.44)),
}
# A cape with the sea only to the north and the harbor on the gate side.
CAPE_WATER = ((-540, -470), (-540, -330), (-440, -316), (-300, -286), (-90, -262), (170, -262), (330, -268), (440, -300), (530, -340), (620, -385), (700, -450), (700, -460))
PLANS["cape"] = replace(PLANS["headland"], water=CAPE_WATER)
PLANS["hill_fort_cape"] = replace(PLANS["headland"], water=CAPE_WATER, dome=None, inner_wall=())
# The open side of a town whose other side is a mountain. mountain.py carries it up the rock.
PLANS["rock_seat"] = Plan(
    cuts=(((-380, -300), (-250, -300), (-238, -218), (-318, -140), (-380, -120)),
          ((-380, 300), (-262, 300), (-256, 214), (-330, 128), (-380, 110)),
          ((-40, -300), (70, -300), (48, -232), (-22, -226))),
    adds=(((-215, -210), (-90, -230), (-112, -304), (-190, -292)),))
PLANS["canal_city"] = Plan(
    # Babylon: a measured inner city on its canal, and a long outer rampart closing on the plain.
    cuts=(((-70, -300), (52, -300), (34, -216), (-52, -216)),
          ((322, -300), (400, -300), (400, -196), (330, -170))),
    adds=(((318, -176), (404, -120), (486, 34), (410, 122), (318, 196)),
          ((92, -230), (236, -230), (204, -332), (128, -326))),
    lanes=((13, ((300, -18), (386, -10), (478, 26))), (8, ((384, -112), (398, -20), (392, 116))),
           (8, ((162, -210), (164, -262), (166, -326)))),
    inner_wall=((330, -170), (342, -92), (344, -18), (346, 74), (336, 172)))
CITY_PLANS = {
    "tiuban": "canal_city", "tiuban_rebuilt": "canal_city",
    "dwarven": "outwork", "steppe": "crescent", "woodland_city": "straggling",
    "bharamunta": "aurelian", "ddu_nuinop": "aurelian", "yadjar": "aurelian", "valsiilsyngvw": "aurelian",
    "isernes": "aurelian", "wonder_2155": "aurelian",
    "durobaeraste": "cape", "pdeso": "annexed", "pdeso_second_city": "annexed",
    "heavenly_feather": "cape", "shellstone_port": "headland", "wonder_2548": "headland",
    "gorgerrabi": "rock_seat", "soveneria": "mountain_ward", "racgerrac": "rock_seat",
    "racgerrac_earthquake": "rock_seat", "sampan": "mountain_ward", "dui_ttaushu": "mountain_ward",
    "dui_pattar": "mountain_ward", "mountain_city": "mountain_ward", "wonder_1977": "mountain_ward",
    "wonder_6026": "mountain_ward", "wonder_1921": "rock_seat", "gailaththar": "rock_seat",
    "oznirath": "rock_seat", "jarahabi": "rock_seat",
    "arteonian": "annexed", "esenzeu": "annexed", "esenzeu_second_city": "annexed", "gevanni": "annexed",
    "saptabi": "annexed", "kyaxares": "annexed", "balthazaria": "annexed", "ddu_shuththuilrui": "annexed",
    "wonder_2306": "annexed", "wonder_662": "annexed", "adobe": "annexed",
    "forest_elven": "straggling", "northland": "straggling", "timber_port": "straggling", "ulvenar": "straggling",
    "wiaalda_garda": "hill_fort_cape", "iprnk": "straggling", "zsskarath": "straggling", "winter_city": "straggling",
    "wonder_1849": "straggling", "wonder_1889": "straggling", "wonder_5392": "straggling", "siznl": "straggling",
    "siznl_fallen": "straggling", "temraja": "straggling", "wonder_748": "straggling",
    "river_city": "crescent", "high_elven": "crescent", "shellstone": "crescent", "ussonbrifhaerme": "crescent",
    "bad_furqorin": "crescent", "mycelar": "crescent", "wonder_5896": "crescent", "wonder_2356": "crescent",
    "wonder_5343": "crescent", "dune_city": "crescent", "wonder_4733": "crescent",
    "zanic": "aurelian", "werhen": "annexed", "stilt": "straggling", "nurago": "crescent", "domed": "annexed",
    "hearth": "crescent", "hull": "crescent", "hull_port": "hill_fort_cape",
    "dragkhanic": "outwork", "zemmairthia": "outwork", "kulshem": "outwork", "starogod": "rock_seat",
    "skarvokh": "outwork", "hlivikkabi": "rock_seat", "wonder_2509": "outwork", "wonder_6314": "outwork",
    "wonder_2405": "outwork", "kolmluainnikkill": "rock_seat", "wonder_6432": "outwork",
}


# Later states of one city stand inside the same walls as the earlier ones.
SAME_WALLS = {"tiuban_rebuilt": "tiuban", "pdeso_second_city": "pdeso", "esenzeu_second_city": "esenzeu",
              "racgerrac_earthquake": "racgerrac", "siznl_fallen": "siznl", "winter_port": "winter_city",
              # The coastal and mountain versions of a people's city keep its streets, and so its plots.
              **{f"{key}_{land}": key for land in ("port", "hill") for key in (
                  "arteonian", "high_elven", "dwarven", "dragkhanic", "steppe", "adobe", "mycelar", "zanic", "werhen",
                  "stilt", "nurago", "domed", "forest_elven", "hearth")}}


def _paint(mask, polygon, value):
    cv2.fillPoly(mask, [np.array([(round(x+ORIGIN[0]), round(y+ORIGIN[1])) for x, y in polygon], np.int32)], value)


def _trace(mask, tolerance):
    shapes, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    shape = cv2.approxPolyDP(max(shapes, key=cv2.contourArea), tolerance, True)[:, 0]
    return [(float(x-ORIGIN[0]), float(y-ORIGIN[1])) for x, y in shape]


def irregular_wall(plan, ideal, footprints, seed):
    """Trace a wall around the ideal circuit, less its bites, plus its wards and every landmark."""
    seed = SAME_WALLS.get(seed, seed)
    rng = Random(seed)
    # The two imperial capitals show their plans in full; other cities each miss or stretch a piece.
    flagship = seed in ("bharamunta", "durobaeraste")
    wander = 9 if flagship else 17
    cuts = [c for c in plan.cuts if flagship or rng.random() < .82]
    adds = [a for i, a in enumerate(plan.adds) if flagship or i == 0 or rng.random() < .75]
    mask = np.zeros(SPAN[::-1], np.uint8)
    _paint(mask, ideal, 255)
    for polygon in cuts:
        _paint(mask, [(x+rng.uniform(-wander, wander), y+rng.uniform(-wander, wander)) for x, y in polygon], 0)
    for polygon in adds:
        _paint(mask, [(x+rng.uniform(-wander, wander), y+rng.uniform(-wander, wander)) for x, y in polygon], 255)
    for x, y, rx, ry in footprints:
        _paint(mask, [(x+rx*cos(i*pi/6), y+ry*sin(i*pi/6)) for i in range(12)], 255)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel), cv2.MORPH_OPEN, kernel)
    # The gate front stays straight so the road, quay and gatehouse still meet it.
    _paint(mask, ((-440, -74), (GATE[0], -74), (GATE[0], 40), (-440, 40)), 0)
    _paint(mask, ((GATE[0], -66), (-262, -66), (-262, 32), (GATE[0], 32)), 255)
    wall = _trace(mask, 7)
    # Start the circuit at the gate.
    pairs = list(zip(wall, wall[1:]+wall[:1]))
    index = min(range(len(pairs)), key=lambda i: _reach(GATE, *pairs[i]))
    ordered = wall[index+1:] + wall[:index+1]
    ordered = [p for p in ordered if hypot(p[0]-GATE[0], p[1]-GATE[1]) > 24]
    return [GATE, *ordered]


def _reach(p, a, b):
    dx, dy = b[0]-a[0], b[1]-a[1]
    t = min(1, max(0, ((p[0]-a[0])*dx + (p[1]-a[1])*dy)/((dx*dx+dy*dy) or 1)))
    return hypot(p[0]-a[0]-t*dx, p[1]-a[1]-t*dy)


def shoreline(water, wall):
    """Water kept a strand's width off the sea walls."""
    mask = np.zeros(SPAN[::-1], np.uint8)
    _paint(mask, water, 255)
    town = np.zeros_like(mask)
    _paint(town, wall, 255)
    mask[cv2.dilate(town, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (47, 47))) > 0] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    return _trace(mask, 2.2)
