"""Territory-specific landmarks and surveyed districts for the capital maps."""
from math import cos, pi, sin
from random import Random

from cultural_atlas import AtlasDrawing, INK, ellipse_points, rect, shade
from atlas_plots import softened
from sum_khaya_layout import LANES, PLOTS
from wonder_sites import CAPITAL_WONDERS


class CapitalDrawing(AtlasDrawing):
    def __init__(self, capital):
        self.capital = capital
        super().__init__(capital.style, 70429+capital.territory)
        self.extra_wonder = CAPITAL_WONDERS.get(capital.territory)
        rng = Random(capital.territory)
        for key, (x, y, rx, ry, dx, dy) in self.sites.items():
            if key != "gate":
                self.sites[key] = (x+rng.randrange(-10, 11), y+rng.randrange(-8, 9), rx, ry, dx, dy)
        x, y = capital.center
        if x < -60 and y > 0:
            self.move_site("guild", -139, 10)
            self.move_site("folk", -236, 166)
        elif y > 0:
            self.move_site("guild", -147, 147)
            self.move_site("tavern", 134, 205)
        else:
            self.move_site("library", -170, -186)
        if capital.composition == "cavern_gate":
            self.move_site("library", -43, -187)
        if capital.composition == "palace":
            self.move_site("academy", -102, -144)  # Magonis school across the main avenue.
            self.move_site("library", 115, -122)
        if capital.composition == "soul_fort":
            self.move_site("academy", 104, -156)
        if capital.composition == "shipyard":
            self.move_site("guild", -58, 174)
            self.move_site("folk", -238, 63)
        if capital.composition == "senate_forum":
            self.move_site("arena", 230, 89)
            self.move_site("market", -5, -25)
        if capital.composition == "marble_door":
            self.move_site("library", -93, -181)
        if capital.composition == "ruin" or capital.composition == "ziggurat":
            self.move_site("folk", -230, 118)
        if self.extra_wonder and self.extra_wonder[2]:
            wx, wy = self.extra_wonder[2]
            if wx > 100 and wy > 110:
                self.move_site("tavern", 48, 206)
            if wx < -140 and wy > 110:
                self.move_site("guild", -105, 83)

    def move_site(self, key, x, y):
        self.sites[key] = (x, y, *self.sites[key][2:])

    def near_site(self, x, y, margin=0):
        cx, cy = self.capital.center
        if ((x-cx)/(71+margin))**2 + ((y-cy)/(53+margin))**2 < 1:
            return True
        if self.style.landscape == "canals" and abs(x+301) < 17:
            return True
        if self.extra_wonder and self.extra_wonder[2]:
            wx, wy = self.extra_wonder[2]
            if ((x-wx)/(53+margin))**2 + ((y-wy)/(34+margin))**2 < 1:
                return True
        if self.capital.sparse or self.capital.composition in ("fracture", "fallen_court"):
            if (round(x*.37) + round(y*.61)) % 7 < 4:
                return True
        return super().near_site(x, y, margin)

    def paper_and_landscape(self):
        super().paper_and_landscape()
        scenery = self.style.landscape
        if scenery in ("jungle", "jungle_harbor", "taiga_harbor", "marsh_harbor", "forest_pass", "fungi_harbor"):
            for _ in range(340):
                x, y = self.rng.uniform(-560, 565), self.rng.uniform(-390, 390)
                if self.inside(x, y) or abs(y+18) < 19:
                    continue
                if scenery == "marsh_harbor":
                    for d in (-3, 0, 3):
                        self.line([(x+d, y+3), (x+d*.3, y-4)], "#7d875e", .65)
                else:
                    self.plant(x, y, self.rng.uniform(3, 12))
        if scenery in ("pass", "forest_pass", "cliffs", "mountain_harbor", "caldera", "marble_pass"):
            for side in (-1, 1):
                for j in range(13):
                    ridge = [(x, side*(248+j*7+24*sin(x*.017+j*.11)+28*cos(x*.008)))
                             for x in range(-610, 611, 24)]
                    self.line(ridge, "#a49177" if scenery != "caldera" else "#8d7569",
                              .65 if j % 4 else 1.35)
                for x in range(-590, 602, 24):
                    y = side*(330+24*sin(x*.017)+28*cos(x*.008))
                    self.line([(x, y), (x+7, y+side*12), (x+12, y+side*24)], "#978467", .75)
        if scenery == "marble_pass":
            for side in (-1, 1):
                for i in range(9):
                    contour = [(-620, side*(43+i*9)), (-507, side*(78+i*10)),
                               (-432, side*(116+i*10)), (-395, side*(174+i*9)),
                               (-335, side*(238+i*6))]
                    self.line(contour, "#9c8e79", 1.4 if i % 3 == 0 else .65)
        if self.capital.composition == "senate_forum":
            for land_y in (-137, -101, 43, 81, 113):
                land_x = self.harbor_shore(land_y)+18
                self.house(land_x, land_y, 15, 10, pi/2, "#8d9d8c", "gable")
        if scenery in ("salt_harbor", "flood_fields"):
            colors = ("#e4d2ae", "#f0dfbb", "#c7b58c") if scenery == "salt_harbor" else (
                "#abb18b", "#bfc29d", "#9ca677")
            for x, y in ((-457, -205), (428, -155), (433, 174), (-422, 176)):
                for i in range(4):
                    for j in range(3):
                        plot = rect(x+i*23-35, y+j*16-16, 21, 14, 0)
                        self.poly(plot, self.rng.choice(colors), "#a49a78", .7)
                        if scenery == "flood_fields":
                            self.line([(x+i*23-42, y+j*16-16), (x+i*23-28, y+j*16-16)], "#778965", .75)
        if scenery == "cavern":
            for x, y in ((-500,-189), (436,-198), (404,182), (-435,212), (0,-313)):
                for n in range(17):
                    points = [(x+j*16, y+n*5+24*sin(j*.61+n*.13)) for j in range(-6, 7)]
                    self.line(points, ("#887e71", "#afa18a", "#b7a68c")[n%3], .9)
                    for a, b in zip(points[::2], points[1::2]):
                        self.line([a, (b[0]-4, b[1]+6)], "#aa9a82", .55)

    def civic_works(self):
        if self.style.landscape == "canals":
            channels = [
                [(-301, -410), (-301, 273), (-334, 316), (-478, 346), (-625, 346)],
                [(-302, -206), (-484, -220), (-593, -258)],
                [(-305, 277), (-122, 287), (162, 291), (416, 319), (625, 337)],
            ]
            for path in channels:
                self.line(path, "#8e7855", 17)
                self.line(path, "#bba072", 14)
                self.line(path, "#90a799", 9)
                self.line([(x+2, y+2) for x, y in path], "#b3c3ab", 1)
            for y in (-163, -18, 99, 208):
                self.poly(rect(-301, y, 23, 15), "#c5ae81", INK)
                for dx in (-7, 0, 7):
                    self.line([(-301+dx, y-7), (-301+dx, y+7)], "#97815d", .65)

    def harbor_shore(self, y):
        if self.style.landscape == "lake":
            return -415 + 26*cos((y-95)*.010) + 7*sin(y*.023)
        phase = (self.capital.territory % 17 - 8)*.18
        bend = 43 if self.capital.tag in ("ZAK", "BLZ", "UP4") else 24
        return -433 + bend*cos(y*.009+phase) + 11*sin(y*.026-phase)

    def harbor_piers(self):
        historic = {
            "ddu_nuinop": ((-103, 48), (-50, 72), (0, 82), (58, 66), (102, 53)),
            "soveneria": ((-104, 67), (-49, 72), (0, 84), (54, 71)),
            "pdeso_second_city": ((-105, 76), (-53, 88), (0, 98), (54, 87), (105, 68)),
            "esenzeu_second_city": ((-95, 55), (-40, 76), (0, 88), (58, 71), (108, 51)),
            "siznl_fallen": ((0, 34), (70, 19)),
            "gailaththar": ((0, 43), (57, 41)),
            "gevanni": ((-96, 38), (-51, 57), (0, 68), (53, 55), (100, 36)),
            "dui_pattar": ((-60, 39), (0, 52), (68, 40)),
        }.get(self.style.key)
        if historic:
            return historic
        return {
            "EGA": ((-95, 66), (-45, 79), (0, 92), (58, 76), (103, 53)),
            "BLZ": ((-54, 40), (0, 77), (86, 54)),
            "ACY": ((-97, 55), (-34, 80), (0, 69), (56, 85)),
            "PT5": ((-95, 71), (-52, 82), (0, 60), (48, 81), (91, 69)),
            "JRE": ((-60, 58), (0, 85), (60, 58)),
            "MUI": ((-37, 41), (0, 76), (48, 62)),
            "SG5": ((-74, 51), (0, 58), (94, 51)),
            "UP4": ((-84, 42), (-28, 46), (0, 63), (57, 47)),
            "AS3": ((-40, 59), (0, 86), (75, 58)),
            "Q29": ((-42, 31), (0, 42), (38, 32)),
            "Q15": ((-58, 42), (0, 55)),
            "ZAK": ((-96, 72), (-51, 80), (0, 83), (46, 77), (102, 68)),
            "Q00": ((-77, 37), (-29, 42), (0, 54), (66, 44)),
            "Q03": ((-46, 51), (0, 65), (53, 52)),
        }.get(self.capital.tag, super().harbor_piers())

    def render(self):
        base = super().render()
        self.landmark()
        if self.extra_wonder and self.extra_wonder[2]:
            _, kind, (x, y) = self.extra_wonder
            self.historic_landmark(kind, x, y, scale=.82 if kind == "nazani_temple" else .68)
        return base

    def district(self, key):
        if key == "library" and self.capital.territory == 2478:
            x, y, *_ = self.sites[key]
            self.historic_landmark("academy_court", x, y, scale=.65)
            return
        super().district(key)

    def landmark(self):
        x, y = self.capital.center
        kind = self.capital.composition
        s = self.style
        stone = s.stone
        pale = shade(stone, 28)
        if self.historic_landmark(kind, x, y):
            return

        def slab(dx, dy, w, h, fill, edge=INK):
            self.poly(rect(x+dx, y+dy, w, h), fill, edge)

        def building(dx, dy, w, h, angle=0, color=None, roof=None):
            self.house(x+dx, y+dy, w, h, angle, color, roof)

        # The plinth isolates the landmark from streets, and is its own drawn
        # structure rather than a zoomable destination.
        if kind in ("hive", "caps", "aerie", "caravan", "pavilion"):
            self.oval(x+4, y+5, 67, 46, "#ac9775")
            self.oval(x, y, 66, 46, pale, INK, 12 if kind != "hive" else 6)
        else:
            slab(4, 5, 125, 89, "#a68f6b", None)
            slab(0, 0, 125, 89, pale)

        if kind == "palace":
            for w, h, offset in ((112,76,0), (94,65,-4), (74,52,-8)):
                slab(0, offset, w, h, stone)
            for dx in (-39, 0, 39):
                building(dx, -22, 30, 21, color="#687f91", roof="hip")
            for dx in (-40, 40):
                building(dx, 8, 35, 14, pi/2, "#80908e", "hip")
            self.oval(x, y+9, 13, 9, "#9eb2a6", INK, 12)
            for dx in range(-27, 28, 9):
                self.oval(x+dx, y+28, 2.8, 2.8, "#e7dcc3", INK, 10)
            for dy in (32, 35, 38):
                self.line([(x-25,y+dy), (x+25,y+dy)], INK, .75)
        elif kind == "pavilion":
            building(0, -25, 72, 20, color="#945d80", roof="hip")
            for side in (-1, 1):
                building(side*45, -2, 41, 12, pi/2, "#a57b90", "hip")
                for dy in (3, 19, 30):
                    self.plant(x+side*(24 if dy != 30 else 14), y+dy, 5)
            self.oval(x, y+9, 10, 8, "#a9b5a0", INK)
            for dx in range(-28, 29, 8):
                self.oval(x+dx, y-12, 2.5, 2.5, "#e4d4b9", INK, 8)
        elif kind in ("ziggurat", "ruin"):
            if kind == "ziggurat":
                for i in range(7):
                    slab(0, -i*2, 107-i*13, 69-i*9, shade(stone, -8+i*6))
                for dx in (-9, 9):
                    self.line([(x+dx,y+38),(x+dx,y-9)], INK, 1.2)
                for j in range(14):
                    self.line([(x-9,y+36-j*3),(x+9,y+36-j*3)], INK, .6)
                building(0, -17, 19, 11, color="#a97949", roof="flat")
            else:
                for i in range(3):
                    slab(0, -i*2, 109-i*12, 71-i*9, shade(stone, 1+i*6))
                for i in range(38):
                    dx, dy = self.rng.uniform(-42, 42), self.rng.uniform(-27, 24)
                    self.poly(rect(x+dx, y+dy, self.rng.uniform(3,11), self.rng.uniform(2,6), self.rng.random()),
                              shade(stone, self.rng.randint(-30, 20)), INK, .55)
                for dx in (-39, 33):
                    slab(dx, -14, 12, 11, shade(stone,-18))
        elif kind in ("chapter", "terraced", "court", "cavern_gate", "soul_fort"):
            for side in (-1, 1):
                slab(side*50, 0, 10, 74, stone)
                for dy in (-33, 33):
                    slab(side*52, dy, 18, 18, shade(stone,-7))
                    if kind == "soul_fort":
                        self.oval(x+side*52,y+dy,5,5,"#8d7298",INK,6)
            slab(0, -32, 95, 12, stone)
            if kind == "chapter":
                building(0, -12, 66, 21)
                building(0, 13, 20, 46, roof="hip")
                self.oval(x, y-12, 10, 10, shade(stone, 15), INK, 8)
            elif kind == "terraced":
                for j in range(4):
                    slab(0, -24+j*16, 84-j*9, 12, shade(stone, j*7))
                building(0, -25, 52, 16)
            elif kind == "cavern_gate":
                slab(0, -7, 75, 50, shade(stone,-30))
                for j in range(4):
                    slab(0, 3+j*5, 62+j*5, 9, shade(stone, -13+j*5))
                self.oval(x,y-12,19,14,"#5a514c",INK,10)
            else:
                building(0, -13, 53, 18)
                for dx in (-26, 26):
                    building(dx, 13, 33, 11, pi/2)
                if kind == "soul_fort":
                    self.oval(x,y+13,9,9,"#987aa7",INK,6)
        elif kind in ("hive", "caps"):
            for dx, dy in ellipse_points(0, 0, 47, 29, 6):
                building(dx, dy, 23, 18, roof="cap" if kind == "caps" else "round")
            self.oval(x+3, y+4, 27, 23, "#ae9474", INK, 6)
            self.oval(x, y, 25, 21, s.roofs[0], INK, 6)
            self.oval(x, y, 17, 14, shade(s.roofs[0], 26), INK, 6)
        elif kind in ("bell", "shrine", "caravan"):
            for dx in (-36, 36):
                building(dx, -5, 53, 13, pi/2, roof="hip")
            building(0, -23, 37, 14, roof="hip")
            self.oval(x, y+6, 12, 10, stone, INK, 8)
            if kind == "bell":
                self.oval(x,y+5,8,8,"#8b6a40",INK,10)
                self.line([(x-8,y+9),(x+8,y+9)], INK, 2)
            elif kind == "caravan":
                self.oval(x,y+6,7,6,"#859e8f",INK)
            else:
                slab(0, 6, 9, 13, shade(stone,-22))
        elif kind in ("shipyard", "raised", "granary"):
            for dx in (-35, 0, 35):
                slab(dx, 5, 27, 58, shade(stone, -12))
                building(dx, -2, 41, 20, pi/2)
                for dy in (20, 25, 30):
                    self.line([(x+dx-12,y+dy),(x+dx+12,y+dy)], INK,.7)
            if kind == "shipyard":
                for dy in (-32, 28):
                    self.oval(x+1, y+dy, 25, 5, "#a17148", INK, 10)
        elif kind == "aerie":
            for dx, dy in ((-34, -14), (34,-14), (-22,21), (22,21)):
                self.oval(x+dx,y+dy,17,14,stone,INK,8)
                building(dx,dy,21,17,roof="hip")
            building(0,-10,32,17,roof="swept")
            self.poly(ellipse_points(x,y+16,9,7,6), "#a9adaa", INK)
        elif kind == "longhall":
            building(0, -15, 94, 25, roof="steep")
            for dx in (-36, 36):
                building(dx, 17, 31, 15, roof="steep")
            self.oval(x, y+17, 11, 8, "#b68b58", INK)
        else:  # Civic arcades and council courts.
            building(0, -22, 100, 18, roof="barrel")
            for dx in (-46,46):
                building(dx, 8, 44, 13, pi/2, roof="barrel")
            for dx in range(-37,38,8):
                self.oval(x+dx,y-8,2.6,2.6,stone,INK,8)
            if kind == "council":
                slab(0, 12, 17, 12, stone)
                slab(0, 8, 9, 5, shade(stone,-27))
            else:
                self.oval(x,y+13,20,11,"#a3a894",INK)

    def historic_landmark(self, kind, x, y, scale=1):
        s = self.style
        stone = s.stone
        pale = shade(stone, 26)

        def slab(dx, dy, w, h, fill, angle=0):
            self.poly(rect(x+dx*scale, y+dy*scale, w*scale, h*scale, angle), fill, INK, .8)

        def hall(dx, dy, w, h, roof=None):
            self.house(x+dx*scale, y+dy*scale, w*scale, h*scale, 0, roof=roof)

        def ring(dx, dy, rx, ry, fill, count=24):
            self.oval(x+dx*scale, y+dy*scale, rx*scale, ry*scale, fill, INK, count)

        if kind == "nazani_temple":
            slab(0, 4, 127, 83, shade(stone, 30))
            slab(0, 0, 110, 72, "#d1b58b")
            slab(0, -6, 86, 54, "#ddc79f")
            self.house(x, y-12*scale, 75*scale, 30*scale, 0, "#8f5974", "hip")
            for dx in (-34, -23, -12, 0, 12, 23, 34):
                ring(dx, 11, 3.2, 3.2, "#eedbb4", 8)
            for i in range(5):
                slab(0, 22+i*4, 31+i*4, 3, "#cfaf83")
            for dx in (-43, 43):
                ring(dx, 23, 6, 6, "#bb925c", 8)
        elif kind == "senate_forum":
            slab(0, 0, 138, 86, pale)
            slab(0, 1, 121, 72, shade(stone, 15))
            hall(0, -27, 75, 19, "hip")
            for dx in (-55, 55):
                slab(dx, 7, 11, 55, stone)
                for dy in range(-13, 30, 7):
                    ring(dx, dy, 2.5, 2.5, "#e0ceb0", 8)
            for dy in range(-7, 36, 7):
                for dx in range(-45, 46, 9):
                    slab(dx, dy, 3, 1.6, "#a38a6a")
            slab(0, 15, 18, 11, stone)
            ring(0, 15, 4, 4, "#8a6b4d", 8)
        elif kind == "princely_court":
            for i in range(4):
                slab(0, -13+i*14, 125-i*12, 19, shade(stone, 19-i*4))
            hall(0, -25, 79, 22, "hip")
            for dx in (-33, 33):
                hall(dx, 7, 23, 17, "barrel")
                self.plant(x+dx, y+25, 6)
            for i in range(5):
                slab(0, 13+i*5, 18+i*3, 4, pale)
        elif kind == "marble_door":
            for dx in (-42, 42):
                slab(dx, 0, 39, 72, stone)
                slab(dx, -8, 29, 35, pale)
                hall(dx, -8, 23, 28, "step")
            slab(0, -16, 51, 20, pale)
            slab(0, -13, 19, 15, "#736759")
            for dx in (-46, 46):
                for dy in (-35, 35):
                    ring(dx, dy, 11, 10, shade(stone, 13), 8)
        elif kind == "clan_council":
            ring(0, 0, 65, 44, pale, 20)
            ring(0, 0, 48, 29, "#d1ba8e", 20)
            for i, (dx, dy) in enumerate(ellipse_points(0, 0, 53, 32, 8)):
                self.house(x+dx, y+dy, 21, 14, i*pi/4, roof="round")
            ring(0, 0, 12, 9, stone, 10)
            ring(0, 0, 5, 4, "#88644c", 8)
        elif kind == "axe_hall":
            slab(0, 0, 126, 82, shade(stone, 19))
            hall(0, -21, 87, 24, "steep")
            for dx in (-47, 47):
                hall(dx, 18, 22, 24, "steep")
            ring(0, 15, 15, 12, pale, 12)
            self.line([(x-7, y+22), (x+7, y+8)], "#8e6b44", 1.7)
            self.poly([(x+4,y+10),(x+7,y+6),(x+11,y+8),(x+8,y+13)], "#ac8951", INK, .6)
        elif kind in ("ashes", "grand_fane", "imperial_forum", "academy_court", "temple", "acropolis"):
            for w, h, dy in ((136, 92, 5), (122, 80, 1), (108, 70, -5)):
                slab(0, dy, w, h, pale)
            if kind == "ashes":
                hall(0, -19, 89, 24, "hip")
                for side in (-1, 1):
                    hall(side*44, 1, 17, 49, "hip")
                    ring(side*43, -29, 12, 12, shade(stone, -12), 8)
                    ring(side*43, -29, 8, 8, "#89988d", 8)
                ring(0, -19, 15, 14, "#90a49a", 12)
                ring(0, 17, 8, 6, "#b18a55", 8)
                for side in (-1, 1):
                    for dy in (13, 26):
                        hall(side*51, dy, 13, 7, "gable")
            elif kind == "grand_fane":
                ring(0, -13, 28, 21, stone, 12)
                hall(0, -15, 43, 33, "swept")
                for side in (-1, 1):
                    hall(side*43, -6, 17, 53, "swept")
                    ring(side*31, 22, 8, 6, "#9e937b", 8)
            else:
                hall(0, -18, 73, 22, "hip")
                for side in (-1, 1):
                    hall(side*44, 3, 16, 41, "barrel")
            for i in range(-28, 29, 8):
                ring(i, 2, 2.6, 2.6, "#e8d9b9", 8)
            for j in range(4):
                slab(0, 30+j*4, 42+j*4, 4, pale)
        elif kind in ("fracture", "rock_palace", "rock_temple", "runehall", "vault", "caldera_forge"):
            for i in range(5):
                slab(0, -21+i*12, 134-i*13, 15, shade(stone, -16+i*7))
            for dx in (-43, -22, 0, 22, 43):
                ring(dx, -14, 6, 7, "#555049", 8)
                if kind not in ("fracture", "vault"):
                    hall(dx, -24, 14, 11, "step")
            if kind == "vault":
                ring(0, 0, 17, 14, "#645e6b", 8)
                for dx, dy in ellipse_points(0, 1, 24, 13, 6):
                    ring(dx, dy, 4, 4, "#9b8baf", 5)
            elif kind == "fracture":
                for dx, dy in ((-32,-23), (-17,7), (-8,-15), (8,11), (15,34), (23,8), (42,27)):
                    slab(dx, dy, 24, 8, shade(stone,-21), dx*.027)
                self.line([(x-46,y-31),(x-13,y-3),(x+5,y-7),(x+15,y+17),(x+39,y+38)], "#655247", 2)
            elif kind == "caldera_forge":
                for dx in (-25, 0, 25):
                    ring(dx, 16, 9, 7, "#9b593d", 10)
                    ring(dx, 16, 4, 3, "#d0a16b", 8)
            else:
                hall(0, 2, 62, 18, "step")
        elif kind in ("prophet_court", "fallen_court", "spore", "root", "mound", "standing_stones", "theater"):
            for r in (1, .89, .73):
                ring(0, 0, 65*r, 44*r, pale if r != .89 else stone, 32)
            for i, (dx, dy) in enumerate(ellipse_points(0, 0, 44, 29, 10)):
                if kind in ("fallen_court", "standing_stones"):
                    angle = i*.8 if kind == "fallen_court" else 0
                    slab(dx, dy, 7, 11, shade(stone, -12), angle)
                elif kind == "theater":
                    if dy < 1:
                        self.line([(x+dx*.8,y+dy*.8),(x+dx*1.4,y+dy*1.4)], INK, .7)
                elif kind == "spore":
                    if i % 2 == 0:
                        ring(dx, dy, 10, 8, s.roofs[i%3], 12)
                elif kind == "prophet_court" and i % 2 == 0:
                    hall(dx, dy, 17, 13, "leaf")
            if kind == "root":
                for a in range(9):
                    angle = a*2*pi/9
                    self.line([(x,y),(x+16*cos(angle+.3),y+12*sin(angle+.3)),
                               (x+38*cos(angle),y+27*sin(angle))], "#756449", 2)
                self.plant(x, y, 20)
            elif kind == "mound":
                for r in (32, 24, 17, 10):
                    ring(0, -4, r, r*.66, shade(s.green, 31-r//3), 18)
            elif kind == "theater":
                slab(0, 19, 58, 15, shade(stone, 11))
            else:
                ring(0, 0, 14, 11, s.roofs[0] if kind == "spore" else stone, 8)
        elif kind in ("pass_keep", "watch", "sea_bastion", "shelf_landing", "lighthouse", "spire"):
            slab(0, 0, 125, 75, pale)
            for side in (-1, 1):
                slab(side*50, 0, 11, 68, stone)
                for dy in (-30, 30):
                    ring(side*49, dy, 11, 10, stone, 8)
            if kind in ("lighthouse", "spire"):
                for i in range(5):
                    ring(0, -i*3, 29-i*4, 26-i*3, shade(stone, i*7-6), 8)
                ring(0, -12, 8, 7, "#c69b57" if kind == "lighthouse" else "#89a49f", 8)
            else:
                hall(0, -17, 74, 20, "steep" if kind == "watch" else "step")
                for dx in (-22, 22):
                    hall(dx, 12, 26, 15)
        elif kind == "pyramids":
            slab(0,0,134,84,pale)
            for dx, dy, size in ((-28,-4,53),(29,-17,43),(35,23,30)):
                corners = rect(x+dx,y+dy,size,size)
                peak = (x+dx-5,y+dy-8)
                for i, a in enumerate(corners):
                    self.poly([a,corners[(i+1)%4],peak],shade(stone, 28-i*17),INK,.8)
        elif kind in ("pilgrim_steps", "drill_court", "guildhouses", "naval_school"):
            slab(0, 0, 131, 84, pale)
            if kind == "pilgrim_steps":
                for i in range(10):
                    slab(0, -20+i*6, 58+i*5, 6, shade(stone, 22-i*2))
                hall(0,-23,55,16,"hip")
            else:
                for dx in (-43, 0, 43):
                    hall(dx,-21,37,17,"barrel")
                for dx in (-50,50):
                    hall(dx,18,16,28,"gable")
                for dy in (-1,11,23):
                    for dx in (-27,-9,9,27):
                        ring(dx,dy,2,2,stone,6)
        else:
            return False
        return True


class SumKhayaDrawing(CapitalDrawing):
    """Curving waterfront lanes inside and outside the original city wall."""

    def __init__(self, capital):
        super().__init__(capital)
        self.move_site("market", -121, -44)
        self.move_site("library", 40, -190)
        self.move_site("academy", 207, -167)
        self.move_site("tower", 255, -71)
        self.move_site("arena", 216, 105)
        self.move_site("tavern", -224, 63)
        self.move_site("guild", -53, 128)
        self.move_site("folk", -290, 176)

    def harbor_shore(self, y):
        return -441+23*cos((y-37)*.012)+9*sin(y*.023)

    def harbor_piers(self):
        return ((-116, 50), (-61, 71), (-4, 91), (38, 59), (87, 78), (126, 52))

    def plots(self):
        return PLOTS

    def road_clip(self):
        return None

    def road_curves(self):
        return [(width, softened(softened(path))) for width, path in LANES]

    def approach(self):
        return [(-415, -10), (-380, -13), self.wall[0]]

    def near_site(self, x, y, margin=0):
        return x < self.harbor_shore(y)+10 or super().near_site(x, y, margin)

    def civic_works(self):
        super().civic_works()
        terrace = [(8,-123),(1,-63),(28,-26),(86,-21),(114,-56),(111,-108)]
        self.line(softened(terrace), "#a78e6a", 4)
        self.line(softened([(x+3,y+6) for x,y in terrace]), "#c6ad81", 2)
        for x,y in ((14,-99),(13,-66),(36,-37),(75,-33),(101,-53),(112,-87)):
            self.plant(x,y,5)
        for y in (-76,-15,42,83,131):
            self.house(self.harbor_shore(y)+8,y,17,6,pi/2,"#a58968","gable")
        self.poly(rect(149,-308,120,54,.07),"#cbb38a",INK)
        for y in (-325,-291):
            for x in range(102,204,14):
                self.house(x,y,10,10,.07,"#ab8f6a","gable")
        self.line([(149,-281),(144,-255),(152,-217)],"#c0a880",6)
