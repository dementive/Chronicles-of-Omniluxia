"""Territory-specific landmarks and surveyed districts for the capital maps."""

from functools import cached_property
from math import cos, pi, sin
from random import Random

from cultural_atlas import AtlasDrawing
from geography import LIES
from kyaxares import draw_quarter, reserve_quarter
from mountain import Mountain
from outlines import shoreline
from outskirts import draw_outskirts, reserve_outskirts, survey_outskirts
from sunlit_ink import INK, ellipse_points, lit, mix, rect, rgb, shade
from atlas_plots import softened
from sum_khaya_layout import LANES, PLOTS
from wonder_sites import CAPITAL_WONDERS
from works import BY_KEY


class CapitalDrawing(Mountain, AtlasDrawing):
    def __init__(self, capital):
        self.capital = capital
        self.lie = LIES.get(capital.style.key)
        self.royal = None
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

    def footprints(self):
        prints = [*super().footprints(), (*self.capital.center, 96, 74)]
        if self.extra_wonder and self.extra_wonder[2]:
            prints.append((*self.extra_wonder[2], 78, 60))
        return prints

    # -- the land it stands on ----------------------------------------------
    def grow(self):
        if self.grown or self.depth is not None:
            return
        super().grow()
        if self.rock:
            self.seat_in_rock()
            self.royal = self.great_front_spot()
        if self.lie and self.lie.lake:
            self.inlet = shoreline(((-330, -420), (-318, -330), (-250, -286), (-70, -262), (150, -262), (262, -290), (330, -350), (360, -420)),
                                   self.wall)

    def wall_path(self):
        return self.rampart if self.depth is not None else super().wall_path()

    def ramparts(self, border):
        super().ramparts(border)
        for wall in self.far_walls if self.rock else ():
            super().ramparts(wall)
        if self.rock and self.postern:
            gate = self.sites["gate"]
            self.sites["gate"] = (*self.postern, *gate[2:])
            super().district("gate")
            self.sites["gate"] = gate

    def dry(self, x, y, r):
        return self.deep(x, y)+r < -3 and super().dry(x, y, r)

    def approach(self):
        if self.lie and self.lie.road == "along":
            return [(-470, -440), (-452, -190), (-428, -50), (-396, -20), self.wall[0]]
        return super().approach()

    def farms(self):
        return max(super().farms(), self.lie.farms if self.lie else 0)

    def reserve(self, lots, kinds):
        super().reserve({key: lot for key, lot in lots.items()
                         if key != "port" or not (self.lie and self.lie.farms) or self.harbor()}, kinds)
        self.lots = lots        # no port ever goes up inland, so the farms may have that ground

    def ridges(self):
        if not self.lie:
            super().ridges()
            return
        if self.lie.road == "along":
            self.lane(softened([(-396, -16), (-430, 40), (-456, 190), (-474, 440)]), 13)
            self.taken += [(-430, 40, 20), (-444, 110, 20), (-456, 190, 20), (-464, 280, 20), (-470, 360, 20)]
        if self.rock:
            self.raise_rock()
            for wall in self.far_walls:
                self.taken += [(x, y, 34) for x, y in wall]
            if self.postern:
                x, y = self.postern
                self.lane(softened([(x, y), (x+90, y+4), (x+190, y-9), (x+330, y+6)]), 12)
                self.taken += [(x+i*24, y, 22) for i in range(1, 14)]
        if self.lie.cliffs:
            self.sea_cliffs()
        self.ranges()

    def waterfront(self):
        if self.lie and self.lie.lake:
            self.lakeside()
        super().waterfront()

    def lakeside(self):
        """Still water under the walls, with a landing and a few small boats."""
        f, ragged = self.fx, []
        for a, b in zip(self.inlet, self.inlet[1:]+self.inlet[:1]):
            ragged += [(a[0]+(b[0]-a[0])*i/6+1.6*sin(a[0]+i), a[1]+(b[1]-a[1])*i/6+1.6*sin(a[1]+i*1.7)) for i in range(6)]
        self.flood(ragged)
        self.line(ragged, INK, .8)
        middle = min((p for p in ragged if abs(p[0]) < 160), key=lambda p: -p[1])
        self.block(rect(middle[0], middle[1]-13, 8, 34), "#9b7b58", 3)
        for x, y in ((-150, -345), (-40, -330), (95, -350), (200, -340), (30, -368)):
            self.boat(x, y, f.uniform(10, 16), f.uniform(0, 2*pi))

    def road_curves(self):
        roads = super().road_curves()
        if self.depth is None:
            return roads
        open_ground = []
        for width, path in roads:
            run = []
            for a, b in zip(path, path[1:]):
                steps = max(1, round(((a[0]-b[0])**2+(a[1]-b[1])**2)**.5/6))
                for i in range(steps):
                    p = a[0]+(b[0]-a[0])*i/steps, a[1]+(b[1]-a[1])*i/steps
                    if self.deep(*p) < -4:
                        if i == 0 or not run:
                            run.append(p)
                        last = p
                    elif run:
                        open_ground.append((width, [*run, last]))
                        run = []
            if run:
                open_ground.append((width, [*run, path[-1]]))
        open_ground = [(width, run) for width, run in open_ground
                       if len(run) > 1 and abs(run[0][0]-run[-1][0])+abs(run[0][1]-run[-1][1]) > 24]
        if self.rock.use != "farms":
            open_ground += [(7, [*run[::8], run[-1]]) for run in self.ledges]
        return [*open_ground, *((8, [*run[::8], run[-1]]) for run in self.contour(-8))]

    def crown_wards(self):
        super().crown_wards()
        if self.lie and self.lie.cleft:
            x, y = self.capital.center
            for side in (-1, 1):
                for dx, dy, r in ((-6, 60, 27), (30, 66, 20), (-40, 64, 21)):
                    self.crag(x+dx, y+side*dy, r, r*.8, .5)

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

    def civic_works(self):
        if self.rock:
            self.carve()
        if self.style.landscape == "canals":
            channels = [
                [(-301, -410), (-301, 273), (-334, 316), (-478, 346), (-625, 346)],
                [(-302, -206), (-484, -220), (-593, -258)],
                [(-305, 277), (-122, 287), (162, 291), (416, 319), (625, 337)],
            ]
            for path in channels:
                bank = mix(self.style.stone, self.mood.paper, .3)
                self.lift_line(path, 2.2, 16)
                self.line(path, INK, 16)
                self.line(path, bank, 14.6)
                self.line(path, INK, 10.4)
                self.lift_line(path, 0, 10)
                self.line(path, mix(self.mood.shallow, self.mood.deep, .45), 9.4)
                self.line([(x+2, y+2) for x, y in path], mix(self.mood.shallow, (255, 255, 255), .4), .6)
            for y in (-163, -18, 99, 208):
                self.block(rect(-301, y, 23, 13), mix(self.style.stone, self.mood.paper, .3), 5)
                for dx in (-7, 0, 7):
                    self.line([(-301+dx, y-6), (-301+dx, y+6)], mix(self.style.stone, INK, .4), .4)
            for x, y, a in ((-301, -105, pi/2), (-301, 52, pi/2), (-420, 330, .2), (20, 290, .03), (-430, -212, .1)):
                self.boat(x, y, 11, a, 0)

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

    @cached_property
    def outskirts(self):
        self.grow()
        return survey_outskirts(self)

    def draw_city(self):
        if self.style.key == "kyaxares":
            reserve_quarter(self)
        for quarter in self.outskirts:
            reserve_outskirts(self, quarter)
        super().draw_city()
        if self.style.key == "kyaxares":
            draw_quarter(self, BY_KEY)
        for quarter in self.outskirts:
            draw_outskirts(self, quarter)
        self.stacked = True     # courts, halls and colonnades rise from their own terraces
        self.landmark()
        if self.capital.composition not in ("ruin", "ziggurat"):
            self.attend(*self.capital.center)
        if self.extra_wonder and self.extra_wonder[2]:
            _, kind, (x, y) = self.extra_wonder
            scale = .82 if kind == "nazani_temple" else .68
            self.stacked = True
            self.historic_landmark(kind, x, y, scale=scale)
            self.attend(x, y, scale)

    def district(self, key):
        if key == "library" and self.capital.territory == 2478:
            x, y, *_ = self.sites[key]
            self.stacked = True
            self.historic_landmark("academy_court", x, y, scale=.65)
            self.stacked = False
            return
        super().district(key)

    def landmark(self):
        x, y = self.capital.center
        kind = self.capital.composition
        s = self.style
        stone = mix(s.stone, self.mood.paper, .18)
        pale = shade(stone, 28)
        if self.royal and kind in ("rock_palace", "fracture"):
            self.royal_court(x, y)
            return
        if self.historic_landmark(kind, x, y):
            return
        if kind in ("ziggurat", "ruin"):
            self.etemenazari(x, y) if kind == "ziggurat" else self.empty_ground(x, y)
            return

        def slab(dx, dy, w, h, fill, edge=INK):
            if edge:
                self.terrace(rect(x+dx, y+dy, w, h), fill, min(w, h))

        def building(dx, dy, w, h, angle=0, color=None, roof=None):
            self.house(x+dx, y+dy, w, h, angle, color, roof)

        # The plinth isolates the landmark from streets, and is its own drawn
        # structure rather than a zoomable destination.
        if kind in ("hive", "caps", "aerie", "caravan", "pavilion"):
            self.terrace(ellipse_points(x, y, 66, 46, 12 if kind != "hive" else 6), pale, 40)
        else:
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
                self.terrace(ellipse_points(x+dx, y+28, 2.8, 2.8, 10), "#e7dcc3", 5, True)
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
                self.terrace(ellipse_points(x+dx, y-12, 2.5, 2.5, 8), "#e4d4b9", 5, True)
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
                self.cone(ellipse_points(x, y-12, 10, 10, 8), shade(stone, 15), 9)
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
            self.cone(ellipse_points(x, y, 25, 21, 6 if kind == "hive" else 16), self.fade(s.roofs[0], -.1), 16)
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
                self.terrace(ellipse_points(x+dx, y+dy, 17, 14, 8), stone, 28)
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
                self.terrace(ellipse_points(x+dx, y-8, 2.6, 2.6, 8), lit(stone, .3), 5, True)
            if kind == "council":
                slab(0, 12, 17, 12, stone)
                slab(0, 8, 9, 5, shade(stone,-27))
            else:
                self.oval(x,y+13,20,11,"#a3a894",INK)

    def royal_court(self, x, y):
        """The forecourt of the Racgerri galleries, between two guard halls."""
        pale, broken = lit(mix(self.style.stone, self.mood.paper, .3), .2), self.rock.broken
        self.block(rect(x, y, 122, 78), pale, 1.4)
        self.paving(rect(x, y, 122, 78), pale)
        for side in (-1, 1):
            self.house(x+side*50, y-4, 58, 15, pi/2)
        self.block(ellipse_points(x, y-10, 10, 9, 16), lit(pale, .25), 2.4)
        self.block(ellipse_points(x, y-10, 3, 3, 10), lit(pale, .4), 3 if broken else 11, .6)
        for dx in (-26, 26):
            for dy in (-22, 4, 28):
                if not broken or dy == 4:
                    self.block(ellipse_points(x+dx, y+dy, 2, 2, 9), lit(pale, .35), 8, .5)
        if broken:
            for dx, dy in ((-34, 18), (12, 10), (40, -20), (-8, -28)):
                self.boulders(x+dx, y+dy, 9, 7)

    def terrace(self, points, fill, breadth, column=False, rise=None):
        """Raise one course of a monument above whatever it stands on."""
        dark = sum(rgb(fill)) < 330
        height = 0 if dark else 6.5 if column else .5 if breadth < 5 else 1.8 if breadth < 30 else 1.3
        self.lift(points, rise or height)
        self.poly(points, fill, INK, .8 if breadth > 8 else .5)
        if len(points) == 4 and breadth > 13:
            self.paving(points, fill)

    def attend(self, x, y, reach=1):
        """Pilgrims, planting and banners that tell a wonder from a warehouse."""
        self.stacked = False
        self.crowd(x, y+44*reach, 34*reach, 4, 26)
        self.crowd(x, y+20*reach, 26*reach, 7*reach, 12)
        for side in (-1, 1):
            self.flag(x+side*57*reach, y+38*reach)
            for dy in (-30, -6, 18):
                self.plant(x+side*72*reach, y+dy*reach, 4.4)

    def empty_ground(self, x, y):
        """Where Etemenazari stood. The Zani left no stone on another, so there is only the scar."""
        f = self.fx
        self.stacked = False
        dust = mix(self.mood.paper, "#b08a5c", .30)
        scar = [(px+f.uniform(-4, 4), py+f.uniform(-4, 4)) for px, py in
                [(x-66, y-46), (x-20, y-50), (x+34, y-46), (x+66, y-44), (x+68, y+4), (x+64, y+46),
                 (x+12, y+50), (x-38, y+47), (x-67, y+43), (x-69, y-4)]]
        self.poly(scar, dust)
        # The old footings survive only as paler ground, terrace within terrace.
        for i in range(4):
            self.poly(rect(x, y, 112-i*25, 78-i*18), lit(dust, .10+i*.07), mix(dust, INK, .16), .35)
        for _ in range(420):
            self.dot(x+f.uniform(-62, 62), y+f.uniform(-43, 43), f.uniform(.15, .4), mix(dust, INK, .35))
        for _ in range(16):
            self.tuft(x+f.uniform(-60, 60), y+f.uniform(-42, 42))
        for px, py, r in ((x-52, y-33, 3.4), (x+55, y+28, 3), (x+47, y-36, 2.4)):
            self.plant(px, py, r, "bare")
        # A surveyor has pegged out the first stair with cord and a measuring reed.
        stair = rect(x, y+30, 20, 17)
        self.line(stair+stair[:1], "#f7ecd0", .55)
        for px, py in stair:
            self.block(ellipse_points(px, py, .9, .9, 7), "#a98a62", 3, .4)
        for k in (-.3, 0, .3):
            self.line([(x-10, y+30+k*17), (x+10, y+30+k*17)], "#f7ecd0", .4)
        self.person(x+13, y+34)
        self.line([(x+14, y+36), (x+21, y+27)], INK, .9)
        self.line([(x+14, y+36), (x+21, y+27)], "#d9b56a", .5)
        # Families still leave wreaths along the southern edge.
        for i in range(9):
            px = x-40+i*10+f.uniform(-2, 2)
            self.oval(px, y+44, 1.5, 1.3, None, mix(self.style.green, "#5f7a3e", .6), 10, .8)
            self.dot(px+.9, y+43.2, .45, "#c9573f")
            if i % 2:
                self.person(px, y+47.5)
        for _ in range(4):
            self.beast(x+f.uniform(-46, -16), y+f.uniform(-26, 2), f.uniform(0, 6), .7, "#efe3cb")

    def etemenazari(self, x, y):
        """The Great Ziggurat restored: seven planted terraces, three stairs, a golden house on top."""
        f = self.fx
        self.stacked = False
        court = mix(self.style.stone, self.mood.paper, .45)
        self.block(rect(x, y, 136, 98), court, 1.4)
        self.paving(rect(x, y, 136, 98), court)
        # Precinct wall with recessed bays and corner towers.
        for px, py, w, h in ((x, y-48, 134, 4), (x-66, y, 4, 96), (x+66, y, 4, 96), (x-42, y+48, 50, 4), (x+42, y+48, 50, 4)):
            self.block(rect(px, py, w, h), lit(court, .12), 6, .6)
        glaze = ("#d9b878", "#c79a5c", "#b4784c", "#c9a052", "#4f86a0", "#e0c078", "#3f79a0")
        rise, wide, deep = 4.4, 108, 74
        for i, color in enumerate(glaze):
            w, h = wide-i*13.4, deep-i*9.2
            top = 2+(i+1)*rise
            tone = mix(color, self.mood.paper, .16)
            self.lift(rect(x, y, w, h), top)
            self.poly(rect(x, y, w, h), tone, INK, .85)
            for u in range(int(w/3.6)):             # buttresses ripple along every face
                px = x-w/2+1.8+u*3.6
                for side in (-1, 1):
                    self.poly(rect(px, y+side*(h/2-1), 1.7, 1.9), lit(tone, .28 if u % 2 else -.14))
            for v in range(int(h/3.6)):
                py = y-h/2+1.8+v*3.6
                for side in (-1, 1):
                    self.poly(rect(x+side*(w/2-1), py, 1.9, 1.7), lit(tone, .28 if v % 2 else -.14))
            self.poly(rect(x, y, w-4, h-4), None, mix(tone, INK, .45), .4)
            if i in (0, 2, 4):                       # hanging gardens
                self.stacked = True
                for side in (-1, 1):
                    for u in range(int(w/9)):
                        px = x-w/2+7+u*9
                        if abs(px-x) > 9 and px < x+w/2-4 and f.random() < .85:
                            self.plant(px, y+side*(h/2-3.1), f.uniform(1.8, 2.5), "leafy")
                self.stacked = False
        summit = 2+7*rise
        # The great stair climbs the south face; its flankers meet it at the second terrace.
        for j in range(34):
            t = j/33
            py = y+deep/2+13-t*(deep/2+13-9.5)
            step = rect(x, py, 11, 1.35)
            self.lift(step, 1.4+t*(summit-1.4))
            self.poly(step, lit("#ead09a", .25 if j % 2 else -.02), mix("#a98a62", INK, .3), .25)
        for side in (-1, 1):
            self.line([(x+side*6, y+deep/2+13), (x+side*6, y+9.5)], INK, 1.1)
            self.line([(x+side*6, y+deep/2+13), (x+side*6, y+9.5)], "#e7c56f", .6)
            for j in range(15):
                t = j/14
                step = rect(x+side*(47-t*39), y+deep/2+3.4, 2.6, 5)
                self.lift(step, 1.4+t*rise*2)
                self.poly(step, lit("#dcbf88", .22 if j % 2 else 0), mix("#a98a62", INK, .3), .25)
        # The house of Summsir: blue-glazed walls, gold roof, horns at the corners.
        self.stacked = True
        self.block(rect(x, y-1, 21, 13.5), "#3f79a0", 4, .8)
        gold = "#f0c04a"
        self.poly(rect(x, y-1, 18.6, 11.2), lit(gold, .15), INK, .6)
        for k in (.72, .46):
            self.poly(rect(x, y-1, 18.6*k, 11.2*k), None, mix(gold, INK, .4), .4)
        self.dome(x, y-1, 4.4, 4.1, gold, 5, 10, "#fff4c8")
        for dx in (-9.6, 9.6):
            for dy in (-7, 5):
                self.block(ellipse_points(x+dx, y+dy, 1.2, 1.2, 8), "#ffe08a", 3, .45)
        self.stacked = False
        # Incense at the summit, braziers and banners below.
        self.smoke[:0] = [self.point(x-9.6, y+5), self.point(x+9.6, y+5)]
        for dx in (-58, -34, 34, 58):
            self.block(ellipse_points(x+dx, y+43, 2, 2, 9), "#a5763c", 4, .5)
            self.dot(x+dx, y+43, 1.3, "#f0983a")
            self.dot(x+dx, y+43, .7, "#ffe9a0")
        for dx in (-62, 62):
            for dy in (-44, 44):
                self.square_tower(x+dx, y+dy, 9, 11, 0, "#d9b878")
                self.flag(x+dx, y+dy, "#c98a2c")
        # Processions climb and circle for the restored rites.
        for j in range(17):
            self.stacked = True
            self.person(x+f.uniform(-4, 4), y+deep/2+11-j*2)
            self.stacked = False
        self.crowd(x, y+45, 26, 3, 40)
        for side in (-1, 1):
            self.crowd(x+side*60, y, 2.4, 36, 16)

    def historic_landmark(self, kind, x, y, scale=1):
        s = self.style
        stone = mix(s.stone, self.mood.paper, .18)
        pale = shade(stone, 26)

        def slab(dx, dy, w, h, fill, angle=0, rise=None):
            self.terrace(rect(x+dx*scale, y+dy*scale, w*scale, h*scale, angle), fill, min(w, h)*scale, rise=rise)

        def hall(dx, dy, w, h, roof=None):
            self.house(x+dx*scale, y+dy*scale, w*scale, h*scale, 0, roof=roof)

        def dome(dx, dy, rx, ry, color, height):
            self.dome(x+dx*scale, y+dy*scale, rx*scale, ry*scale, color, height*scale)

        def ring(dx, dy, rx, ry, fill, count=24, rise=None):
            self.terrace(ellipse_points(x+dx*scale, y+dy*scale, rx*scale, ry*scale, count), fill, min(rx, ry)*2*scale,
                         column=rx <= 3.3, rise=rise)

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
                    ring(dx, dy, 11, 10, shade(stone, 13), 8, 9)
                    ring(dx, dy, 7, 6.4, shade(stone, -12), 8, .5)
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
                    ring(side*43, -29, 12, 12, shade(stone, -12), 8, 9)
                    dome(side*43, -29, 9, 9, "#7fa39a", 9)
                ring(0, -19, 17, 16, shade(stone, 6), 12, 3)
                dome(0, -19, 15, 14, "#7fa39a", 13)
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
                ring(i, 5 if kind == "grand_fane" else 2, 2.6, 2.6, "#e8d9b9", 8)
            for j in range(4):
                slab(0, 30+j*4, 42+j*4, 4, pale)
        elif kind in ("fracture", "rock_palace", "rock_temple", "runehall", "vault", "caldera_forge"):
            for i in range(5):
                slab(0, -21+i*12, 134-i*13, 15, shade(stone, -16+i*7))
            for dx in (-43, -22, 0, 22, 43):
                ring(dx, -14, 6, 7, "#4b443f", 8)
                if kind not in ("fracture", "vault"):
                    hall(dx, -24, 14, 11, "step")
            if kind == "vault":
                # The vault stands open: a well of crystal taller than its own doors.
                ring(0, 0, 25, 19, "#4c4658", 14)
                for r in (22, 17):
                    self.oval(x, y, r*scale, r*.76*scale, None, "#a08fd6", 20, .5)
                shards = [(dx, dy, 7.5, 15) for dx, dy in ellipse_points(0, 0, 14, 10, 7)] + [(0, -1, 11, 24)]
                for i, (dx, dy, r, tall) in enumerate(shards):
                    lean = i*2*pi/7
                    ring_ = ellipse_points(x+dx*scale, y+dy*scale, r*scale, r*.8*scale, 6, lean)
                    tip = (x+(dx+r*.3*cos(lean))*scale, y+(dy+r*.3*sin(lean))*scale)
                    self.cone(ring_, ("#9a86d8", "#7fb0d6", "#b99be0")[i % 3], tall*scale, ribs=False, peak=tip)
                    for corner in ring_:
                        self.line([tip, corner], INK, .4)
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
                    fallen = kind == "fallen_court" and i % 3 == 1
                    slab(dx, dy, 7, 11, shade(stone, -12), angle, rise=2 if fallen else 11)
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
                for a in range(9):
                    angle = a*2*pi/9
                    self.line([(x, y), (x+30*scale*cos(angle+.2), y+22*scale*sin(angle+.2)),
                               (x+50*scale*cos(angle), y+34*scale*sin(angle))], INK, 3.6)
                    self.line([(x, y), (x+30*scale*cos(angle+.2), y+22*scale*sin(angle+.2)),
                               (x+50*scale*cos(angle), y+34*scale*sin(angle))], "#947a58", 2.5)
                self.plant(x, y, 27, "leafy")
                for dx, dy, r in ((-13, 6, 13), (12, 8, 12), (3, -13, 13)):
                    self.plant(x+dx*scale, y+dy*scale, r*scale, "leafy")
                for _ in range(16):
                    a, d = self.fx.uniform(0, 2*pi), self.fx.uniform(4, 24)
                    self.dot(x+d*cos(a)*scale, y+d*sin(a)*scale, .85, "#f6dc7e")
            elif kind == "mound":
                turf = mix(self.foliage(), self.mood.paper, .12)
                self.cone(ellipse_points(x, y-3*scale, 38*scale, 26*scale, 30), turf, 17*scale, ribs=False)
                climb = [(x+(37-i*.62)*scale*cos(i*.24), y+(-3+(25-i*.42)*sin(i*.24))*scale) for i in range(56)]
                self.line(climb, INK, 2.3)
                self.line(climb, lit(self.mood.paper, .3), 1.6)
                for px, py in ellipse_points(0, -3, 40, 28, 18):
                    ring(px, py, 2, 1.8, stone, 7, 3)
                ring(0, -3, 3.4, 3, stone, 7, 7)
            elif kind == "theater":
                slab(0, 19, 58, 15, shade(stone, 11))
            else:
                ring(0, 0, 14, 11, s.roofs[0] if kind == "spore" else stone, 8)
        elif kind in ("pass_keep", "watch", "sea_bastion", "shelf_landing", "lighthouse", "spire"):
            slab(0, 0, 125, 75, pale)
            for side in (-1, 1):
                slab(side*50, 0, 11, 68, stone, rise=7)
                for dy in (-30, 30):
                    ring(side*49, dy, 11, 10, stone, 8, 6)
                    ring(side*49, dy, 7.5, 6.8, shade(stone, -16), 8, .5)
            if kind in ("lighthouse", "spire"):
                for i, rise in enumerate((3, 5, 6, 7)):
                    r = 29-i*5
                    ring(0, 0, r, r*.94, shade(stone, i*8-8), 8, rise)
                    for px, py in ellipse_points(0, 0, r*.86, r*.81, 8, pi/8):
                        ring(px, py, 1.5, 1.5, lit(stone, .4), 6, 1.5)
                if kind == "lighthouse":
                    ring(0, 0, 11, 10.4, lit(stone, .3), 12, 2)
                    for r, tone in ((9, "#a8541f"), (7.4, "#f0983a"), (5, "#fbd46a"), (2.6, "#fff4c8")):
                        self.oval(x, y, r*scale, r*.94*scale, tone, None, 16)
                    self.oval(x, y, 9*scale, 8.5*scale, None, INK, 16, .7)
                    self.smoke[:0] = [self.point(x, y)]*2
                else:
                    self.cone(ellipse_points(x, y, 13*scale, 12.4*scale, 12), "#7fa3b4", 15*scale)
                    for i in range(26):     # loom threads spiral up to the tip
                        a, r = i*.55, (13-i*.5)*scale
                        b, q = (i+1)*.55, (13-(i+1)*.5)*scale
                        self.line([(x+r*cos(a), y+r*sin(a)), (x+q*cos(b), y+q*sin(b))], "#f3e6bd", .6)
                    self.dot(x, y, 1.5, "#f6dc7e")
            else:
                hall(0, -17, 74, 20, "steep" if kind == "watch" else "step")
                for dx in (-22, 22):
                    hall(dx, 12, 26, 15)
        elif kind == "pyramids":
            slab(0,0,134,84,pale)
            for dx, dy, size in ((-28,-4,53),(29,-17,43),(35,23,30)):
                corners = rect(x+dx,y+dy,size,size)
                self.cone(corners, stone, size*.55, ribs=False)
                for i in range(1, 9):
                    t = i/9
                    self.poly([(px+(x+dx-px)*t, py+(y+dy-py)*t) for px, py in corners], None, mix(stone, INK, .45), .3)
                for corner in corners:
                    self.line([corner, (x+dx, y+dy)], INK, .6)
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
        # The dockside slums spill beyond the wall, so the countryside starts farther out.
        self.taken = [(-375, -95, 62), (-380, 20, 70), (-372, 135, 66), (160, -308, 74)]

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
        stone = mix(self.style.stone, self.mood.paper, .25)
        self.lift_line(softened(terrace), 4, 5)
        self.line(softened(terrace), INK, 5)
        self.line(softened(terrace), stone, 3.6)
        for x, y in ((14,-99),(13,-66),(36,-37),(75,-33),(101,-53),(112,-87)):
            self.plant(x, y, 5, "palm")
        # Caravan yard beyond the north wall.
        self.lane([(149,-281),(144,-255),(152,-217)], 6)
        self.poly(rect(149,-308,120,54,.07), mix(self.mood.paper, self.style.stone, .4), INK, .6)
        for y in (-325,-291):
            for x in range(102,204,14):
                self.house(x, y, 12, 10, .07, "#ab8f6a", "gable")
        for x in (116, 141, 170, 188):
            self.cart(x, -308, self.fx.uniform(-.3, .3))
        self.crowd(150, -308, 48, 8, 14)
