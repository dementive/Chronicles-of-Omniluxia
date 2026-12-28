"""What a building's card says about the city right now: live numbers, and the people found there.

Numbers come straight from the province. People are gathered when the card opens and kept in five numbered variables.
"""
from pathlib import Path
import re

PREFIX = "omni_city_view_"
ROOM = 5                        # portraits in a row
CARD = 300                      # width of every card, in window pixels
SITE = f"Player.MakeScope.GetVariable('{PREFIX}territory').GetProvince"
FOOD = ("[Province.GetFoodIncome|2]", "Food each month", "[Province.GetFoodValueTooltip]")
MANPOWER = ("[GetManpowerDisplay(Province.GetCurrentManpowerIncome)]", "Manpower each month",
            "[Province.GetCurrentManpowerIncomeDescription]")
GOODS = ("[Province.GetNumGoodsProduced]", "[Province.GetTradeGoods.GetName] made here", "[Province.GetTradeGoods.GetTooltip]")
UNREST = ("[Province.GetUnrest|2]", "Unrest", "[Province.GetUnrestDescription]")
CROWDING = ("[Province.GetPopulation('total')]/[Province.GetPopulationCapacityValue]", "People, and room for them",
            "[Province.GetPopulationCapacityInfo]")


RESEARCH = ("[Province.GetCurrentResearch|2]", "Research from this city", "[Province.GetCurrentResearchDescription]")
GUEST = f"Player.MakeScope.GetVariable('{PREFIX}guest').GetCharacter"
HELD = lambda name, places=0: f"[Player.MakeScope.Var('{PREFIX}{name}').GetValue|{places}]"


def folk(kind, label):
    return f"[Province.GetPopulation('{kind}')]", label, f"[Province.GetPopulationTooltip('{kind}')]"


# Work: (value, label, tooltip) for each line.
NOW = {
    "forum": (CROWDING, folk("nobles", "Nobles"), folk("citizen", "Citizens"), folk("freemen", "Freemen")),
    "temple": (("[Province.GetReligion.GetName]", "Main faith", "[Province.GetReligionBreakdown]"),),
    "theater": (("[Province.GetCulture.GetName]", "Main culture", "[Province.GetCultureBreakdown]"),),
    "legation": (("[Province.GetCulture.GetName]", "Main culture", "[Province.GetCultureBreakdown]"),
                 ("[Province.GetCivilizationValue|0]/[Province.GetLocalCivilizationCap|0]", "Civilization",
                  "[Province.GetCivilizationTooltip]")),
    "camp": (MANPOWER,), "barracks": (MANPOWER, folk("freemen", "Freemen")),
    "fortress": (("[Province.GetGarrison]", "Garrison", "[Province.GetGarrisonTooltip]"),
                 ("[Province.GetFortLevel]", "Fort level in all", "[Province.GetFortLevelTooltip]")),
    "earthworks": (("[Province.GetLocalDefensive|+=%]", "Fort defense in all", "[Province.GetLocalDefensiveTooltip]"),
                   ("[Province.GetCombatWidth]", "Battle width here", "[Province.GetCombatWidthTooltip]")),
    "hillfort": (folk("tribesmen", "Tribesmen"), CROWDING),
    "school": (RESEARCH,),
    # Places with a window of their own say what waits inside.
    "library": ((HELD("scrolls"), "Scrolls our country owns", PREFIX+"scrolls_tt"), RESEARCH),
    "market": (("[Province.GetTradeRoutesFromPopsValue|2]", "Trade routes from its people", "[Province.GetTradeRoutesFromPopsTooltip]"), GOODS),
    "arena": ((f"{HELD('wins')} of {HELD('fights')}", f"Fights won by [{GUEST}.GetFirstName]", PREFIX+"fights_tt"),),
    "tavern": ((HELD("room_price"), "Gold for a night's rest", "omni_tavern_price_tt"),
               (HELD("purse"), f"Gold in [{GUEST}.GetFirstName]'s purse", PREFIX+"purse_tt")),
    "guild": (MANPOWER, folk("freemen", "Freemen")),
    "tower": (folk("mages", "Mages"), ("[Province.GetGarrison]", "Garrison", "[Province.GetGarrisonTooltip]")),
    "academy": (folk("mages", "Mages"), RESEARCH),
    "foundry": (GOODS,), "mill": (GOODS,), "mine": (GOODS, folk("slaves", "Slaves")),
    "farms": (GOODS, FOOD), "estate": (GOODS, FOOD), "granary": (FOOD,),
    "tribunal": (UNREST,), "baths": (UNREST, CROWDING),
    "treasury": (("[Province.GetCurrentIncome|2]", "Income each month", "[Province.GetIncomeDescription]"),),
    "slum": (CROWDING, folk("slaves", "Slaves")), "aqueduct": (CROWDING,),
    "port": (("[Province.GetTradeRoutesFromPopsValue|2]", "Trade routes from its people",
              "[Province.GetTradeRoutesFromPopsTooltip]"),),
}

RESIDENT = "location = scope:omni_city_view_site"
CITIZENS = "owner = {{ ordered_character = {{\n\t\t\tlimit = {{ {who} }}\n\t\t\torder_by = {by} max = 5 check_range_bounds = no\n\t\t\t{remember}\n\t\t}} }}"
REMEMBER = PREFIX+"remember_person = yes"
# Work: heading, line for an empty row, and how to find them from the territory.
PEOPLE = {
    "arena": ("Proven fighters in the city", "Nobody here has won a fight yet.", CITIZENS.format(
        who=f"prisoner = no {RESIDENT} has_variable = omni_arena_wins var:omni_arena_wins >= 1", by="prominence", remember=REMEMBER)),
    "academy": ("Studying magic in this country", "Nobody is studying magic.", CITIZENS.format(
        who="prisoner = no omni_has_active_magic_study_course = yes", by="prominence", remember=REMEMBER)),
    "school": ("Sharpest minds in the city", "Nobody of note is in the city.", CITIZENS.format(
        who=f"prisoner = no {RESIDENT}", by="finesse", remember=REMEMBER)),
    "tribunal": ("Held prisoner here", "The cells are empty.", CITIZENS.format(
        who=f"prisoner = yes OR = {{ {RESIDENT} scope:omni_city_view_site = {{ is_capital = yes }} }}", by="prominence", remember=REMEMBER)),
}


# The palace of a capital is a family home. Any other palace belongs to a governor and the officials around them.
COURT = f'''		governor_or_ruler = {{ save_temporary_scope_as = omni_city_view_governor }}
		scope:omni_city_view_viewer = {{
			set_variable = {{ name = {PREFIX}governor value = scope:omni_city_view_governor }}
			set_variable = {{ name = {PREFIX}seat value = 0 }}
			set_variable = {{ name = {PREFIX}in_person value = 0 }}
			if = {{
				limit = {{ scope:omni_city_view_governor = {{ is_ruler = yes }} }}
				set_variable = {{ name = {PREFIX}in_person value = 1 }}
			}}
			if = {{
				limit = {{ scope:omni_city_view_site = {{ is_capital = yes }} }}
				set_variable = {{ name = {PREFIX}seat value = 1 }}
			}}
		}}
		if = {{
			limit = {{ is_capital = yes }}
			owner = {{ ordered_character = {{
				limit = {{
					{RESIDENT} prisoner = no
					NOT = {{ this = scope:omni_city_view_governor }}
					OR = {{
						from_ruler_family = yes
						is_spouse_of = scope:omni_city_view_governor
						is_close_relative = scope:omni_city_view_governor
					}}
				}}
				order_by = prominence max = {ROOM} check_range_bounds = no
				{REMEMBER}
			}} }}
		}}
		else = {{
			owner = {{
				ordered_character = {{
					limit = {{
						{RESIDENT} prisoner = no NOT = {{ this = scope:omni_city_view_governor }}
						OR = {{ has_any_office = yes is_governor = yes }}
					}}
					order_by = prominence max = {ROOM} check_range_bounds = no
					{REMEMBER}
				}}
				ordered_character = {{
					limit = {{
						{RESIDENT} prisoner = no NOT = {{ this = scope:omni_city_view_governor }}
						has_any_office = no is_governor = no
					}}
					order_by = prominence max = {ROOM} check_range_bounds = no
					{REMEMBER}
				}}
			}}
		}}
'''


def variables():
    return ["scrolls", "wins", "fights", "room_price", "purse", *row_variables()]


def row_variables():
    return ["people", "governor", "seat", "in_person", *(f"person_{i}" for i in range(1, ROOM+1))]


def shared_effects():
    keep = "".join(f"\t\t{'if' if i == 1 else 'else_if'} = {{ limit = {{ var:{PREFIX}people = {i} }} "
                   f"set_variable = {{ name = {PREFIX}person_{i} value = scope:omni_city_view_person }} }}\n" for i in range(1, ROOM+1))
    forget = "".join(f"\tomni_arena_forget = {{ VAR = {PREFIX}{name} }}\n" for name in row_variables())
    return f'''
# Country scope. Empties the row of portraits before another building fills it.
{PREFIX}forget_people = {{
{forget}	set_variable = {{ name = {PREFIX}people value = 0 }}
	save_temporary_scope_as = omni_city_view_viewer
}}

# Character scope. Gives this person the next place in the row.
{PREFIX}remember_person = {{
	save_temporary_scope_as = omni_city_view_person
	scope:omni_city_view_viewer = {{
		change_variable = {{ name = {PREFIX}people add = 1 }}
{keep}	}}
}}
'''


# Work: the effect in common/scripted_effects/omni_city_view.txt that looks up numbers only scripts know.
LOOK_UP = {"library": "count_scrolls", "arena": "count_fights", "tavern": "price_room"}


def gather(work):
    """Country scope lines that find the numbers and the people a card shows."""
    return (f"\t{PREFIX}{LOOK_UP[work]} = yes\n" if work in LOOK_UP else "") + gather_people(work)


def gather_people(work):
    if work not in PEOPLE and work != "palace":
        return ""
    find = COURT if work == "palace" else f"\t\t{PEOPLE[work][2]}\n"
    return f'''	{PREFIX}forget_people = yes
	var:{PREFIX}territory = {{
		save_temporary_scope_as = omni_city_view_site
{find}	}}
'''


# Window -------------------------------------------------------------------

def back(height, folder):
    return (f'icon = {{ size = {{ 100% 100% }} texture = "{folder}/stat_card.dds" spriteType = Corneredtiled '
            f'spriteborder = {{ 6 6 }} alwaystransparent = yes }}\n')


def line(x, y, w, h, size, color, text, font="BaseFontM", extra="alwaystransparent = yes"):
    return (f'textbox = {{ position = {{ {x} {y} }} size = {{ {w} {h} }} using = {font} fontsize = {size} fontsize_min = {size-4} '
            f'fontcolor = {{ {color} }} align = left|vcenter text = "{text}" {extra} }}\n')


GOLD, IVORY, STEEL = "0.98 0.79 0.36 1", "0.87 0.82 0.71 1", "0.80 0.85 0.90 1"


def person(position, size, variable):
    """A portrait that opens the character's own window and shows the game's own tooltip."""
    return f'''widget = {{
	position = {{ {position[0]} {position[1]} }} size = {{ {size[0]} {size[1]} }}
	datacontext = "[Player.MakeScope.GetVariable('{PREFIX}{variable}').GetCharacter]"
	visible = "[Player.MakeScope.Var('{PREFIX}{variable}').IsSet]"
	cpt_button = {{ blockoverride "Size" {{ size = {{ 100% 100% }} }} }}
}}
'''


def now_lines(work, top):
    """Rows inside the stats card, and how much taller they make it."""
    rows = NOW.get(work, ())
    if not rows:
        return "", 0
    out = [f'icon = {{ position = {{ 12 {top} }} size = {{ {CARD-24} 1 }} texture = "gfx/icons/browser/white.dds" color = {{ 0.55 0.44 0.28 1 }} alwaystransparent = yes }}\n']
    for i, (_, _, tooltip) in enumerate(rows):
        out.append(line(12, top+5+i*18, CARD-24, 18, 14, IVORY, f"{PREFIX}now_{work}_{i+1}", extra=f'tooltip = "{tooltip}"'))
    return "".join(out), 10+len(rows)*18


def when(variable, value):
    return f"""visible = "[EqualTo_CFixedPoint( Player.MakeScope.Var('{PREFIX}{variable}').GetValue, '(CFixedPoint){value}' )]" alwaystransparent = yes"""


def people_panel(work, y, folder):
    """Boxes under the stats card: whoever holds a palace, then a row of portraits."""
    if work not in PEOPLE and work != "palace":
        return ""
    out = []
    headings, nobody = [(f"people_{work}", "alwaystransparent = yes")], [(f"nobody_{work}", "")]
    if work == "palace":
        about = (line(80, 8, CARD-90, 17, 13, STEEL, PREFIX+"governor", extra=when("in_person", 0))
                 + line(80, 8, CARD-90, 17, 13, STEEL, PREFIX+"ruler", extra=when("in_person", 1))
                 + line(80, 25, CARD-90, 21, 17, GOLD, "[Character.GetNameWithNoTooltip]", "HeaderFont")
                 + line(80, 46, CARD-90, 17, 13, IVORY, "[Character.GetTitleName]"))
        state = ('icon = { position = { 80 68 } size = { 28 28 } texture = "[GetGovernorPolicyIcon(State.GetGovernorPolicy)]" alwaystransparent = yes }\n'
                 + line(112, 70, CARD-116, 24, 13, IVORY, PREFIX+"loyalty"))
        out.append(f'''widget = {{
	position = {{ 20 {y} }} size = {{ {CARD} 104 }}
{indent(back(104, folder) + person((10, 7), (60, 90), "governor"), 1)}	widget = {{
		size = {{ 100% 100% }} datacontext = "[Player.MakeScope.GetVariable('{PREFIX}governor').GetCharacter]"
		visible = "[Player.MakeScope.Var('{PREFIX}governor').IsSet]" alwaystransparent = yes
{indent(about, 2)}	}}
	widget = {{
		size = {{ 100% 100% }} datacontext = "[{SITE}]" alwaystransparent = yes
		widget = {{
			size = {{ 100% 100% }} datacontext = "[Province.GetState]" alwaystransparent = yes
{indent(state, 3)}		}}
	}}
}}
''')
        y += 110
        headings = [("people_family", when("seat", 1)), ("people_officials", when("seat", 0))]
        nobody = [("nobody_family", when("seat", 1)), ("nobody_officials", when("seat", 0))]
    faces = "".join(person((12+i*57, 28), (42, 63), f"person_{i+1}") for i in range(ROOM))
    title = "".join(line(12, 6, CARD-24, 20, 15, GOLD, PREFIX+key, "HeaderFont", extra) for key, extra in headings)
    empty = "".join(line(12, 0, CARD-24, 20, 13, IVORY, PREFIX+key, extra=extra or "alwaystransparent = yes") for key, extra in nobody)
    out.append(f'''widget = {{
	position = {{ 20 {y} }} size = {{ {CARD} 99 }}
{indent(back(99, folder) + title + faces, 1)}	widget = {{
		position = {{ 0 28 }} size = {{ {CARD} 20 }} alwaystransparent = yes visible = "[Not( Player.MakeScope.Var('{PREFIX}person_1').IsSet )]"
{indent(empty, 2)}	}}
}}
''')
    return "".join(out)


def indent(text, tabs):
    return "".join("\t"*tabs+row+"\n" for row in text.splitlines())


def localization():
    labels = {"governor": "Governor", "ruler": "Ruler", "people_family": "Family living here",
              "nobody_family": "None of the ruler's family lives here.", "people_officials": "Officials and notables here",
              "nobody_officials": "Nobody of note lives here.", "scrolls_tt": "Every scroll our country has read and kept, wherever it was bought.",
              "fights_tt": "Fights won, out of every fight this visitor has lived through.",
              "purse_tt": "The visitor's own gold. A room is never paid for from the treasury.",
              "loyalty": "#Y [State.GetStateLoyalty|0]/100#!  Province loyalty"}
    for work, rows in NOW.items():
        for i, (value, label, _) in enumerate(rows, 1):
            labels[f"now_{work}_{i}"] = f"#Y {value}#!  {label}"
    for work, (title, empty, _) in PEOPLE.items():
        labels[f"people_{work}"], labels[f"nobody_{work}"] = title, empty
    return labels


# Gods ---------------------------------------------------------------------

def deity_pictures(root: Path):
    """{picture: [god, ...]} for every god in common/deities, by the name scripts use for it."""
    found = {}
    for path in sorted((root/"common/deities").glob("*.txt")):
        text = re.sub(r"#.*", "", path.read_text(encoding="utf-8-sig", errors="replace"))
        for block in re.split(r"(?m)^(?=\w+\s*=\s*\{)", text):
            name, picture = re.match(r"deity_(\w+)\s*=", block), re.search(r"(?m)^\s*icon\s*=\s*(\w+)", block)
            if name and picture:
                found.setdefault(picture[1], []).append("omen_"+name[1])
    return dict(sorted(found.items()))
