"""What the monuments of a metropolis are called, and whose statues they are.

A city draws its names once, when it becomes a metropolis, and keeps them. The founder's statue belongs to whoever
was on the throne when the work was ordered. A colossus may be a forebear of that ruler or the god of the city, and
the statues along the avenue are the last rulers to leave the throne, which is remembered from on_ruler_change.
"""
from landmarks import LANDMARKS

VIEW = "omni_city_view_"
NAME = "[Player.MakeScope.GetVariable('"+VIEW+"{}').GetCharacter.GetFirstName]"
GOD = f"[Player.MakeScope.GetVariable('{VIEW}territory').GetProvince.GetProvincialDeity.GetNameWithNoTooltip]"
FOUNDER, ELDER, PAST = NAME.format("founder"), NAME.format("elder"), [NAME.format(f"past_{n}") for n in (1, 2, 3)]

# (full name, name that fits on the little plate, text). The first of each kind is the one every city used to have.
TALES = {
    "colossus": (
        (*LANDMARKS["colossus"][:1], "The Colossus", LANDMARKS["colossus"][1]),
        ("Old Thunder", "Old Thunder", "The right arm came down in a storm and was put back the wrong way up. The city decided it was waving."),
        ("The Long Watcher", "Long Watcher", "It faces the road the last invaders took. They have not come back that way, and it gets the credit."),
        ("The Bronze Mother", "Bronze Mother", "Newborns are held up to her on market days. She weighs more than the ward that paid for her."),
        ("The Tallyman", "The Tallyman", "Cast from a year of unpaid fines. The open hand points at the Tax Office, and debtors cross the street."),
        ("The Giantess", "The Giantess", "The sculptor swore she was nobody in particular. His wife left him the day she was unveiled."),
        ("The Kneeling Giant", "Kneeling Giant", "He was meant to stand, but the bronze ran out at the knees. Pilgrims now say he kneels on purpose."),
        ("Seven Fathoms", "Seven Fathoms", "Named for its height, which was measured by a sailor. No other trade has been allowed to check."),
        ("The Lamp Bearer", "Lamp Bearer", "The lamp in its hand burns a barrel of oil a night. The oil merchants gave generously to build it."),
        ("The Silent Judge", "Silent Judge", "Oaths sworn between its feet are said to hold. The city's lawyers prefer the other side of the square."),
    ),
    "column": (
        (LANDMARKS["column"][0], "", LANDMARKS["column"][1]),
        ("The Broken Spear", "", "The top third fell the winter after the victory. The poets found this harder to explain than the masons did."),
        ("The Column of Names", "", "The names climb in the order the news came home. Once a year somebody goes up with a brush and a rope."),
        ("The Long Count", "", "One notch for every standard taken. Boys have been caught adding to it, and the army has not complained."),
        ("The Needle", "", "It leans by the width of a hand. A mason looks at it every spring, and is paid not to discuss it."),
    ),
    "fountain": (
        (LANDMARKS["fountain"][0], "", LANDMARKS["fountain"][1]),
        ("The Three Sisters", "", "Three stone sisters pour from three jars. Everyone has a favorite, although it is all the same water."),
        ("The Wishing Basin", "", "Coins are thrown in all day, and the temple collects them at night. The wishes are not passed on."),
        ("The Laughing Fish", "", "It was carved by a man who had never seen the sea. Fishermen bring their children to look at it."),
    ),
    "gardens": (
        (LANDMARKS["gardens"][0], "Royal Gardens", LANDMARKS["gardens"][1]),
        ("The Hanging Walk", "Hanging Walk", "Nine terraces, each a little cooler than the last. The ninth is full of people avoiding somebody."),
        ("The Garden of Gifts", "Garden of Gifts", "Every tree was sent by a foreign court that wanted something. The dead ones still have their labels."),
        ("The Night Garden", "Night Garden", "Everything here flowers after dark. The watch is told to cough before it comes round a corner."),
    ),
    "arch": (
        (LANDMARKS["arch"][0], "Triumphal Arch", LANDMARKS["arch"][1]),
        ("The Homecoming Arch", "Homecoming Arch", "Soldiers walk through it and civilians go round. A baker who went through on a bet is still called captain."),
        ("The Unfinished Arch", "Unfinished Arch", "Its general lost the next war. The scaffolding came down, and nobody has raised the subject since."),
        ("The Noon Arch", "Noon Arch", "The sun fills it at noon on the day of the victory. On the other days it mostly shelters men selling nuts."),
    ),
    "avenue": (
        (LANDMARKS["avenue"][0], "", LANDMARKS["avenue"][1]),
        ("The Street of Shields", "", "Each guild paid for one hero and was allowed to choose the face. Several of the heroes look like bakers."),
    ),
    "obelisks": (
        (LANDMARKS["obelisks"][0], "", LANDMARKS["obelisks"][1]),
        ("The Quarrel", "", "Two architects had one commission, and each built his own. Neither ever used the word taller."),
        ("Dawn and Dusk", "", "One is lit first in the morning and the other last at night. The rooms between them cost extra."),
    ),
    "guardians": (
        (LANDMARKS["guardians"][0], "", LANDMARKS["guardians"][1]),
        ("The Toll Cats", "", "Carters rub their noses for luck before they meet the customs men. It has never been known to help."),
        ("Left and Right", "", "Nobody agreed on better names. Half the city has waited an hour under the wrong one."),
    ),
}
# These take the place of a drawn name when the city has somebody to put up there.
KIN, DIVINE = len(TALES["colossus"])+1, len(TALES["colossus"])+2
SPECIAL = {
    KIN: (f"Colossus of {ELDER}", "The Colossus", f"In life {ELDER} never stood taller than a door. The family chose the face, and the city paid by the foot."),
    DIVINE: (f"Colossus of {GOD}", "The Colossus", "The priests asked for gold, the treasury offered bronze, and the god has not complained so far."),
}
ROLL = ((3, "Avenue of Rulers", f"{PAST[2]}, {PAST[1]}, and {PAST[0]} stand in the order they left the throne. The next plinth is already paid for."),
        (2, "Avenue of Rulers", f"{PAST[1]} and {PAST[0]} face each other across the street. The heroes behind them had to move up."),
        (1, "Avenue of Rulers", f"{PAST[0]} stands at the head of the street, in front of all the heroes, with an empty plinth on the other side."))
SKILLS = ("martial", "finesse", "charisma", "zeal")
LIKENESS = {
    1: f"{FOUNDER} led from the front, and the sculptor has put the old wound on the correct side.",
    2: f"{FOUNDER} corrected the drawings twice and the bill once. The scroll is a plan of the drains.",
    3: "The hand is worn bright, because so many people have come to shake it.",
    4: "The eyes are raised to the temple roof, and nobody has been able to rent the space between.",
    5: "The likeness is said to be a kind one. The horse was added later, and is certainly kind.",
}
FATES = {
    1: "The ruler who made this city a metropolis still rides past to look at it.",
    2: "The ruler who made this city a metropolis lives quietly, somewhere with no view of it.",
    3: "The ruler who made this city a metropolis is dead now. Everyone touches the hoof for luck, and it shows.",
    4: "It stands for the ruler who made this city a metropolis. The new owners have been meaning to pull it down.",
}
DRAWN = tuple(TALES)
VARIABLES = ("founder", "elder", "likeness", "fate", "past_1", "past_2", "past_3", *(f"mon_{key}" for key in DRAWN))


def custom(name):
    return f"[Player.Custom('omni_monument_{name}')]"


def localization():
    """Loc keys for the window, which read the customizable text below, and one key for every name and tale."""
    labels = {}
    for key in (*DRAWN, "rider"):
        labels[f"work_{key}"] = custom(f"{key}_plate") if key in ("colossus", "gardens", "arch") else custom(f"{key}_name")
        labels[f"work_{key}_full"] = custom(f"{key}_name")
        about = custom(f"{key}_about") if key != "rider" else custom("likeness")+" "+custom("fate")
        labels[f"work_{key}_about"] = about
        labels[f"work_{key}_tt"] = f"#T {custom(key+'_name')}#!\\n{about}"
    for key, tales in TALES.items():
        numbered = {**dict(enumerate(tales, 1)), **(SPECIAL if key == "colossus" else {})}
        for n, (name, plate, about) in numbered.items():
            labels[f"mon_{key}_{n}"], labels[f"mon_{key}_{n}_about"] = name, about
            if plate and plate != name:
                labels[f"mon_{key}_{n}_plate"] = plate
    for count, name, about in ROLL:
        labels[f"mon_roll_{count}"], labels[f"mon_roll_{count}_about"] = name, about
    labels["mon_rider_1"], labels["mon_rider_2"] = f"Statue of {FOUNDER}", "The Nameless Rider"
    labels["mon_nameless"] = "The name wore off the plinth long ago, and four families claim the rider. Everyone touches the hoof for luck."
    labels["mon_blank"] = " "
    labels.update({f"mon_likeness_{n}": text for n, text in LIKENESS.items()})
    labels.update({f"mon_fate_{n}": text for n, text in FATES.items()})
    return labels


def customizable():
    """common/customizable_localization: which of those texts belongs to the city being visited."""
    out = ["# What the monuments of the visited metropolis are called. All on the player's country, while the map is open.\n"]

    def block(name, rows):
        body = "".join(f"\ttext = {{ localization_key = {VIEW}{key} trigger = {{ {test} }} }}\n" for key, test in rows)
        out.append(f"\nomni_monument_{name} = {{\n\ttype = country\n{body}}}\n")

    for key, tales in TALES.items():
        numbered = {**dict(enumerate(tales, 1)), **(SPECIAL if key == "colossus" else {})}
        for part, tail in (("name", ""), ("plate", "_plate"), ("about", "_about")):
            if part == "plate" and not tales[0][1]:
                continue
            rows = []
            if key == "avenue":
                rows += [(f"mon_roll_{count}{tail}", f"has_variable = {VIEW}past_{count}") for count, *_ in ROLL]
            for n, (name, plate, _) in reversed(numbered.items()):
                short = tail if part != "plate" or plate != name else ""
                rows.append((f"mon_{key}_{n}{short}", "always = yes" if n == 1 else f"has_variable = {VIEW}mon_{key} var:{VIEW}mon_{key} = {n}"))
            block(f"{key}_{part}", rows)
    known = f"has_variable = {VIEW}founder"
    block("rider_name", [("mon_rider_1", known), ("mon_rider_2", "always = yes")])
    block("likeness", [*((f"mon_likeness_{n}", f"{known} var:{VIEW}likeness = {n}") for n in LIKENESS if n < 5),
                       ("mon_likeness_5", known), ("mon_nameless", "always = yes")])
    block("fate", [*((f"mon_fate_{n}", f"{known} var:{VIEW}fate = {n}") for n in (1, 2, 4)), ("mon_fate_3", known), ("mon_blank", "always = yes")])
    return "".join(out)


def effects():
    dice = "".join(f"\t\tset_variable = {{ name = omni_mon_{key} value = {{ integer_range = {{ min = 1 max = {len(tales)} }} }} }}\n"
                   for key, tales in TALES.items())
    copy = "".join(f"\t\t\tset_variable = {{ name = {VIEW}mon_{key} value = scope:omni_city_view_site.var:omni_mon_{key} }}\n" for key in DRAWN)
    forget = "".join(f"\tomni_arena_forget = {{ VAR = {VIEW}{name} }}\n" for name in VARIABLES)
    likeness = "".join(f'''		{"else_if" if i > 1 else "if"} = {{
			limit = {{ owner.current_ruler = {{ {skill} >= 9 }} }}
			set_variable = {{ name = omni_monument_likeness value = {i} }}
		}}
''' for i, skill in enumerate(SKILLS, 1))
    past = "".join(f'''	if = {{
		limit = {{ scope:omni_city_view_site.owner = {{ has_variable = omni_past_ruler_{n} exists = var:omni_past_ruler_{n} }}{f" has_variable = {VIEW}past_{n-1}" if n > 1 else ""} }}
		set_variable = {{ name = {VIEW}past_{n} value = scope:omni_city_view_site.owner.var:omni_past_ruler_{n} }}
	}}
''' for n in (1, 2, 3))
    return f'''
# Territory scope. The statue will be of whoever is on the throne when the metropolis is ordered.
omni_monument_commission = {{
	if = {{
		limit = {{
			NOT = {{ has_variable = omni_monument_ruler }}
			has_owner = yes
			owner = {{ exists = current_ruler }}
		}}
		set_variable = {{ name = omni_monument_ruler value = owner.current_ruler }}
		set_variable = {{ name = omni_monument_country value = owner }}
		# The sculptor studies them now, since the statue may outlast them.
		set_variable = {{ name = omni_monument_likeness value = 5 }}
{likeness}	}}
}}

# Territory scope, once it is a metropolis. Names are drawn once and kept.
omni_monument_raise = {{
	omni_monument_commission = yes
	if = {{
		limit = {{ NOT = {{ has_variable = omni_mon_colossus }} }}
{dice}		clear_saved_scope = omni_monument_kin
		if = {{
			limit = {{ has_owner = yes owner = {{ exists = current_ruler current_ruler = {{ exists = father }} }} }}
			owner.current_ruler.father = {{ save_scope_as = omni_monument_kin }}
		}}
		if = {{
			limit = {{ has_owner = yes owner = {{ has_variable = omni_past_ruler_1 exists = var:omni_past_ruler_1 }} }}
			owner.var:omni_past_ruler_1 = {{ save_scope_as = omni_monument_kin }}
		}}
		if = {{
			limit = {{ is_holy_site = yes exists = province_deity }}
			random = {{ chance = 40 set_variable = {{ name = omni_mon_colossus value = {DIVINE} }} }}
		}}
		if = {{
			limit = {{ exists = scope:omni_monument_kin }}
			random = {{
				chance = 40
				set_variable = {{ name = omni_mon_colossus value = {KIN} }}
				set_variable = {{ name = omni_monument_elder value = scope:omni_monument_kin }}
			}}
		}}
	}}
}}

# Country scope, on_ruler_change. The last three to leave the throne, newest first.
omni_monument_remember_ruler = {{
	if = {{
		limit = {{
			exists = scope:former_ruler
			trigger_if = {{
				limit = {{ has_variable = omni_past_ruler_1 exists = var:omni_past_ruler_1 }}
				NOT = {{ var:omni_past_ruler_1 = scope:former_ruler }}
			}}
			trigger_if = {{
				limit = {{ exists = current_ruler }}
				NOT = {{ current_ruler = scope:former_ruler }}
			}}
		}}
		if = {{
			limit = {{ has_variable = omni_past_ruler_2 exists = var:omni_past_ruler_2 }}
			set_variable = {{ name = omni_past_ruler_3 value = var:omni_past_ruler_2 }}
		}}
		if = {{
			limit = {{ has_variable = omni_past_ruler_1 exists = var:omni_past_ruler_1 }}
			set_variable = {{ name = omni_past_ruler_2 value = var:omni_past_ruler_1 }}
		}}
		set_variable = {{ name = omni_past_ruler_1 value = scope:former_ruler }}
	}}
}}

# Country scope, with the visit saved. Reads the plinths of the visited metropolis.
{VIEW}set_monuments = {{
{forget}	if = {{
		limit = {{ scope:omni_city_view_site = {{ has_province_rank = city_metropolis }} }}
		scope:omni_city_view_site = {{ omni_monument_raise = yes }}
		if = {{
			limit = {{ scope:omni_city_view_site = {{ has_variable = omni_mon_colossus }} }}
{copy}		}}
		if = {{
			limit = {{ scope:omni_city_view_site = {{ has_variable = omni_monument_elder exists = var:omni_monument_elder }} }}
			set_variable = {{ name = {VIEW}elder value = scope:omni_city_view_site.var:omni_monument_elder }}
		}}
		else_if = {{
			limit = {{ var:{VIEW}mon_colossus = {KIN} }}
			set_variable = {{ name = {VIEW}mon_colossus value = 1 }}
		}}
		if = {{
			limit = {{ scope:omni_city_view_site = {{ NOT = {{ is_holy_site = yes }} }} var:{VIEW}mon_colossus = {DIVINE} }}
			set_variable = {{ name = {VIEW}mon_colossus value = 1 }}
		}}
		if = {{
			limit = {{ scope:omni_city_view_site = {{ has_variable = omni_monument_ruler exists = var:omni_monument_ruler }} }}
			set_variable = {{ name = {VIEW}founder value = scope:omni_city_view_site.var:omni_monument_ruler }}
			set_variable = {{ name = {VIEW}likeness value = scope:omni_city_view_site.var:omni_monument_likeness }}
			set_variable = {{ name = {VIEW}fate value = 3 }}
			if = {{
				limit = {{ scope:omni_city_view_site = {{ has_variable = omni_monument_country NOT = {{ var:omni_monument_country = owner }} }} }}
				set_variable = {{ name = {VIEW}fate value = 4 }}
			}}
			else_if = {{
				limit = {{ var:{VIEW}founder = {{ is_alive = yes is_ruler = yes }} }}
				set_variable = {{ name = {VIEW}fate value = 1 }}
			}}
			else_if = {{
				limit = {{ var:{VIEW}founder = {{ is_alive = yes }} }}
				set_variable = {{ name = {VIEW}fate value = 2 }}
			}}
		}}
	}}
{past}}}
'''


ON_ACTIONS = '''
# Monuments of a metropolis (common/scripted_effects/omni_monuments.txt). Chained as child on_actions, so nothing else is overwritten.
on_ruler_change = { on_actions = { omni_monument_on_ruler_change } }
omni_monument_on_ruler_change = {
	trigger = { exists = scope:former_ruler }
	effect = { omni_monument_remember_ruler = yes }
}

# Missions and the AI raise metropolises too. Whoever rules when the year turns gets the statue.
yearly_country_pulse = { on_actions = { omni_monument_new_year } }
omni_monument_new_year = {
	trigger = {
		has_land = yes
		any_owned_province = {
			has_province_rank = city_metropolis
			NOT = { has_variable = omni_mon_colossus }
		}
	}
	effect = {
		every_owned_province = {
			limit = {
				has_province_rank = city_metropolis
				NOT = { has_variable = omni_mon_colossus }
			}
			omni_monument_raise = yes
		}
	}
}
'''
