"""The stats card beside a close-up: how far a place has been built, and what that gives the city.

Amounts are read from common/buildings/00_default.txt whenever the scripts are built, then multiplied by the
building's level when the player looks at it.
"""
from collections import defaultdict
from decimal import Decimal
import re

from city_life import SITE, now_lines, people_panel
from works import BUILDINGS, VISITED

PREFIX = "omni_city_view_"
MOST = 20                       # libraries and markets have no limit; counting stops here
TIERS = (("Modest", "0.86 0.60 0.40 1"), ("Thriving", "0.80 0.85 0.90 1"), ("Renowned", "0.98 0.79 0.36 1"),
         ("Splendid", "0.45 0.85 0.56 1"), ("Storied", "0.50 0.74 1.00 1"), ("Legendary", "0.82 0.60 1.00 1"))
# Script name: what players see, whether it is a share, and whether more of it is welcome.
MEASURES = {
    "fort_level": ("Fort level", False, True),
    "local_tax_modifier": ("Tax", True, True),
    "base_resources": ("Goods produced", False, True),
    "local_goods_from_slaves": ("Workers needed per good", False, False),
    "local_slaves_output": ("Slave output", True, True),
    "local_serfs_output": ("Serf output", True, True),
    "local_freemen_output": ("Freeman output", True, True),
    "local_tribesmen_output": ("Tribesman output", True, True),
    "local_population_capacity": ("Population capacity", False, True),
    "local_population_capacity_modifier": ("Population capacity", True, True),
    "local_population_growth": ("Population growth", True, True),
    "local_food_capacity": ("Food storage", False, True),
    "local_pop_conversion_speed": ("Conversion speed", False, True),
    "local_pop_assimilation_speed": ("Assimilation speed", False, True),
    "local_happiness_for_same_religion_modifier": ("Happiness of your own faith", True, True),
    "local_nobles_happyness": ("Noble happiness", True, True),
    "local_citizen_happyness": ("Citizen happiness", True, True),
    "local_serfs_happyness": ("Serf happiness", True, True),
    "local_slaves_happyness": ("Slave happiness", True, True),
    "local_tribesmen_happyness": ("Tribesman happiness", True, True),
    "local_ship_recruit_speed": ("Shipbuilding speed", True, True),
    "local_combat_width_modifier": ("Room for attackers to deploy", False, False),
    "local_research_points_modifier": ("Research", True, True),
    "local_happiness_for_same_culture_modifier": ("Happiness of your own culture", True, True),
    "local_population_happiness": ("Happiness for everyone", True, True),
    "local_mages_happyness": ("Mage happiness", True, True),
    "local_freemen_happyness": ("Freeman happiness", True, True),
    "city_monthly_state_loyalty": ("Loyalty each month", False, True),
    "local_base_trade_routes": ("Trade routes", False, True),
    "local_base_trade_routes_modifier": ("Trade route bonus", True, True),
    "local_pop_conversion_speed_modifier": ("Conversion speed", True, True),
    "local_pop_assimilation_speed_modifier": ("Assimilation speed", True, True),
    "local_manpower_modifier": ("Manpower", True, True),
    "local_defensive": ("Fort defense", True, True),
    "local_hostile_attrition": ("Attrition for besiegers", False, True),
    "local_migration_attraction": ("Migration attraction", False, True),
    "local_unrest": ("Unrest", False, False),
    "local_monthly_civilization": ("Civilization each month", True, True),
    "local_country_civilization_value": ("Civilization", False, True),
    "local_migration_speed": ("Migration speed", False, True),
    "local_migration_speed_modifier": ("Migration speed", True, True),
    "local_nobles_desired_pop_ratio": ("Nobles settling here", True, True),
    "local_citizen_desired_pop_ratio": ("Citizens settling here", True, True),
    "local_mages_desired_pop_ratio": ("Mages settling here", True, True),
    "local_freemen_desired_pop_ratio": ("Freemen settling here", True, True),
    "local_serfs_desired_pop_ratio": ("Serfs settling here", True, True),
    "local_slaves_desired_pop_ratio": ("Slaves settling here", True, True),
    "local_monthly_food_modifier": ("Food", True, True),
}


def read_buildings(root):
    """{building: (limit or 0, {modifier: amount per level})}"""
    text = re.sub(r"#.*", "", (root/"common/buildings/00_default.txt").read_text(encoding="utf-8-sig"))
    values = {}
    for path in sorted((root/"common/script_values").glob("*.txt")):
        values.update(re.findall(r"(?m)^(\w+)\s*=\s*(-?[\d.]+)\s*$",
                                 re.sub(r"#.*", "", path.read_text(encoding="utf-8-sig", errors="replace"))))
    found = {}
    for match in re.finditer(r"(?m)^(\w+)\s*=\s*\{", text):
        depth, i, flat = 1, match.end(), []
        while depth:
            depth += (text[i] == "{")-(text[i] == "}")
            if depth == 1:
                flat.append(text[i])
            i += 1
        amounts = defaultdict(Decimal)              # a modifier written twice counts twice
        for name, value in re.findall(r"(\w+)\s*=\s*(-?[\w.]+)", "".join(flat)):
            value = values.get(value, value)
            if re.fullmatch(r"-?[\d.]+", value):
                amounts[name] += Decimal(value)
        found[match[1]] = (int(amounts.pop("max_amount", 0)), dict(amounts))
    return found


class Ledger:
    def __init__(self, root, works):
        self.buildings = read_buildings(root)
        self.works = [work for work in works if work in BUILDINGS]
        missing = {BUILDINGS[work] for work in self.works}-set(self.buildings)
        if missing:
            raise ValueError(f"Buildings not found: {sorted(missing)}")

    def limit(self, work):
        return self.buildings[BUILDINGS[work]][0]

    def leveled(self):
        return [work for work in self.works if self.limit(work) != 1]

    def gains(self, work):
        """Rows for the card: script amount, unit, places, label, welcome. Benefits come first, then costs."""
        rows = []
        for name, amount in self.buildings[BUILDINGS[work]][1].items():
            if name in MEASURES and amount:
                label, share, more_is_good = MEASURES[name]
                amount = amount*100 if share else amount
                places = max(0, -amount.normalize().as_tuple().exponent)
                rows.append((amount, "%" if share else "", places, label, (amount > 0) == more_is_good))
        order = list(MEASURES)
        labels = [MEASURES[name][0] for name in order]
        return sorted(rows, key=lambda row: (not row[4], labels.index(row[3])))[:7]

    def depth(self):
        return max(len(self.gains(work)) for work in self.works)

    def variables(self):
        return [*(f"level_{work}" for work in self.leveled()), *(f"gain_{i}" for i in range(1, self.depth()+1))]

    # Script ---------------------------------------------------------------

    def count_levels(self):
        """Country scope lines for the end of lay_out."""
        out = []
        for work in self.leveled():
            building, name = BUILDINGS[work], f"{PREFIX}level_{work}"
            out.append(f"\tset_variable = {{ name = {name} value = 0 }}\n")
            out.append(f"\tif = {{\n\t\tlimit = {{ scope:omni_city_view_site = {{ has_building = {building} }} }}\n"
                       f"\t\tset_variable = {{ name = {name} value = 1 }}\n")
            for level in range(2, (self.limit(work) or MOST)+1):
                out.append(f"\t\tif = {{ limit = {{ scope:omni_city_view_site = {{ num_of_{building} >= {level} }} }} "
                           f"set_variable = {{ name = {name} value = {level} }} }}\n")
            out.append("\t}\n")
        return "".join(out)

    def weigh(self, work):
        """Country scope lines that fill in the card for one place."""
        out = []
        for i, (amount, *_) in enumerate(self.gains(work) if work in self.works else (), 1):
            out.append(f"\tset_variable = {{ name = {PREFIX}gain_{i} value = {abs(amount):f} }}\n")
            if self.limit(work) != 1:
                out.append(f"\tchange_variable = {{ name = {PREFIX}gain_{i} multiply = var:{PREFIX}level_{work} }}\n")
        return "".join(out)

    # Window ---------------------------------------------------------------

    def card(self, work, texture_dir, variable, equals):
        if work not in self.works:
            return ""
        limit, rows = self.limit(work), len(self.gains(work))
        now, extra = now_lines(work, 60+rows*18)
        height = 62+rows*18+extra
        level = variable(f"level_{work}")
        out = [f'''		widget = {{
			position = {{ 20 63 }} size = {{ 252 {height} }}
			state = {{ name = "_show" duration = 0.01 animation = {{ alpha = 0 }} bezier = {{ 0 0 1 1 }} next = "unroll" }}
			state = {{ name = "unroll" delay = 0.25 duration = 0.35 animation = {{ alpha = 1 }} bezier = {{ 0 0 1 1 }} }}
			icon = {{ size = {{ 100% 100% }} texture = "{texture_dir}/stat_card.dds" spriteType = Corneredtiled spriteborder = {{ 6 6 }} alwaystransparent = yes }}
''']
        tiers = 1 if limit == 1 else min(limit or len(TIERS), len(TIERS))
        for tier in range(1, tiers+1):
            color = TIERS[2 if limit == 1 else tier-1][1]
            if limit == 1:
                shown = ""
            elif tier == len(TIERS):
                shown = f' visible = "[GreaterThan_CFixedPoint( {level}.GetValue, \'(CFixedPoint){tier-1}\' )]"'
            else:
                shown = f' visible = "[{equals(f"level_{work}", tier)}]"'
            suffix = "" if limit == 1 else f"_{tier}"
            out.append(f'''			textbox = {{ position = {{ 12 8 }} size = {{ 228 24 }} using = HeaderFont fontsize = 21 fontsize_min = 15 fontcolor = {{ {color} }} align = left|vcenter text = "{PREFIX}card_{work}"{shown} alwaystransparent = yes }}
			textbox = {{ position = {{ 12 31 }} size = {{ 228 17 }} using = BaseFontM fontsize = 13 fontcolor = {{ {color} }} align = left|vcenter text = "{PREFIX}standing_{work}{suffix}"{shown} alwaystransparent = yes }}
''')
        out.append(f'''			textbox = {{ position = {{ 12 52 }} size = {{ 228 {rows*18+4} }} multiline = yes using = BaseFontM fontsize = 14 fontcolor = {{ 0.87 0.82 0.71 1 }} align = left|top text = "{PREFIX}gains_{work}" alwaystransparent = yes }}
''')
        if now:
            out.append(f'''			widget = {{
				size = {{ 100% 100% }} datacontext = "[{SITE}]" alwaystransparent = yes
''' + "".join("\t"*4+row+"\n" for row in now.splitlines())+"\t\t\t}\n")
        out.append("\t\t}\n")
        people = people_panel(work, 63+height+6, texture_dir)
        return "".join(out)+"".join("\t\t"+row+"\n" for row in people.splitlines())

    def level_text(self, work):
        return f"[Player.MakeScope.Var('{PREFIX}level_{work}').GetValue|0]"

    def localization(self):
        labels = defaultdict(str)
        for work in self.works:
            limit = self.limit(work)
            name = f"${PREFIX}{work}$" if work in VISITED else f"${PREFIX}work_{work}$"
            labels[f"card_{work}"] = f"Level 1 {name}" if limit == 1 else f"Level {self.level_text(work)} {name}"
            if limit == 1:
                labels[f"standing_{work}"] = "Fully built"
            else:
                for tier in range(1, min(limit or len(TIERS), len(TIERS))+1):
                    reach = "" if not limit else "  ·  Fully built" if tier == limit else f"  ·  {tier} of {limit} levels"
                    labels[f"standing_{work}_{tier}"] = TIERS[tier-1][0]+reach
            lines = []
            for i, (amount, unit, places, label, welcome) in enumerate(self.gains(work), 1):
                value = f"[Player.MakeScope.Var('{PREFIX}gain_{i}').GetValue|{places}]"
                lines.append(f"#{'G' if welcome else 'R'} {'+' if amount > 0 else '-'}{value}{unit}#!  {label}")
            labels[f"gains_{work}"] = "\\n".join(lines)
            count = "" if limit == 1 else f"  #Y Level {self.level_text(work)}#!"
            about = f"${PREFIX}{work}_tt$" if work in VISITED else f"${PREFIX}work_{work}_about$"
            labels[f"{work}_hint"] = f"#T {name}#!{count}\\n{about}"
        return dict(labels)
