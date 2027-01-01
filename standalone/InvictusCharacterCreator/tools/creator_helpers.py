# Adapted from the Omniluxia character creator. Generated helpers; see build.py.

AGE_PRESETS = [
    # (idx, age, cost, label)
    (1, 18,  30, "18 (Youth)"),
    (2, 22,  15, "22 (Young)"),
    (3, 26,   0, "26 (Prime)"),
    (4, 30,   0, "30 (Prime)"),
    (5, 35,   0, "35 (Mature)"),
    (6, 42,  -5, "42 (Seasoned)"),
    (7, 50, -15, "50 (Veteran)"),
    (8, 60, -25, "60 (Elder)"),
]

TRAITS = [
    # Personality (16)
    ("just",            "Just",            25, "personality", ["arbitrary"],      None),
    ("arbitrary",       "Arbitrary",      -20, "personality", ["just"],           None),
    ("merciful",        "Merciful",        20, "personality", ["cruel"],          None),
    ("cruel",           "Cruel",           -5, "personality", ["merciful"],       None),
    ("righteous",       "Righteous",       20, "personality", ["corrupt"],        None),
    ("corrupt",         "Corrupt",          0, "personality", ["righteous"],      None),
    ("pious",           "Pious",           10, "personality", ["sceptical"],      None),
    ("sceptical",       "Sceptical",       15, "personality", ["pious", "zealous"], None),
    ("zealous",         "Zealous",         15, "personality", ["sceptical", "tolerant"], None),
    ("tolerant",        "Tolerant",        25, "personality", ["zealous"],        None),
    ("crafty",          "Crafty",          30, "personality", ["guileless"],      None),
    ("guileless",       "Guileless",      -15, "personality", ["crafty"],         None),
    ("scholar",         "Scholar",         35, "personality", ["narrowminded"],   None),
    ("narrowminded",    "Narrowminded",   -10, "personality", ["scholar"],        None),
    ("silver_tongued",  "Silver-Tongued",  35, "personality", ["blunt"],          None),
    ("blunt",           "Blunt",          -10, "personality", ["silver_tongued"], None),

    # Military & Status (5)
    ("victorious",      "Victorious",      45, "military",    [],                 None),
    ("conqueror",       "Conqueror",       45, "military",    [],                 None),
    ("orator",          "Orator",          50, "military",    [],                 None),
    ("poet",            "Poet",            25, "military",    [],                 None),
    ("founder",         "Founder",         40, "military",    [],                 None),

    # Congenital & Flaws (8)
    ("fair",            "Fair",            25, "congenital",  ["ugly", "omni_beautiful", "omni_hideous"], None),
    ("omni_beautiful",  "Beautiful",       45, "congenital",  ["fair", "ugly", "omni_hideous"],           None),
    ("ugly",            "Ugly",           -10, "congenital",  ["fair", "omni_beautiful", "omni_hideous"], None),
    ("omni_hideous",    "Hideous",        -20, "congenital",  ["fair", "omni_beautiful", "ugly"],         None),
    ("lisp",            "Lisp",           -10, "congenital",  [],                 None),
    ("stutter",         "Stutter",        -10, "congenital",  [],                 None),
    ("hunchback",       "Hunchback",      -10, "congenital",  [],                 None),
    ("limp",            "Limp",           -20, "congenital",  [],                 None),

    # Magic Tiers (3) - Archmage locked in Strict; Grand Archmage gated to Heroic/Unlimited
    ("mage_trait",           "Mage",           75, "magic_tier",   ["archmage_trait", "grand_archmage_trait"], None),
    ("archmage_trait",       "Archmage",      185, "magic_tier",   ["mage_trait", "grand_archmage_trait"],     "no_strict"),
    ("grand_archmage_trait", "Grand Archmage",280, "magic_tier",   ["mage_trait", "archmage_trait"],           "heroic"),

    # Magic Schools (8) - Requires a Magic Tier
    ("elementalist_trait", "Elementalist",     45, "magic_school", [], None),
    ("necromancer_trait",  "Necromancer",      60, "magic_school", [], None),
    ("illusionist_trait",  "Illusionist",      45, "magic_school", [], None),
    ("diviner_trait",      "Diviner",          45, "magic_school", [], None),
    ("psionic_trait",      "Psionic",          65, "magic_school", [], None),
    ("cleric_trait",       "Cleric",           45, "magic_school", [], None),
    ("druid_trait",        "Druid",            45, "magic_school", [], None),
    ("warlock_trait",      "Warlock",          60, "magic_school", [], None),

    # Supernatural Forms (3) - Werewolf locked in Strict; Lich & Vampire gated to Heroic/Unlimited
    ("werewolf",        "Werewolf",       110, "supernatural", ["vampire_trait", "lich_trait"], "no_strict"),
    ("vampire_trait",   "Vampire",        150, "supernatural", ["werewolf", "lich_trait"],      "heroic"),
    ("lich_trait",      "Lich",           200, "supernatural", ["werewolf", "vampire_trait"],   "heroic"),

    # Bloodlines (6) - Disabled in Strict MP
    ("blood_of_the_artheousan_kings", "Artheousan Kings", 95, "bloodline", [], "bloodline"),
    ("blood_of_the_eptelonian_chiefs","Eptelonian Chiefs",95, "bloodline", [], "bloodline"),
    ("blood_of_atheusian_shores",     "Atheusian Shores", 95, "bloodline", [], "bloodline"),
    ("blood_of_the_harbor_founders",  "Harbor Founders",  85, "bloodline", [], "bloodline"),
    ("blood_of_midnadg",              "Blood of Midnadg", 75, "bloodline", [], "bloodline"),
    ("blood_of_euralyean",            "Blood of Euralyean",70,"bloodline", [], "bloodline"),
]

NICKNAMES = [
    (1,  "NICKNAME_THE_VICTORIOUS",   "The Victorious"),
    (2,  "NICKNAME_THE_CONQUEROR",    "The Conqueror"),
    (3,  "NICKNAME_THE_ANCIENT",      "The Ancient"),
    (4,  "NICKNAME_THE_SHIELD",       "The Shield"),
    (5,  "NICKNAME_THE_HAMMER",       "The Hammer"),
    (6,  "NICKNAME_THE_AXE",          "The Axe"),
    (7,  "NICKNAME_THE_MACE",         "The Mace"),
    (8,  "NICKNAME_THE_MAGNANIMOUS",  "The Magnanimous"),
    (9,  "NICKNAME_THE_LOYAL",        "The Loyal"),
    (10, "NICKNAME_THE_CHARMING",     "The Charming"),
    (11, "NICKNAME_THE_STRICT",       "The Strict"),
    (12, "NICKNAME_THE_SOLDIER",      "The Soldier"),
    (13, "OMNI_CC_NICK_ARCANE",       "The Arcane"),
    (14, "OMNI_CC_NICK_UNDYING",      "The Undying"),
    (15, "OMNI_CC_NICK_SHADOW",       "The Shadowborn"),
    (16, "OMNI_CC_NICK_IRON",         "Ironhand"),
    (17, "OMNI_CC_NICK_DAWN",         "Dawnbringer"),
    (18, "OMNI_CC_NICK_STORM",        "Stormcaller"),
    (19, "OMNI_CC_NICK_WANDERER",     "The Wanderer"),
    (20, "OMNI_CC_NICK_SOVEREIGN",    "The Sovereign"),
]

SKIN_PRESETS = [
    (1,  "Porcelain",    0.10, 0.15),
    (2,  "Fair",         0.25, 0.25),
    (3,  "Warm Ivory",   0.38, 0.35),
    (4,  "Olive",        0.52, 0.45),
    (5,  "Bronze",       0.65, 0.55),
    (6,  "Deep Umber",   0.82, 0.72),
    (7,  "Obsidian",     0.92, 0.88),
    (8,  "Ashen Pale",   0.05, 0.05),
    (9,  "Crimson",      0.95, 0.67),
    (10, "Dusk",         0.75, 0.82),
]

HAIR_COLOR_PRESETS = [
    (1,  "Raven Black",  0.10, 0.92),
    (2,  "Dark Brown",   0.25, 0.75),
    (3,  "Chestnut",     0.40, 0.60),
    (4,  "Auburn",       0.65, 0.52),
    (5,  "Crimson Red",  0.88, 0.48),
    (6,  "Golden",       0.52, 0.22),
    (7,  "Platinum",     0.20, 0.08),
    (8,  "Silver",       0.05, 0.12),
    (9,  "Ash Grey",     0.08, 0.40),
    (10, "Snow White",   0.02, 0.02),
]

EYE_COLOR_PRESETS = [
    (1, "Dark Brown",    0.20, 0.85),
    (2, "Amber",         0.48, 0.55),
    (3, "Hazel",         0.42, 0.65),
    (4, "Emerald",       0.32, 0.35),
    (5, "Sapphire",      0.15, 0.35),
    (6, "Ice Blue",      0.10, 0.12),
    (7, "Silver",        0.05, 0.08),
    (8, "Crimson",       0.92, 0.45),
]

HAIRSTYLE_PRESETS = [
    (1,  "Roman",        "roman_hairstyles"),
    (2,  "Hellenic",     "greek_hairstyles"),
    (3,  "Celtic",       "celtic_hairstyles"),
    (4,  "Germanic",     "germanic_hairstyles"),
    (5,  "Persian",      "persian_hairstyles"),
    (6,  "High Elven",   "high_elf_hairstyles"),
    (7,  "Forest Elven", "forest_elf_hairstyles"),
    (8,  "Dwarven",      "golden_dwarven_hairstyles"),
    (9,  "Steppe",       "great_steppes_hairstyles"),
    (10, "Norrfalie",    "norrfalie_hairstyles"),
]

BEARD_PRESETS = [
    (1, "Clean-Shaven",  "no_beard"),
    (2, "Close-Cropped", "omni_close_cropped_beards"),
    (3, "Forked",        "omni_forked_beards"),
    (4, "Hellenic",      "greek_beards"),
    (5, "Persian",       "persian_beards"),
    (6, "Germanic",      "germanic_beards"),
    (7, "Dwarven",       "dwarven_beards"),
    (8, "Royal Dwarf",   "golden_dwarf_beards"),
]

CLOTHES_PRESETS = [
    (1,  "Imperial",     "roman_clothes"),
    (2,  "Hellenic",     "greek_clothes"),
    (3,  "Persian",      "persian_clothes"),
    (4,  "High Elven",   "high_elf_clothes"),
    (5,  "Forest Elven", "forest_elf_clothes"),
    (6,  "Dwarven",      "golden_dwarf_clothes"),
    (7,  "Werhen Noble", "werhen_clothes"),
    (8,  "Knight Plate", "werhen_soldier_clothes_template"),
    (9,  "Elven Armor",  "high_elf_soldier_clothes_template"),
    (10, "Dwarf Armor",  "golden_dwarf_soldier_clothes_template"),
]

CLOAK_PRESETS = [
    (1, "None",          "no_top_layer"),
    (2, "Order Cloak",   "ob_order_cloak_template"),
    (3, "Lich Mantle",   "omni_lich_mantle_template"),
    (4, "Goblin Crown",  "omni_goblin_crown_top_layer"),
    (5, "Moth Mantle",   "omni_moth_wing_mantle"),
    (6, "Imperial Cloak","roman_top_layer"),
    (7, "Hellenic Cloak","greek_top_layer"),
    (8, "Germanic Fur",  "germanic_top_layer"),
]

def build_script_values() -> str:
    lines = [
        "# Generated by tools/build_char_creator_gui.py - do not edit by hand.",
        "# Strictly topologically ordered (zero forward references, zero scripted_trigger dependencies).",
        "",
    ]

    # 1. Category counts FIRST (referenced by spell_points_max and SGUIs)
    for cat in ("personality", "military", "congenital", "magic_tier", "magic_school", "supernatural", "bloodline"):
        lines.append(f"omni_cc_count_{cat} = {{")
        lines.append("\tvalue = 0")
        for key, _lbl, _cost, tcat, _opp, _gate in TRAITS:
            if tcat == cat:
                lines.append(f"\tif = {{ limit = {{ has_variable = omni_cc_t_{key} }} add = 1 }}")
        lines.append("}")
        lines.append("")

    # 2. Budgets & base costs
    lines += [
        "omni_cc_budget_max = {",
        "\tvalue = 400",
        "\tif = { limit = { has_global_variable = omni_rule_cc_budget_strict } subtract = 150 }",
        "\tif = { limit = { has_global_variable = omni_rule_cc_budget_heroic } add = 200 }",
        "\tif = { limit = { has_global_variable = omni_rule_cc_budget_unlimited } add = 9599 }",
        "}",
        "",
    ]

    stat_cum = {
        0: -12, 1: -9, 2: -6, 3: -3, 4: 0,
        5: 6, 6: 12, 7: 24, 8: 36, 9: 58, 10: 80,
        11: 115, 12: 150, 13: 205, 14: 260, 15: 315,
    }
    for stat in ("martial", "finesse", "charisma", "zeal"):
        lines.append(f"omni_cc_cost_{stat} = {{")
        lines.append("\tvalue = 0")
        for val, cost in stat_cum.items():
            if cost != 0:
                lines.append(f"\tif = {{ limit = {{ has_variable = omni_cc_{stat} var:omni_cc_{stat} = {val} }} add = {cost} }}")
        lines.append("}")
        lines.append("")

    lines.append("omni_cc_cost_age = {")
    lines.append("\tvalue = 0")
    for idx, _age, cost, _lbl in AGE_PRESETS:
        if cost != 0:
            lines.append(f"\tif = {{ limit = {{ has_variable = omni_cc_age_idx var:omni_cc_age_idx = {idx} }} add = {cost} }}")
    lines.append("}")
    lines.append("")

    lines.append("omni_cc_cost_race = {")
    lines.append("\tvalue = 0")
    for idx, _tr, cost, _lbl, *_ in RACES:
        if cost != 0:
            lines.append(f"\tif = {{ limit = {{ has_variable = omni_cc_race var:omni_cc_race = {idx} }} add = {cost} }}")
    lines.append("}")
    lines.append("")

    # 3. Equipment budget values BEFORE omni_cc_positive_points
    lines.append("omni_cc_gear_budget_max = {")
    lines.append("\tvalue = 150")
    lines.append("\tif = { limit = { has_global_variable = omni_rule_cc_budget_heroic } add = 100 }")
    lines.append("\tif = { limit = { OR = { has_global_variable = omni_rule_cc_gear_unlimited has_global_variable = omni_rule_cc_budget_unlimited } } add = 9849 }")
    lines.append("}")
    lines.append("")

    lines.append("omni_cc_gear_spent = {")
    lines.append("\tvalue = 0")
    for item_id, _lbl, cost, _tier in EQUIPMENT:
        lines.append(f"\tif = {{ limit = {{ has_variable = omni_cc_g_{item_id} }} add = {cost} }}")
    lines.append("}")
    lines.append("")

    lines.append("omni_cc_count_gear = {")
    lines.append("\tvalue = 0")
    for item_id, *_ in EQUIPMENT:
        lines.append(f"\tif = {{ limit = {{ has_variable = omni_cc_g_{item_id} }} add = 1 }}")
    lines.append("}")
    lines.append("")

    lines.append("omni_cc_gear_cap_max = {")
    lines.append("\tvalue = 2")
    lines.append("\tif = { limit = { has_global_variable = omni_rule_cc_budget_strict } subtract = 1 }")
    lines.append("\tif = { limit = { OR = { has_global_variable = omni_rule_cc_gear_unlimited has_global_variable = omni_rule_cc_budget_unlimited } } add = 97 }")
    lines.append("}")
    lines.append("")

    lines.append("omni_cc_gear_slots_remaining = {")
    lines.append("\tvalue = omni_cc_gear_cap_max")
    lines.append("\tsubtract = omni_cc_count_gear")
    lines.append("}")
    lines.append("")

    lines.append("omni_cc_gear_points_remaining = {")
    lines.append("\tvalue = omni_cc_gear_budget_max")
    lines.append("\tsubtract = omni_cc_gear_spent")
    lines.append("}")
    lines.append("")

    # 4. Spell points (all dependencies defined above!)
    lines.append("omni_cc_spell_points_max = {")
    lines.append("\tvalue = 0")
    lines.append("\tif = { limit = { has_variable = omni_cc_t_mage_trait } add = 2 }")
    lines.append("\tif = { limit = { has_variable = omni_cc_t_archmage_trait } add = 3 }")
    lines.append("\tif = { limit = { has_variable = omni_cc_t_grand_archmage_trait } add = 5 }")
    lines.append("\tif = { limit = { has_global_variable = omni_rule_cc_budget_unlimited omni_cc_count_magic_tier >= 1 } add = 99 }")
    lines.append("}")
    lines.append("")

    lines.append("omni_cc_spell_points_spent = {")
    lines.append("\tvalue = 0")
    for sp_id, _lbl, _mt in SPELLS:
        lines.append(f"\tif = {{ limit = {{ has_variable = omni_cc_sp_{sp_id} }} add = 1 }}")
    lines.append("}")
    lines.append("")

    lines.append("omni_cc_spell_points_remaining = {")
    lines.append("\tvalue = omni_cc_spell_points_max")
    lines.append("\tsubtract = omni_cc_spell_points_spent")
    lines.append("}")
    lines.append("")

    # 5. Positive costs (all dependencies defined above!)
    lines.append("omni_cc_positive_points = {")
    lines.append("\tvalue = 0")
    for stat in ("martial", "finesse", "charisma", "zeal"):
        lines.append(f"\tif = {{ limit = {{ omni_cc_cost_{stat} > 0 }} add = omni_cc_cost_{stat} }}")
    lines.append("\tif = { limit = { omni_cc_cost_age > 0 } add = omni_cc_cost_age }")
    lines.append("\tadd = omni_cc_cost_race")
    for key, _lbl, cost, _cat, _opp, _gate in TRAITS:
        if cost > 0:
            lines.append(f"\tif = {{ limit = {{ has_variable = omni_cc_t_{key} }} add = {cost} }}")
    lines.append("\tif = {")
    lines.append("\t\tlimit = { NOR = { has_global_variable = omni_rule_cc_gear_off has_global_variable = omni_rule_cc_gear_separate has_global_variable = omni_rule_cc_gear_unlimited has_global_variable = omni_rule_cc_budget_unlimited } }")
    lines.append("\t\tadd = omni_cc_gear_spent")
    lines.append("\t}")
    lines.append("\tif = { limit = { has_variable = omni_cc_married var:omni_cc_married = 1 } add = 15 }")
    lines.append("\tif = { limit = { has_variable = omni_cc_sons var:omni_cc_sons = 1 } add = 15 }")
    lines.append("\tif = { limit = { has_variable = omni_cc_sons var:omni_cc_sons = 2 } add = 30 }")
    lines.append("\tif = { limit = { has_variable = omni_cc_daughters var:omni_cc_daughters = 1 } add = 15 }")
    lines.append("\tif = { limit = { has_variable = omni_cc_daughters var:omni_cc_daughters = 2 } add = 30 }")
    lines.append("\tif = { limit = { has_variable = omni_cc_wealthy var:omni_cc_wealthy = 1 } add = 20 }")
    lines.append("\tif = { limit = { has_variable = omni_cc_beloved var:omni_cc_beloved = 1 } add = 25 }")
    lines.append("\tif = { limit = { has_variable = omni_cc_renowned var:omni_cc_renowned = 1 } add = 20 }")
    lines.append("\tif = { limit = { has_variable = omni_cc_companion var:omni_cc_companion = 1 } add = 55 }")
    lines.append("\tif = { limit = { has_variable = omni_cc_convert_realm var:omni_cc_convert_realm = 1 } add = 50 }")
    lines.append("}")
    lines.append("")

    # 6. Flaw refunds (capped at -60)
    lines.append("omni_cc_flaw_refund_raw = {")
    lines.append("\tvalue = 0")
    for stat in ("martial", "finesse", "charisma", "zeal"):
        lines.append(f"\tif = {{ limit = {{ omni_cc_cost_{stat} < 0 }} add = omni_cc_cost_{stat} }}")
    lines.append("\tif = { limit = { omni_cc_cost_age < 0 } add = omni_cc_cost_age }")
    for key, _lbl, cost, _cat, _opp, _gate in TRAITS:
        if cost < 0:
            lines.append(f"\tif = {{ limit = {{ has_variable = omni_cc_t_{key} }} add = {cost} }}")
    lines.append("\tif = { limit = { has_variable = omni_cc_nemesis var:omni_cc_nemesis = 1 } add = -15 }")
    lines.append("}")
    lines.append("")

    lines.append("omni_cc_flaw_refund_capped = {")
    lines.append("\tvalue = omni_cc_flaw_refund_raw")
    lines.append("\tmin = -60")
    lines.append("}")
    lines.append("")

    lines.append("omni_cc_points_spent = {")
    lines.append("\tvalue = omni_cc_positive_points")
    lines.append("\tadd = omni_cc_flaw_refund_capped")
    lines.append("\tmin = 0")
    lines.append("}")
    lines.append("")

    lines.append("omni_cc_points_remaining = {")
    lines.append("\tvalue = omni_cc_budget_max")
    lines.append("\tsubtract = omni_cc_points_spent")
    lines.append("}")
    lines.append("")

    lines.append("omni_cc_budget_fraction = {")
    lines.append("\tvalue = omni_cc_points_spent")
    lines.append("\tif = {")
    lines.append("\t\tlimit = { omni_cc_budget_max > 0 }")
    lines.append("\t\tdivide = omni_cc_budget_max")
    lines.append("\t}")
    lines.append("\tmin = 0")
    lines.append("\tmax = 1")
    lines.append("}")
    lines.append("")

    return "\n".join(lines)

def build_sync_effects() -> str:
    lines = [
        "# Generated by tools/build_char_creator_gui.py - do not edit by hand.",
        "",
        "omni_cc_clear_all_trait_vars = {",
    ]
    for key, *_ in TRAITS:
        lines.append(f"\tremove_variable = omni_cc_t_{key}")
    for item_id, *_ in EQUIPMENT:
        lines.append(f"\tremove_variable = omni_cc_g_{item_id}")
    for sp_id, *_ in SPELLS:
        lines.append(f"\tremove_variable = omni_cc_sp_{sp_id}")
    lines.append("}")
    lines.append("")

    # Grant selected starting equipment to finalized character
    lines.append("omni_cc_grant_gear_to_final_char = {")
    lines.append("\tif = {")
    lines.append("\t\tlimit = { omni_cc_gear_enabled = yes }")
    lines.append("\t\tscope:omni_cc_final_char = {")
    for item_id, *_ in EQUIPMENT:
        lines.append(f"\t\t\tif = {{ limit = {{ root = {{ has_variable = omni_cc_g_{item_id} }} }} give_character_an_item = {{ item_ID = {item_id} }} }}")
    lines.append("\t\t}")
    lines.append("\t}")
    lines.append("}")
    lines.append("")

    # Grant school tier unlocks + hand-picked starting spells to finalized mage
    lines.append("omni_cc_grant_spells_to_final_char = {")
    lines.append("\tif = {")
    lines.append("\t\tlimit = { omni_cc_count_magic_tier >= 1 }")
    lines.append("\t\tscope:omni_cc_final_char = {")
    lines.append("\t\t\tset_variable = omni_sb_start_checked")
    # Unlock school tiers matching chosen magic school & tier
    tiered_schools = [
        ("diviner_trait",      "diviner"),
        ("hierophant_trait",   "hierophant"),
        ("cleric_trait",       "cleric"),
        ("illusionist_trait",  "illusionist"),
        ("elementalist_trait", "elementalist"),
        ("druid_trait",        "druid"),
        ("necromancer_trait",  "necromancer"),
        ("warlock_trait",      "warlock"),
    ]
    for trait_k, sc in tiered_schools:
        lines.append(f"\t\t\tif = {{")
        lines.append(f"\t\t\t\tlimit = {{ has_trait = {trait_k} }}")
        lines.append(f"\t\t\t\tif = {{ limit = {{ OR = {{ has_trait = archmage_trait has_trait = grand_archmage_trait }} }} set_variable = {sc}_t2_unlocked_var set_variable = {sc}_t3_unlocked_var }}")
        lines.append(f"\t\t\t\tif = {{ limit = {{ has_trait = grand_archmage_trait }} set_variable = {sc}_t4_unlocked_var }}")
        lines.append(f"\t\t\t}}")
    for sp_id, *_ in SPELLS:
        lines.append(f"\t\t\tif = {{ limit = {{ root = {{ has_variable = omni_cc_sp_{sp_id} }} }} omni_learn_spell = {{ SPELL = {sp_id} }} }}")
    lines.append("\t\t\trecalculate_character_magic_vars = yes")
    lines.append("\t\t}")
    lines.append("\t}")
    lines.append("}")
    lines.append("")

    # Draft creation helper: flat if blocks (no deep else_if recursion!)
    lines.append("omni_cc_spawn_with_age = {")
    lines.append("\tif = {")
    lines.append("\t\tlimit = { var:omni_cc_female = 1 }")
    lines.append("\t\tif = { limit = { var:omni_cc_race = 0 } create_character = { culture = root.culture religion = root.religion female = yes age = $AGE$ no_stats = yes no_traits = yes save_scope_as = omni_cc_new_draft } }")
    for idx, *_ in RACES:
        first_c = RACE_SUBCULTURES[idx][0]
        lines.append(f"\t\tif = {{ limit = {{ var:omni_cc_race = {idx} }} create_character = {{ culture = {first_c} religion = root.religion female = yes age = $AGE$ no_stats = yes no_traits = yes save_scope_as = omni_cc_new_draft }} }}")
    lines.append("\t}")
    lines.append("\telse = {")
    lines.append("\t\tif = { limit = { var:omni_cc_race = 0 } create_character = { culture = root.culture religion = root.religion female = no age = $AGE$ no_stats = yes no_traits = yes save_scope_as = omni_cc_new_draft } }")
    for idx, *_ in RACES:
        first_c = RACE_SUBCULTURES[idx][0]
        lines.append(f"\t\tif = {{ limit = {{ var:omni_cc_race = {idx} }} create_character = {{ culture = {first_c} religion = root.religion female = no age = $AGE$ no_stats = yes no_traits = yes save_scope_as = omni_cc_new_draft }} }}")
    lines.append("\t}")
    lines.append("}")
    lines.append("")

    # Literal age draft creation (flat if blocks)
    lines.append("omni_cc_create_draft_by_age = {")
    for idx, age, _c, _l in AGE_PRESETS:
        lines.append(f"\tif = {{ limit = {{ var:omni_cc_age_idx = {idx} }} omni_cc_spawn_with_age = {{ AGE = {age} }} }}")
    lines.append("}")
    lines.append("")

    # Sync exact chosen sub-culture and religion onto draft (flat if blocks)
    lines.append("omni_cc_sync_culture_religion_to_draft = {")
    lines.append("\tvar:omni_cc_draft = {")
    for idx, *_ in RACES:
        subs = RACE_SUBCULTURES[idx]
        lines.append(f"\t\tif = {{")
        lines.append(f"\t\t\tlimit = {{ root.var:omni_cc_race = {idx} }}")
        for j, ckey in enumerate(subs, 1):
            lines.append(f"\t\t\tif = {{ limit = {{ root.var:omni_cc_culture_idx = {j} }} set_culture = {ckey} }}")
        lines.append("\t\t}")
    lines.append("\t\tif = { limit = { root.var:omni_cc_religion = 0 } set_character_religion = root.religion }")
    for ridx, rkey, _rlbl in RELIGIONS:
        lines.append(f"\t\tif = {{ limit = {{ root.var:omni_cc_religion = {ridx} }} set_character_religion = {rkey} }}")
    lines.append("\t}")
    lines.append("}")
    lines.append("")

    # Sync race + traits onto draft (flat if blocks)
    lines.append("omni_cc_sync_traits_to_draft = {")
    lines.append("\tvar:omni_cc_draft = {")
    for _idx, tr, _c, _l, *_ in RACES:
        lines.append(f"\t\tif = {{ limit = {{ has_trait = {tr} }} remove_trait = {tr} }}")
    for idx, tr, _c, _l, *_ in RACES:
        lines.append(f"\t\tif = {{ limit = {{ root.var:omni_cc_race = {idx} }} add_trait = {tr} }}")
    for key, *_ in TRAITS:
        lines.append(f"\t\tif = {{ limit = {{ root = {{ has_variable = omni_cc_t_{key} }} NOT = {{ has_trait = {key} }} }} add_trait = {key} }}")
        lines.append(f"\t\tif = {{ limit = {{ root = {{ NOT = {{ has_variable = omni_cc_t_{key} }} }} has_trait = {key} }} remove_trait = {key} }}")
    lines.append("\t}")
    lines.append("}")
    lines.append("")

    # Sync nickname onto draft (flat if blocks)
    lines.append("omni_cc_sync_nickname_to_draft = {")
    lines.append("\tvar:omni_cc_draft = {")
    for idx, nick, _lbl in NICKNAMES:
        lines.append(f"\t\tif = {{ limit = {{ root.var:omni_cc_nickname = {idx} }} add_nickname = {nick} }}")
    lines.append("\t}")
    lines.append("}")
    lines.append("")

    # Sync appearance flag vars onto draft character (plain has_variable flags for portrait_modifiers)
    lines.append("omni_cc_sync_appearance_to_draft = {")
    lines.append("\tvar:omni_cc_draft = {")
    app_counts = [
        ("skin", len(SKIN_PRESETS)),
        ("hair_color", len(HAIR_COLOR_PRESETS)),
        ("eye_color", len(EYE_COLOR_PRESETS)),
        ("hairstyle", len(HAIRSTYLE_PRESETS)),
        ("beard", len(BEARD_PRESETS)),
        ("clothes", len(CLOTHES_PRESETS)),
        ("cloak", len(CLOAK_PRESETS)),
    ]
    for cname, n in app_counts:
        for k in range(1, n + 1):
            lines.append(f"\t\tremove_variable = omni_cc_v_{cname}_{k}")
        for k in range(1, n + 1):
            lines.append(f"\t\tif = {{ limit = {{ root = {{ has_variable = omni_cc_{cname} var:omni_cc_{cname} = {k} }} }} set_variable = omni_cc_v_{cname}_{k} }}")
    lines.append("\t\tif = { limit = { root = { has_variable = omni_cc_bald var:omni_cc_bald = 1 } } set_variable = { name = bald value = 1 } }")
    lines.append("\t\telse = { remove_variable = bald }")
    lines.append("\t}")
    lines.append("}")
    lines.append("")

    # Surprise Me! effect (called once via omni_cc_ev.14)
    race_roll = " ".join(f"1 = {{ set_variable = {{ name = omni_cc_race value = {idx} }} }}" for idx, *_ in RACES)
    age_roll = " ".join(f"1 = {{ set_variable = {{ name = omni_cc_age_idx value = {idx} }} }}" for idx, *_ in AGE_PRESETS)
    nick_roll = " ".join(f"1 = {{ set_variable = {{ name = omni_cc_nickname value = {idx} }} }}" for idx, *_ in NICKNAMES)
    lines += [
        "omni_cc_surprise_me_effect = {",
        "\tomni_cc_init_defaults = yes",
        f"\trandom_list = {{ {race_roll} }}",
        "\tset_variable = { name = omni_cc_culture_idx value = 1 }",
        "\trandom_list = { 1 = { set_variable = { name = omni_cc_female value = 0 } } 1 = { set_variable = { name = omni_cc_female value = 1 } } }",
        f"\trandom_list = {{ {age_roll} }}",
        f"\trandom_list = {{ 4 = {{ set_variable = {{ name = omni_cc_nickname value = 0 }} }} {nick_roll} }}",
        "\trandom_list = {",
        "\t\t1 = { set_variable = { name = omni_cc_arch_pick value = 1 } }",
        "\t\t1 = { set_variable = { name = omni_cc_arch_pick value = 2 } }",
        "\t\t1 = { set_variable = { name = omni_cc_arch_pick value = 3 } }",
        "\t\t1 = { set_variable = { name = omni_cc_arch_pick value = 4 } }",
        "\t\t1 = { set_variable = { name = omni_cc_arch_pick value = 5 } }",
        "\t\t1 = { set_variable = { name = omni_cc_arch_pick value = 10 } }",
        "\t}",
        "\tomni_cc_apply_selected_archetype = yes",
        "\ttrigger_event = { id = omni_cc_ev.1 }",
        "\ttrigger_event = { id = omni_cc_ev.3 }",
        "}",
        "",
    ]

    # 12 One-Click Archetype dispatcher (called once via omni_cc_ev.15)
    # Respects Strict-mode gates (Archmage -> Mage fallback, Werewolf & Uncommon gear skipped in Strict)
    trait_gate_map = {k: g for k, _l, _c, _cat, _o, g in TRAITS}
    gear_tier_map = {i: t for i, _l, _c, t in EQUIPMENT}
    spell_tier_map = {s: mt for s, _l, mt in SPELLS}
    archetypes = [
        (1,  10, 5, 4, 5, ["conqueror"],                                       ["item_sword", "item_plate_armour"],   []),
        (2,   4, 5, 4, 9, ["scholar", "archmage_trait", "elementalist_trait"], [],                                    ["fireball", "chain_lightning"]),
        (3,   4, 6, 10, 4,["silver_tongued", "orator", "fair"],                ["item_ring_of_confidence"],           []),
        (4,   7, 9, 5, 4, ["crafty", "cruel"],                                 ["item_chainmail"],                    []),
        (5,   6, 7, 8, 6, ["just", "righteous"],                               ["item_crown", "item_royal_banner"],   []),
        (6,   4, 11, 5, 4,["founder", "scholar"],                              ["item_chainmail"],                    []),
        (7,   7, 4, 5, 9, ["pious", "mage_trait", "cleric_trait"],             ["item_shield"],                       ["restoration", "light_shields"]),
        (8,   4, 5, 4, 9, ["cruel", "archmage_trait", "necromancer_trait"],    [],                                    ["summon_warborn", "death_ray"]),
        (9,   6, 6, 5, 8, ["tolerant", "mage_trait", "druid_trait"],           ["item_elven_bow"],                    ["plant_growth", "arcane_aegis"]),
        (10,  9, 6, 4, 6, ["werewolf", "conqueror"],                           ["item_axe"],                          []),
        (11,  4, 8, 8, 7, ["crafty", "mage_trait", "illusionist_trait"],       [],                                    ["fear_hex", "arcane_aegis"]),
        (12,  8, 4, 6, 9, ["zealous", "victorious"],                           ["item_spear", "item_grand_helmet"],   []),
    ]
    lines.append("omni_cc_apply_selected_archetype = {")
    lines.append("\tomni_cc_clear_all_trait_vars = yes")
    for aidx, m, f, c, z, trs, grs, sps in archetypes:
        body = [
            f"set_variable = {{ name = omni_cc_martial value = {m} }}",
            f"set_variable = {{ name = omni_cc_finesse value = {f} }}",
            f"set_variable = {{ name = omni_cc_charisma value = {c} }}",
            f"set_variable = {{ name = omni_cc_zeal value = {z} }}",
        ]
        for tk in trs:
            g = trait_gate_map.get(tk)
            if tk == "archmage_trait":
                body.append("if = { limit = { omni_cc_standard_traits_allowed = yes } set_variable = { name = omni_cc_t_archmage_trait value = 1 } } else = { set_variable = { name = omni_cc_t_mage_trait value = 1 } }")
            elif g == "no_strict":
                body.append(f"if = {{ limit = {{ omni_cc_standard_traits_allowed = yes }} set_variable = {{ name = omni_cc_t_{tk} value = 1 }} }}")
            else:
                body.append(f"set_variable = {{ name = omni_cc_t_{tk} value = 1 }}")
        for gk in grs:
            gt = gear_tier_map.get(gk, "common")
            if gt == "uncommon":
                body.append(f"if = {{ limit = {{ omni_cc_gear_enabled = yes omni_cc_uncommon_gear_allowed = yes omni_cc_gear_slots_remaining >= 1 }} set_variable = {{ name = omni_cc_g_{gk} value = 1 }} }}")
            else:
                body.append(f"if = {{ limit = {{ omni_cc_gear_enabled = yes omni_cc_gear_slots_remaining >= 1 }} set_variable = {{ name = omni_cc_g_{gk} value = 1 }} }}")
        for sk in sps:
            mt = spell_tier_map.get(sk, 1)
            if mt in (2, 3):
                body.append(f"if = {{ limit = {{ OR = {{ has_variable = omni_cc_t_archmage_trait has_variable = omni_cc_t_grand_archmage_trait }} }} set_variable = {{ name = omni_cc_sp_{sk} value = 1 }} }}")
            else:
                body.append(f"set_variable = {{ name = omni_cc_sp_{sk} value = 1 }}")
        lines.append(f"\tif = {{ limit = {{ has_variable = omni_cc_arch_pick var:omni_cc_arch_pick = {aidx} }} {' '.join(body)} }}")
    lines.append("\tomni_cc_sync_stats_to_draft = yes")
    lines.append("\ttrigger_event = { id = omni_cc_ev.7 }")
    lines.append("}")
    lines.append("")

    return "\n".join(lines)

def build_portrait_modifiers() -> str:
    lines = [
        "# Generated by tools/build_char_creator_gui.py - do not edit by hand.",
        "# High-priority visual overrides active ONLY on characters with omni_cc_v_* variables.",
        "",
        "omni_cc_skin_group = {",
    ]
    for idx, _lbl, x, y in SKIN_PRESETS:
        lines += [
            f"\tomni_cc_skin_{idx} = {{",
            "\t\tdna_modifiers = {",
            f"\t\t\tcolor = {{ mode = replace gene = skin_color x = {x:.2f} y = {y:.2f} }}",
            "\t\t}",
            f"\t\tweight = {{ base = 0 modifier = {{ add = 900 has_variable = omni_cc_v_skin_{idx} }} }}",
            "\t}",
        ]
    lines += ["}", "", "omni_cc_hair_color_group = {"]
    for idx, _lbl, x, y in HAIR_COLOR_PRESETS:
        lines += [
            f"\tomni_cc_hair_color_{idx} = {{",
            "\t\tdna_modifiers = {",
            f"\t\t\tcolor = {{ mode = replace gene = hair_color x = {x:.2f} y = {y:.2f} }}",
            "\t\t}",
            f"\t\tweight = {{ base = 0 modifier = {{ add = 900 has_variable = omni_cc_v_hair_color_{idx} }} }}",
            "\t}",
        ]
    lines += ["}", "", "omni_cc_eye_color_group = {"]
    for idx, _lbl, x, y in EYE_COLOR_PRESETS:
        lines += [
            f"\tomni_cc_eye_color_{idx} = {{",
            "\t\tdna_modifiers = {",
            f"\t\t\tcolor = {{ mode = replace gene = eye_color x = {x:.2f} y = {y:.2f} }}",
            "\t\t}",
            f"\t\tweight = {{ base = 0 modifier = {{ add = 900 has_variable = omni_cc_v_eye_color_{idx} }} }}",
            "\t}",
        ]
    lines += ["}", "", "omni_cc_hairstyle_group = {"]
    for idx, _lbl, tmpl in HAIRSTYLE_PRESETS:
        lines += [
            f"\tomni_cc_hairstyle_{idx} = {{",
            "\t\tdna_modifiers = {",
            f"\t\t\taccessory = {{ mode = replace_template gene = hairstyles template = {tmpl} }}",
            "\t\t}",
            f"\t\tweight = {{ base = 0 modifier = {{ add = 900 has_variable = omni_cc_v_hairstyle_{idx} }} }}",
            "\t}",
        ]
    lines += ["}", "", "omni_cc_beard_group = {"]
    for idx, _lbl, tmpl in BEARD_PRESETS:
        lines += [
            f"\tomni_cc_beard_{idx} = {{",
            "\t\tdna_modifiers = {",
            f"\t\t\taccessory = {{ mode = replace_template gene = beards template = {tmpl} }}",
            "\t\t}",
            f"\t\tweight = {{ base = 0 modifier = {{ add = 900 is_female = no has_variable = omni_cc_v_beard_{idx} }} }}",
            "\t}",
        ]
    lines += ["}", "", "omni_cc_clothes_group = {"]
    for idx, _lbl, tmpl in CLOTHES_PRESETS:
        lines += [
            f"\tomni_cc_clothes_{idx} = {{",
            "\t\tdna_modifiers = {",
            f"\t\t\taccessory = {{ mode = replace_template gene = clothes template = {tmpl} }}",
            "\t\t}",
            f"\t\tweight = {{ base = 0 modifier = {{ add = 900 has_variable = omni_cc_v_clothes_{idx} }} }}",
            "\t}",
        ]
    lines += ["}", "", "omni_cc_cloak_group = {"]
    for idx, _lbl, tmpl in CLOAK_PRESETS:
        lines += [
            f"\tomni_cc_cloak_{idx} = {{",
            "\t\tdna_modifiers = {",
            f"\t\t\taccessory = {{ mode = replace_template gene = clothes_layer2 template = {tmpl} }}",
            "\t\t}",
            f"\t\tweight = {{ base = 0 modifier = {{ add = 900 has_variable = omni_cc_v_cloak_{idx} }} }}",
            "\t}",
        ]
    lines.append("}")
    lines.append("")
    return "\n".join(lines)

def sgui_block(name: str, is_valid: str, effect: str, is_shown: str | None = None, effect_tooltip: str | None = None) -> str:
    out = [f"{name} = {{", "\tscope = country", "\tai_is_valid = { always = no }"]
    if is_shown:
        out.append(f"\tis_shown = {{ {is_shown} }}")
    out.append(f"\tis_valid = {{ {is_valid} }}")
    if effect_tooltip:
        out.append(f"\teffect = {{ custom_tooltip = {effect_tooltip} hidden_effect = {{ {effect} }} }}")
    else:
        out.append(f"\teffect = {{ hidden_effect = {{ {effect} }} }}")
    out.append("}")
    return "\n".join(out)

def build_scripted_guis() -> str:
    blocks = ["# Generated by tools/build_char_creator_gui.py - do not edit by hand.", ""]

    # Core actions (ZERO inline scripted effect calls — all dispatched via instant hidden events!)
    blocks.append(sgui_block("omni_cc_ach_disabled_indicator", "always = yes", "", is_shown="omni_cc_rules_disable_achievements = yes"))
    blocks.append(sgui_block("omni_cc_btn_cancel", "omni_cc_is_open = yes", "trigger_event = { id = omni_cc_ev.11 }"))
    blocks.append(sgui_block("omni_cc_btn_reset", "omni_cc_is_open = yes", "trigger_event = { id = omni_cc_ev.12 }"))
    blocks.append(sgui_block(
        "omni_cc_btn_finalize",
        "omni_cc_is_open = yes custom_tooltip = { text = omni_cc_tt_pick_race var:omni_cc_race >= 1 } custom_tooltip = { text = omni_cc_tt_over_budget OR = { omni_cc_is_unlimited = yes omni_cc_points_remaining >= 0 } } custom_tooltip = { text = omni_cc_tt_over_gear_budget omni_cc_gear_budget_valid = yes } custom_tooltip = { text = omni_cc_tt_over_spell_budget omni_cc_spell_budget_valid = yes }",
        "trigger_event = { id = omni_cc_ev.6 }",
        effect_tooltip="omni_cc_finalize_tt",
    ))
    blocks.append(sgui_block("omni_cc_btn_roll_face", "omni_cc_is_open = yes", "trigger_event = { id = omni_cc_ev.1 }"))
    blocks.append(sgui_block("omni_cc_btn_roll_name", "omni_cc_is_open = yes custom_tooltip = { text = omni_cc_tt_pick_race var:omni_cc_race >= 1 }", "trigger_event = { id = omni_cc_ev.3 }"))
    blocks.append(sgui_block("omni_cc_btn_name_prev", "omni_cc_is_open = yes custom_tooltip = { text = omni_cc_tt_pick_race var:omni_cc_race >= 1 }", "trigger_event = { id = omni_cc_ev.4 }"))
    blocks.append(sgui_block("omni_cc_btn_name_next", "omni_cc_is_open = yes custom_tooltip = { text = omni_cc_tt_pick_race var:omni_cc_race >= 1 }", "trigger_event = { id = omni_cc_ev.5 }"))

    # Gender
    blocks.append(sgui_block("omni_cc_btn_male", "omni_cc_is_open = yes", "if = { limit = { var:omni_cc_female = 1 } set_variable = { name = omni_cc_female value = 0 } set_variable = { name = omni_cc_name_idx value = 1 } trigger_event = { id = omni_cc_ev.1 } }"))
    blocks.append(sgui_block("omni_cc_btn_female", "omni_cc_is_open = yes", "if = { limit = { var:omni_cc_female = 0 } set_variable = { name = omni_cc_female value = 1 } set_variable = { name = omni_cc_beard value = 0 } set_variable = { name = omni_cc_name_idx value = 1 } trigger_event = { id = omni_cc_ev.1 } }"))

    # Age prev/next
    blocks.append(sgui_block("omni_cc_btn_age_prev", "omni_cc_is_open = yes var:omni_cc_age_idx > 1", "change_variable = { name = omni_cc_age_idx add = -1 } trigger_event = { id = omni_cc_ev.1 }"))
    blocks.append(sgui_block("omni_cc_btn_age_next", f"omni_cc_is_open = yes var:omni_cc_age_idx < {len(AGE_PRESETS)}", "change_variable = { name = omni_cc_age_idx add = 1 } trigger_event = { id = omni_cc_ev.1 }"))

    # Role
    blocks.append(sgui_block("omni_cc_btn_role_1", "omni_cc_is_open = yes omni_cc_can_replace_ruler = yes", "set_variable = { name = omni_cc_role value = 1 }"))
    blocks.append(sgui_block("omni_cc_btn_role_2", "omni_cc_is_open = yes omni_cc_can_be_coruler = yes", "set_variable = { name = omni_cc_role value = 2 }"))
    blocks.append(sgui_block("omni_cc_btn_role_3", "omni_cc_is_open = yes", "set_variable = { name = omni_cc_role value = 3 }"))

    # Family mode
    blocks.append(sgui_block("omni_cc_btn_fam_1", "omni_cc_is_open = yes exists = current_ruler current_ruler = { exists = family }", "set_variable = { name = omni_cc_family_mode value = 1 }"))
    blocks.append(sgui_block("omni_cc_btn_fam_2", "omni_cc_is_open = yes", "set_variable = { name = omni_cc_family_mode value = 2 }"))
    blocks.append(sgui_block("omni_cc_btn_fam_3", "omni_cc_is_open = yes", "set_variable = { name = omni_cc_family_mode value = 3 }"))

    # Old ruler mode
    blocks.append(sgui_block("omni_cc_btn_old_1", "omni_cc_is_open = yes var:omni_cc_role = 1", "set_variable = { name = omni_cc_old_ruler_mode value = 1 }"))
    blocks.append(sgui_block("omni_cc_btn_old_2", "omni_cc_is_open = yes var:omni_cc_role = 1", "set_variable = { name = omni_cc_old_ruler_mode value = 2 }"))

    # Stats +/-
    for stat in ("martial", "finesse", "charisma", "zeal"):
        blocks.append(sgui_block(
            f"omni_cc_stat_{stat}_dec",
            f"omni_cc_is_open = yes var:omni_cc_{stat} > 0",
            f"change_variable = {{ name = omni_cc_{stat} add = -1 }} trigger_event = {{ id = omni_cc_ev.13 }}",
        ))
        blocks.append(sgui_block(
            f"omni_cc_stat_{stat}_inc",
            f"omni_cc_is_open = yes var:omni_cc_{stat} < 15",
            f"change_variable = {{ name = omni_cc_{stat} add = 1 }} trigger_event = {{ id = omni_cc_ev.13 }}",
        ))

    # Stat presets
    presets = [
        ("balanced", 6, 6, 6, 6),
        ("warlord",  10, 5, 4, 5),
        ("steward",  4, 10, 6, 4),
        ("arcane",   4, 5, 5, 10),
        ("reset",    4, 4, 4, 4),
    ]
    for pname, m, f, c, z in presets:
        blocks.append(sgui_block(
            f"omni_cc_preset_{pname}",
            "omni_cc_is_open = yes",
            f"set_variable = {{ name = omni_cc_martial value = {m} }} set_variable = {{ name = omni_cc_finesse value = {f} }} set_variable = {{ name = omni_cc_charisma value = {c} }} set_variable = {{ name = omni_cc_zeal value = {z} }} trigger_event = {{ id = omni_cc_ev.13 }}",
        ))

    # Races (sets racial trait, unlocks its narrowed cultures, respawns with matching ethnicity & name pool)
    for idx, _tr, _cost, _lbl, *_ in RACES:
        blocks.append(sgui_block(
            f"omni_cc_race_{idx}",
            "omni_cc_is_open = yes",
            f"set_variable = {{ name = omni_cc_race value = {idx} }} set_variable = {{ name = omni_cc_culture_idx value = 1 }} set_variable = {{ name = omni_cc_name_idx value = 1 }} trigger_event = {{ id = omni_cc_ev.1 }}",
        ))

    # Narrowed per-race Culture buttons (only valid when that race is selected)
    for idx, *_ in RACES:
        for cidx, _ckey in enumerate(RACE_SUBCULTURES[idx], 1):
            blocks.append(sgui_block(
                f"omni_cc_cult_{idx}_{cidx}",
                f"omni_cc_is_open = yes var:omni_cc_race = {idx}",
                f"set_variable = {{ name = omni_cc_culture_idx value = {cidx} }} trigger_event = {{ id = omni_cc_ev.8 }}",
            ))

    # Religion buttons (0 = Country Default, 1..N = curated Omniluxia religions)
    blocks.append(sgui_block("omni_cc_rel_0", "omni_cc_is_open = yes", "set_variable = { name = omni_cc_religion value = 0 } set_variable = { name = omni_cc_convert_realm value = 0 } trigger_event = { id = omni_cc_ev.8 }"))
    for ridx, _rkey, _rlbl in RELIGIONS:
        blocks.append(sgui_block(
            f"omni_cc_rel_{ridx}",
            "omni_cc_is_open = yes",
            f"set_variable = {{ name = omni_cc_religion value = {ridx} }} trigger_event = {{ id = omni_cc_ev.8 }}",
        ))
    blocks.append(sgui_block(
        "omni_cc_btn_convert_realm",
        "omni_cc_is_open = yes custom_tooltip = { text = omni_cc_tt_needs_heroic omni_cc_heroic_traits_allowed = yes } var:omni_cc_role = 1 var:omni_cc_religion >= 1",
        "if = { limit = { var:omni_cc_convert_realm = 1 } set_variable = { name = omni_cc_convert_realm value = 0 } } else = { set_variable = { name = omni_cc_convert_realm value = 1 } }",
    ))

    # Spouse & Heir toggles
    blocks.append(sgui_block("omni_cc_btn_married", "omni_cc_is_open = yes", "if = { limit = { var:omni_cc_married = 1 } set_variable = { name = omni_cc_married value = 0 } } else = { set_variable = { name = omni_cc_married value = 1 } }"))
    blocks.append(sgui_block("omni_cc_btn_sons_dec", "omni_cc_is_open = yes var:omni_cc_sons > 0", "change_variable = { name = omni_cc_sons add = -1 }"))
    blocks.append(sgui_block("omni_cc_btn_sons_inc", "omni_cc_is_open = yes var:omni_cc_sons < 2", "change_variable = { name = omni_cc_sons add = 1 }"))
    blocks.append(sgui_block("omni_cc_btn_daughters_dec", "omni_cc_is_open = yes var:omni_cc_daughters > 0", "change_variable = { name = omni_cc_daughters add = -1 }"))
    blocks.append(sgui_block("omni_cc_btn_daughters_inc", "omni_cc_is_open = yes var:omni_cc_daughters < 2", "change_variable = { name = omni_cc_daughters add = 1 }"))

    # Starting Standing Bonuses (Wealth / Popularity / Prominence) + Companion / Nemesis
    blocks.append(sgui_block("omni_cc_btn_wealthy", "omni_cc_is_open = yes", "if = { limit = { var:omni_cc_wealthy = 1 } set_variable = { name = omni_cc_wealthy value = 0 } } else = { set_variable = { name = omni_cc_wealthy value = 1 } }"))
    blocks.append(sgui_block("omni_cc_btn_beloved", "omni_cc_is_open = yes", "if = { limit = { var:omni_cc_beloved = 1 } set_variable = { name = omni_cc_beloved value = 0 } } else = { set_variable = { name = omni_cc_beloved value = 1 } }"))
    blocks.append(sgui_block("omni_cc_btn_renowned", "omni_cc_is_open = yes", "if = { limit = { var:omni_cc_renowned = 1 } set_variable = { name = omni_cc_renowned value = 0 } } else = { set_variable = { name = omni_cc_renowned value = 1 } }"))
    blocks.append(sgui_block("omni_cc_btn_companion", "omni_cc_is_open = yes", "if = { limit = { var:omni_cc_companion = 1 } set_variable = { name = omni_cc_companion value = 0 } } else = { set_variable = { name = omni_cc_companion value = 1 } }"))
    blocks.append(sgui_block("omni_cc_btn_nemesis", "omni_cc_is_open = yes", "if = { limit = { var:omni_cc_nemesis = 1 } set_variable = { name = omni_cc_nemesis value = 0 } } else = { set_variable = { name = omni_cc_nemesis value = 1 } }"))

    # "Surprise Me!" full character randomizer (dispatched via omni_cc_ev.14)
    blocks.append(sgui_block("omni_cc_btn_surprise_me", "omni_cc_is_open = yes", "trigger_event = { id = omni_cc_ev.14 }"))

    # 12 One-Click Fantasy Archetype Templates (dispatched via omni_cc_ev.15)
    arch_names = ["warlord", "archmage", "diplomat", "shadow", "monarch", "builder", "cleric", "necromancer", "druid", "lycan", "illusionist", "crusader"]
    for aidx, aname in enumerate(arch_names, 1):
        blocks.append(sgui_block(f"omni_cc_arch_{aname}", "omni_cc_is_open = yes", f"set_variable = {{ name = omni_cc_arch_pick value = {aidx} }} trigger_event = {{ id = omni_cc_ev.15 }}"))

    # Traits (toggle on/off with slot cap, opposite, strict, heroic, and bloodline guards)
    slot_caps = {
        "personality": 3,
        "military": 1,
        "congenital": 2,
        "magic_tier": 1,
        "magic_school": 1,
        "supernatural": 1,
        "bloodline": 1,
    }
    for key, _lbl, _cost, cat, opps, gate in TRAITS:
        guards = ["omni_cc_is_open = yes"]
        if gate == "heroic":
            guards.append("custom_tooltip = { text = omni_cc_tt_needs_heroic OR = { has_variable = omni_cc_t_" + key + " omni_cc_heroic_traits_allowed = yes } }")
        elif gate == "no_strict":
            guards.append("custom_tooltip = { text = omni_cc_tt_no_strict_trait OR = { has_variable = omni_cc_t_" + key + " omni_cc_standard_traits_allowed = yes } }")
        elif gate == "bloodline":
            guards.append("custom_tooltip = { text = omni_cc_tt_no_strict_bloodline OR = { has_variable = omni_cc_t_" + key + " omni_cc_bloodlines_allowed = yes } }")
        if cat == "magic_school":
            guards.append("custom_tooltip = { text = omni_cc_tt_needs_magic_tier OR = { has_variable = omni_cc_t_" + key + " omni_cc_count_magic_tier >= 1 } }")
        cap = slot_caps[cat]

        if cap == 1:
            # Radio-toggle UX: clicking another option in a 1/1 category swaps cleanly in one click
            clear_others = " ".join(f"remove_variable = omni_cc_t_{k}" for k, _l, _c, tc, _o, _g in TRAITS if tc == cat and k != key)
            extra_off = ""
            extra_on = clear_others
            if cat == "magic_tier":
                extra_off = " ".join(f"remove_variable = omni_cc_t_{k}" for k, _l, _c, tc, _o, _g in TRAITS if tc == "magic_school")
                extra_off += " " + " ".join(f"remove_variable = omni_cc_sp_{sp}" for sp, *_ in SPELLS)
                # Switching to a different magic tier clears picked spells so tier limits stay valid
                extra_on += " " + " ".join(f"remove_variable = omni_cc_sp_{sp}" for sp, *_ in SPELLS)
            eff = (
                f"if = {{ limit = {{ has_variable = omni_cc_t_{key} }} remove_variable = omni_cc_t_{key} {extra_off} }} "
                f"else = {{ {extra_on} set_variable = {{ name = omni_cc_t_{key} value = 1 }} }} "
                f"trigger_event = {{ id = omni_cc_ev.7 }}"
            )
        else:
            guards.append(f"custom_tooltip = {{ text = omni_cc_tt_cap_{cat} OR = {{ has_variable = omni_cc_t_{key} omni_cc_count_{cat} < {cap} }} }}")
            for opp in opps:
                guards.append(f"NOT = {{ has_variable = omni_cc_t_{opp} }}")
            eff = (
                f"if = {{ limit = {{ has_variable = omni_cc_t_{key} }} remove_variable = omni_cc_t_{key} }} "
                f"else = {{ set_variable = {{ name = omni_cc_t_{key} value = 1 }} }} "
                f"trigger_event = {{ id = omni_cc_ev.7 }}"
            )
        blocks.append(sgui_block(f"omni_cc_trait_{key}", " ".join(guards), eff))

    # Equipment toggles (with gear slot cap + Strict/Heroic tier gates)
    for item_id, _lbl, _cost, tier in EQUIPMENT:
        g_guards = [
            "omni_cc_is_open = yes",
            "custom_tooltip = { text = omni_cc_tt_gear_disabled omni_cc_gear_enabled = yes }",
            f"custom_tooltip = {{ text = omni_cc_tt_cap_gear OR = {{ has_variable = omni_cc_g_{item_id} omni_cc_gear_is_unlimited = yes omni_cc_gear_slots_remaining >= 1 }} }}",
        ]
        if tier == "uncommon":
            g_guards.append(f"custom_tooltip = {{ text = omni_cc_tt_uncommon_gear OR = {{ has_variable = omni_cc_g_{item_id} omni_cc_uncommon_gear_allowed = yes }} }}")
        elif tier == "rare":
            g_guards.append(f"custom_tooltip = {{ text = omni_cc_tt_rare_gear OR = {{ has_variable = omni_cc_g_{item_id} omni_cc_rare_gear_allowed = yes }} }}")
        g_eff = (
            f"if = {{ limit = {{ has_variable = omni_cc_g_{item_id} }} remove_variable = omni_cc_g_{item_id} }} "
            f"else = {{ set_variable = {{ name = omni_cc_g_{item_id} value = 1 }} }}"
        )
        blocks.append(sgui_block(f"omni_cc_gear_{item_id}", " ".join(g_guards), g_eff))

    # Starting Spell Picks toggles
    for sp_id, _lbl, min_tier in SPELLS:
        sp_guards = [
            "omni_cc_is_open = yes",
            f"custom_tooltip = {{ text = omni_cc_tt_needs_magic_tier OR = {{ has_variable = omni_cc_sp_{sp_id} omni_cc_count_magic_tier >= 1 }} }}",
            f"custom_tooltip = {{ text = omni_cc_tt_spell_pts OR = {{ has_variable = omni_cc_sp_{sp_id} omni_cc_is_unlimited = yes omni_cc_spell_points_remaining >= 1 }} }}",
        ]
        if min_tier in (2, 3):
            sp_guards.append(f"custom_tooltip = {{ text = omni_cc_tt_needs_archmage OR = {{ has_variable = omni_cc_sp_{sp_id} has_variable = omni_cc_t_archmage_trait has_variable = omni_cc_t_grand_archmage_trait }} }}")
        elif min_tier == 4:
            sp_guards.append(f"custom_tooltip = {{ text = omni_cc_tt_needs_grand_archmage OR = {{ has_variable = omni_cc_sp_{sp_id} has_variable = omni_cc_t_grand_archmage_trait }} }}")
        sp_eff = (
            f"if = {{ limit = {{ has_variable = omni_cc_sp_{sp_id} }} remove_variable = omni_cc_sp_{sp_id} }} "
            f"else = {{ set_variable = {{ name = omni_cc_sp_{sp_id} value = 1 }} }}"
        )
        blocks.append(sgui_block(f"omni_cc_spell_{sp_id}", " ".join(sp_guards), sp_eff))

    # Nicknames
    blocks.append(sgui_block("omni_cc_nick_clear", "omni_cc_is_open = yes var:omni_cc_nickname > 0", "set_variable = { name = omni_cc_nickname value = 0 } trigger_event = { id = omni_cc_ev.1 }"))
    for idx, _nick, _lbl in NICKNAMES:
        blocks.append(sgui_block(
            f"omni_cc_nick_{idx}",
            "omni_cc_is_open = yes",
            f"set_variable = {{ name = omni_cc_nickname value = {idx} }} trigger_event = {{ id = omni_cc_ev.10 }}",
        ))

    # Appearance cycles (0 = Natural, 1..N = presets)
    app_cats = [
        ("skin", len(SKIN_PRESETS), False),
        ("hair_color", len(HAIR_COLOR_PRESETS), False),
        ("eye_color", len(EYE_COLOR_PRESETS), False),
        ("hairstyle", len(HAIRSTYLE_PRESETS), False),
        ("beard", len(BEARD_PRESETS), True),
        ("clothes", len(CLOTHES_PRESETS), False),
        ("cloak", len(CLOAK_PRESETS), False),
    ]
    for cname, n, male_only in app_cats:
        mguard = " var:omni_cc_female = 0" if male_only else ""
        blocks.append(sgui_block(
            f"omni_cc_app_{cname}_prev",
            f"omni_cc_is_open = yes{mguard}",
            f"if = {{ limit = {{ var:omni_cc_{cname} <= 0 }} set_variable = {{ name = omni_cc_{cname} value = {n} }} }} else = {{ change_variable = {{ name = omni_cc_{cname} add = -1 }} }} trigger_event = {{ id = omni_cc_ev.9 }}",
        ))
        blocks.append(sgui_block(
            f"omni_cc_app_{cname}_next",
            f"omni_cc_is_open = yes{mguard}",
            f"if = {{ limit = {{ var:omni_cc_{cname} >= {n} }} set_variable = {{ name = omni_cc_{cname} value = 0 }} }} else = {{ change_variable = {{ name = omni_cc_{cname} add = 1 }} }} trigger_event = {{ id = omni_cc_ev.9 }}",
        ))
    blocks.append(sgui_block(
        "omni_cc_app_bald_toggle",
        "omni_cc_is_open = yes",
        "if = { limit = { var:omni_cc_bald = 1 } set_variable = { name = omni_cc_bald value = 0 } } else = { set_variable = { name = omni_cc_bald value = 1 } } trigger_event = { id = omni_cc_ev.9 }",
    ))
    blocks.append(sgui_block(
        "omni_cc_app_reset",
        "omni_cc_is_open = yes",
        "set_variable = { name = omni_cc_skin value = 0 } set_variable = { name = omni_cc_hair_color value = 0 } set_variable = { name = omni_cc_eye_color value = 0 } set_variable = { name = omni_cc_hairstyle value = 0 } set_variable = { name = omni_cc_beard value = 0 } set_variable = { name = omni_cc_clothes value = 0 } set_variable = { name = omni_cc_cloak value = 0 } set_variable = { name = omni_cc_bald value = 0 } trigger_event = { id = omni_cc_ev.9 }",
    ))

    return "\n\n".join(blocks) + "\n"

def build_names_effects() -> str:
    lines = [
        "# Generated by tools/build_char_creator_gui.py - do not edit by hand.",
        "# Per-race authentic male & female name pools extracted from common/cultures/*.txt.",
        "# Strictly topologically ordered + flat independent if blocks.",
        "",
    ]

    # Per-race apply & roll helpers FIRST (zero forward references!)
    for idx, *_ in RACES:
        males, females = RACE_NAMES[idx]
        for gcode, nlist in (("m", males), ("f", females)):
            lines.append(f"omni_cc_apply_rn_{idx}_{gcode} = {{")
            lines.append("\tvar:omni_cc_draft = {")
            for k in range(1, len(nlist) + 1):
                lines.append(f'\t\tif = {{ limit = {{ root.var:omni_cc_name_idx = {k} }} set_firstname = "omni_cc_rn_{idx}_{gcode}_{k}" }}')
            lines.append("\t}")
            lines.append("}")
            lines.append(f"omni_cc_roll_rn_{idx}_{gcode} = {{")
            lines.append("\trandom_list = {")
            for k in range(1, len(nlist) + 1):
                lines.append(f"\t\t1 = {{ set_variable = {{ name = omni_cc_name_idx value = {k} }} }}")
            lines.append("\t}")
            lines.append("}")
    lines.append("")

    lines += [
        "omni_cc_apply_current_name = {",
        "\tif = {",
        "\t\tlimit = { var:omni_cc_female = 1 }",
    ]
    for idx, *_ in RACES:
        lines.append(f"\t\tif = {{ limit = {{ var:omni_cc_race = {idx} }} omni_cc_apply_rn_{idx}_f = yes }}")
    lines += [
        "\t}",
        "\telse = {",
    ]
    for idx, *_ in RACES:
        lines.append(f"\t\tif = {{ limit = {{ var:omni_cc_race = {idx} }} omni_cc_apply_rn_{idx}_m = yes }}")
    lines += ["\t}", "}", ""]

    # Sequential Prev / Next (flat if blocks)
    lines += ["omni_cc_name_prev = {", "\tchange_variable = { name = omni_cc_name_idx add = -1 }", "\tif = { limit = { var:omni_cc_name_idx < 1 }"]
    lines.append("\t\tif = { limit = { var:omni_cc_female = 1 }")
    for idx, *_ in RACES:
        n = len(RACE_NAMES[idx][1])
        lines.append(f"\t\t\tif = {{ limit = {{ var:omni_cc_race = {idx} }} set_variable = {{ name = omni_cc_name_idx value = {n} }} }}")
    lines.append("\t\t} else = {")
    for idx, *_ in RACES:
        n = len(RACE_NAMES[idx][0])
        lines.append(f"\t\t\tif = {{ limit = {{ var:omni_cc_race = {idx} }} set_variable = {{ name = omni_cc_name_idx value = {n} }} }}")
    lines += ["\t\t}", "\t}", "\ttrigger_event = { id = omni_cc_ev.2 }", "}", ""]

    lines += ["omni_cc_name_next = {", "\tchange_variable = { name = omni_cc_name_idx add = 1 }", "\tif = { limit = { var:omni_cc_female = 1 }"]
    for idx, *_ in RACES:
        n = len(RACE_NAMES[idx][1])
        lines.append(f"\t\tif = {{ limit = {{ var:omni_cc_race = {idx} var:omni_cc_name_idx > {n} }} set_variable = {{ name = omni_cc_name_idx value = 1 }} }}")
    lines.append("\t} else = {")
    for idx, *_ in RACES:
        n = len(RACE_NAMES[idx][0])
        lines.append(f"\t\tif = {{ limit = {{ var:omni_cc_race = {idx} var:omni_cc_name_idx > {n} }} set_variable = {{ name = omni_cc_name_idx value = 1 }} }}")
    lines += ["\t}", "\ttrigger_event = { id = omni_cc_ev.2 }", "}", ""]

    # Random Roll Name (flat if blocks)
    lines += ["omni_cc_roll_name = {", "\tif = { limit = { var:omni_cc_female = 1 }"]
    for idx, *_ in RACES:
        lines.append(f"\t\tif = {{ limit = {{ var:omni_cc_race = {idx} }} omni_cc_roll_rn_{idx}_f = yes }}")
    lines.append("\t} else = {")
    for idx, *_ in RACES:
        lines.append(f"\t\tif = {{ limit = {{ var:omni_cc_race = {idx} }} omni_cc_roll_rn_{idx}_m = yes }}")
    lines += ["\t}", "\ttrigger_event = { id = omni_cc_ev.2 }", "}", ""]

    return "\n".join(lines)