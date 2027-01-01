#!/usr/bin/env python3
"""
Omniluxia Character Creator ("Ruler Designer") Generator
========================================================
Single source of truth that generates:
  1. gui/omni_char_creator.gui
  2. common/scripted_guis/omni_char_creator.txt
  3. common/script_values/omni_char_creator_values.txt
  4. common/scripted_effects/omni_char_creator_sync_generated.txt
  5. gfx/portraits/portrait_modifiers/zz_omni_char_creator.txt
  6. localization/english/omni_char_creator_l_english.yml

Run from the Omniluxia mod root:
  python tools/build_char_creator_gui.py
"""

from pathlib import Path
import glob
import re
from char_creator_shared import (HOUSEHOLD_TOOLTIPS, BACKGROUNDS, background_effect, background_tooltip,
                                 CHARACTER_TEMPLATES, build_template_scripts, template_tooltip,
                                 build_randomizer_scripts, RANDOMIZE_TOOLTIP, title_case_label)

ROOT = Path(__file__).resolve().parent.parent
MAX_NAMES_PER_RACE = 70

# ---------------------------------------------------------------------------
# MODIFIER PARSER & TOOLTIP FORMATTER (reads live values from Omniluxia files)
# ---------------------------------------------------------------------------

FLAT_MODS = {
    "martial", "finesse", "charisma", "zeal", "health", "character_loyalty",
    "general_loyalty", "admiral_loyalty", "governor_loyalty", "loyalty_to_ruler",
    "diplomatic_reputation", "country_civilization_value", "monthly_character_popularity",
    "monthly_character_prominence", "monthly_character_fame", "monthly_character_corruption",
    "monthly_corruption", "ruler_popularity_gain", "monthly_tyranny", "monthly_legitimacy",
    "diplomatic_relations", "fort_level", "agressive_expansion_monthly_change",
    "max_friends", "max_rivals", "combat_prowess", "personal_combat_skill",
}
NEGATIVE_IS_GOOD = {
    "war_score_cost", "army_maintenance_cost", "navy_maintenance_cost",
    "fabricate_claim_cost_modifier", "monthly_corruption", "monthly_character_corruption",
    "monthly_tyranny", "build_cost", "land_unit_attrition", "naval_unit_attrition",
    "hostile_attrition", "civil_war_threshold", "heavy_infantry_cost", "light_infantry_cost",
    "archers_cost", "cavalry_cost", "agressive_expansion_impact",
}
SKIP_MODS = {
    "type", "congenital", "opposites", "support", "index", "color",
    "great_work_tribals_workrate_character_modifier",
    "great_work_freemen_workrate_character_modifier",
    "great_work_slaves_workrate_character_modifier",
    "great_work_citizens_workrate_character_modifier",
    "great_work_nobles_workrate_character_modifier",
}

def _extract_block(text: str, key: str) -> str:
    m = re.search(rf"^\s*{re.escape(key)}\s*=\s*\{{", text, re.M)
    if not m:
        return ""
    rest = text[m.end():]
    first_nl = rest.find("\n")
    first_line = rest if first_nl == -1 else rest[:first_nl]
    # Handle single-line blocks like: item_sword_modifier = { martial = 2 ... }
    if 1 + first_line.count("{") - first_line.count("}") <= 0:
        inner = first_line[: first_line.rfind("}")]
        return "\n".join(re.findall(r"[a-zA-Z0-9_]+\s*=\s*-?\d+(?:\.\d+)?", inner))
    depth = 1
    out = []
    for line in rest.splitlines():
        depth += line.count("{") - line.count("}")
        if depth <= 0:
            break
        out.append(line)
    return "\n".join(out)

def _format_mod_line(k: str, v_str: str, prefix: str = "") -> str | None:
    if k in SKIP_MODS:
        return None
    try:
        v = float(v_str)
    except ValueError:
        return None
    if v == 0:
        return None
    label = k.replace("_modifier", "").replace("_", " ").title()
    if prefix:
        label = f"{prefix}: {label}"
    is_pct = (k not in FLAT_MODS) and (abs(v) <= 2.5) and ("." in v_str or k.endswith("_modifier") or k.endswith("_offensive") or k.endswith("_defensive") or k.endswith("_discipline") or k.endswith("_cost") or k == "fertility")
    if is_pct:
        pct = v * 100.0
        val_txt = f"{pct:+.0f}%" if abs(pct - round(pct)) < 0.05 else f"{pct:+.1f}%"
    else:
        val_txt = f"{v:+.0f}" if abs(v - round(v)) < 0.001 else f"{v:+.2f}".rstrip("0").rstrip(".")
    good = (v < 0) if k in NEGATIVE_IS_GOOD else (v > 0)
    col = "G" if good else "R"
    return f"#{col} {val_txt}#! {label}"

def _parse_modifiers_from_block(block: str) -> list[str]:
    lines_out: list[str] = []
    section = ""
    depth = 0
    for raw in block.splitlines():
        line = re.sub(r"#.*", "", raw).strip()
        if not line:
            continue
        sec_m = re.match(r"^(country|unit|province|modifier)\s*=\s*\{", line)
        if sec_m and depth == 0:
            s = sec_m.group(1)
            section = "" if s == "modifier" else s.title()
            depth += line.count("{") - line.count("}")
            if depth <= 0:
                section = ""
            continue
        if "{" in line or "}" in line:
            # skip non-modifier nested blocks like opposites = { ... }
            kv_inline = re.findall(r"([a-zA-Z0-9_]+)\s*=\s*(-?\d+(?:\.\d+)?)", line)
            if section in ("Country", "Unit", "Province", "") and not line.startswith("opposites") and not line.startswith("color"):
                for k, v in kv_inline:
                    fmt = _format_mod_line(k, v, section)
                    if fmt:
                        lines_out.append(fmt)
            depth += line.count("{") - line.count("}")
            if depth <= 0:
                depth = 0
                section = ""
            continue
        kv = re.match(r"^([a-zA-Z0-9_]+)\s*=\s*(-?\d+(?:\.\d+)?)$", line)
        if kv:
            fmt = _format_mod_line(kv.group(1), kv.group(2), section)
            if fmt:
                lines_out.append(fmt)
    return lines_out[:8]

def build_modifier_caches() -> tuple[dict[str, list[str]], dict[str, list[str]], dict[str, list[str]]]:
    trait_text = "\n".join(Path(p).read_text(encoding="utf-8-sig", errors="ignore") for p in sorted(glob.glob(str(ROOT / "common/traits/*.txt"))))
    rel_text = "\n".join(Path(p).read_text(encoding="utf-8-sig", errors="ignore") for p in sorted(glob.glob(str(ROOT / "common/religions/*.txt"))))
    mod_text = "\n".join(Path(p).read_text(encoding="utf-8-sig", errors="ignore") for p in sorted(glob.glob(str(ROOT / "common/modifiers/*.txt"))))
    return trait_text, rel_text, mod_text

_TRAIT_TEXT, _REL_TEXT, _MOD_TEXT = build_modifier_caches()

def get_trait_mods(trait_key: str) -> list[str]:
    return _parse_modifiers_from_block(_extract_block(_TRAIT_TEXT, trait_key))

def get_religion_mods(rel_key: str) -> list[str]:
    blk = _extract_block(_REL_TEXT, rel_key)
    mod_blk = _extract_block(blk, "modifier")
    return _parse_modifiers_from_block(mod_blk)

def get_item_mods(item_id: str) -> list[str]:
    for suffix in ("_modifier", "_personal", "_army"):
        blk = _extract_block(_MOD_TEXT, f"{item_id}{suffix}")
        if blk:
            mods = _parse_modifiers_from_block(blk)
            if mods:
                return mods
    return []

# ---------------------------------------------------------------------------
# 1. DATA DEFINITIONS
# ---------------------------------------------------------------------------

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

RACES = [
    # (idx, trait_key, cost, label, culture_file, culture_group)
    (1,  "human_trait",           0,  "Human",        "00_gloiratus_werhen.txt",        "werhenlander"),
    (2,  "high_elf_trait",       50,  "High Elf",     "00_gloiratus_high_elves.txt",    "high_elves"),
    (3,  "forest_elf_trait",     35,  "Forest Elf",   "00_gloiratus_forest_elves.txt",  "forest_elves"),
    (4,  "half_elf_trait",       10,  "Half-Elf",     "00_gloiratus_high_half_elves.txt","high_half_elves"),
    (5,  "sea_elf_trait",        45,  "Sea Elf",      "00_gloiratus_sea_elves.txt",     "sea_elves"),
    (6,  "drow_trait",           15,  "Drow",         "00_gloiratus_drow.txt",          "drow"),
    (7,  "copper_dwarf_trait",   35,  "Copper Dwarf", "00_gloiratus_commondwarves.txt", "common_dwarves"),
    (8,  "gold_dwarf_trait",     30,  "Gold Dwarf",   "00_gloiratus_dwarven.txt",       "gold_dwarves"),
    (9,  "silver_dwarf_trait",   30,  "Silver Dwarf", "00_gloiratus_silverdwarven.txt", "silver_dwarves"),
    (10, "orc_trait",            65,  "Orc",          "00_gloiratus_orcish.txt",        "orcish"),
    (11, "goblin_trait",          0,  "Goblin",       "00_gloiratus_goblin.txt",        "goblin"),
    (12, "hobgoblin_trait",      15,  "Hobgoblin",    "00_gloiratus_hobgoblin.txt",     "hobgoblin"),
    (13, "halfling_trait",        0,  "Halfling",     "00_gloiratus_halfling.txt",      "halfling"),
    (14, "gnome_trait",          25,  "Gnome",        "00_gloiratus_gnome.txt",         "gnome"),
    (15, "deep_gnome_trait",     20,  "Deep Gnome",   "00_gloiratus_deep_gnome.txt",    "deep_gnome"),
    (16, "snakefolk_trait",       0,  "Snakefolk",    "00_gloiratus_snakefolk.txt",     "snakefolk"),
    (17, "ulvenar_trait",        30,  "Ulvenar",      "00_new_world_races.txt",         "ulvenar"),
    (18, "mycelar_trait",        20,  "Mycelar",      "00_new_world_races.txt",         "mycelar"),
    (19, "saurthi_trait",        15,  "Saurthi",      "00_new_world_races.txt",         "saurthi"),
    (20, "tenmari_trait",        15,  "Tenmari",      "00_new_world_races.txt",         "tenmari"),
]

def load_race_names() -> dict[int, tuple[list[str], list[str]]]:
    """Extract actual male_names and female_names from common/cultures/*.txt for each race."""
    result: dict[int, tuple[list[str], list[str]]] = {}
    for idx, _tr, _cost, _lbl, cfile, cgroup in RACES:
        text = (ROOT / "common/cultures" / cfile).read_text(encoding="utf-8-sig", errors="ignore")
        m = re.search(rf"^{re.escape(cgroup)}\s*=\s*\{{", text, re.M)
        if not m:
            raise RuntimeError(f"Culture group {cgroup} not found in {cfile}")
        # Slice until next top-level block
        nxt = re.search(r"^[a-zA-Z0-9_]+\s*=\s*\{", text[m.end():], re.M)
        chunk = text[m.end(): m.end() + nxt.start()] if nxt else text[m.end():]
        mn = re.search(r"male_names\s*=\s*\{([^}]*)\}", chunk)
        fn = re.search(r"female_names\s*=\s*\{([^}]*)\}", chunk)
        def clean_list(match) -> list[str]:
            if not match:
                return []
            # Strip comments and quotes, deduplicate preserving order
            raw = re.sub(r"#.*", "", match.group(1))
            tokens = re.findall(r'"([^"]+)"|([^\s]+)', raw)
            seen, out = set(), []
            for q, bare in tokens:
                name = (q or bare).strip()
                if name and name not in seen:
                    seen.add(name)
                    out.append(name)
                    if len(out) >= MAX_NAMES_PER_RACE:
                        break
            return out
        males = clean_list(mn)
        females = clean_list(fn)
        if not males or not females:
            raise RuntimeError(f"Empty name list for {cgroup} in {cfile}: M={len(males)} F={len(females)}")
        result[idx] = (males, females)
    return result

RACE_NAMES = load_race_names()

def load_race_subcultures() -> dict[int, list[str]]:
    """Extract real sub-cultures (up to 8 per race) from common/cultures/*.txt."""
    out: dict[int, list[str]] = {}
    for idx, _tr, _cost, _lbl, cfile, cgroup in RACES:
        text = (ROOT / "common/cultures" / cfile).read_text(encoding="utf-8-sig", errors="ignore")
        m = re.search(rf"^{re.escape(cgroup)}\s*=\s*\{{", text, re.M)
        nxt = re.search(r"^[a-zA-Z0-9_]+\s*=\s*\{", text[m.end():], re.M)
        chunk = text[m.end(): m.end() + nxt.start()] if nxt else text[m.end():]
        cm = re.search(r"\bculture\s*=\s*\{", chunk)
        subs: list[str] = []
        if cm:
            depth = 1
            for line in chunk[cm.end():].splitlines():
                if depth == 1:
                    sm = re.match(r"^\s*([a-zA-Z0-9_]+)\s*=\s*\{", line)
                    if sm:
                        subs.append(sm.group(1))
                        if len(subs) >= 8:
                            break
                depth += line.count("{") - line.count("}")
                if depth <= 0:
                    break
        if not subs:
            raise RuntimeError(f"No sub-cultures found for {cgroup} in {cfile}")
        out[idx] = subs
    return out

RACE_SUBCULTURES = load_race_subcultures()

# Curated major Omniluxia religions (verified from common/religions/*.txt)
# 0 = Country Religion (Default)
RELIGIONS = [
    (1,  "light_religion",            "Light Religion"),
    (2,  "helluvian",                 "Helluvian"),
    (3,  "werhenic_pantheon",         "Werhenic"),
    (4,  "artheous_pantheon",         "Artheous Pantheon"),
    (5,  "mother_earth_pantheon",     "Mother Earth"),
    (6,  "father_protector_pantheon", "Father Protector"),
    (7,  "great_wolf_pantheon",       "Great Wolf"),
    (8,  "orcish_ancestral_faith",    "Orcish Ancestral"),
    (9,  "the_old_father_stone",      "Old Father Stone"),
    (10, "the_old_father_gold",       "Old Father Gold"),
    (11, "the_old_father_silver",     "Old Father Silver"),
    (12, "soul_cult",                 "Soul Cult"),
    (13, "blood_tainted_pantheon",    "Blood-Tainted"),
    (14, "dragkhan_pantheon",         "Dragkhan"),
    (15, "celtican_pantheon",         "Celtican"),
    (16, "shamanist_beliefs",         "Shamanist"),
    (17, "ancestral_beliefs",         "Ancestral Beliefs"),
    (18, "fallen_star_pantheon",      "Fallen Star"),
    (19, "northlander_pantheon",      "Northlander"),
    (20, "zerywan_pantheon",          "Zerywan"),
]

# Traits: (key, label, cost, category, opposites, gate)
# category: personality (max 3), military (max 1), congenital (max 2),
#           magic_tier (max 1), magic_school (max 1, req magic_tier),
#           supernatural (max 1), bloodline (max 1)
# gate: None | "no_strict" | "heroic" | "bloodline"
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

# Curated Nicknames: (idx, loc_key, display_text)
# Existing vanilla/Omniluxia keys + custom Omniluxia CC epithets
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

# Appearance Presets (0 = Natural/Default)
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

# Verified templates from common/genes/00_genes.txt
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

MALE_NAMES = [
    "Alaric", "Aurelian", "Baelor", "Caelum", "Cassian", "Darian",
    "Edrick", "Faelan", "Garrick", "Hadrian", "Ivor", "Kaelen",
    "Leander", "Lucian", "Malakor", "Nikolai", "Orin", "Ronan",
    "Soren", "Theron", "Torin", "Valen", "Varian", "Zephyr",
]

FEMALE_NAMES = [
    "Aeliana", "Aurelia", "Brielle", "Caelia", "Cassandra", "Delphine",
    "Elara", "Freya", "Gwendolyn", "Helena", "Isolde", "Kaelith",
    "Lyra", "Mirella", "Nadia", "Octavia", "Rowena", "Selene",
    "Seraphina", "Sylvara", "Thalia", "Valeria", "Vespera", "Ysolde",
]

# Starting Equipment Catalog (verified item_IDs from choo_items_effects.txt)
# (item_id, label, cost, tier)  tier: "common" | "uncommon" | "rare"
EQUIPMENT = [
    # Common Arms & Armor (8)
    ("item_sword",                  "Sword",                40, "common"),
    ("item_axe",                    "Battle Axe",           40, "common"),
    ("item_spear",                  "Spear",                45, "common"),
    ("item_bow",                    "Bow",                  25, "common"),
    ("item_elven_bow",              "Elven Bow",            45, "common"),
    ("item_chainmail",              "Chainmail",            30, "common"),
    ("item_chainmail_coif",         "Chainmail Coif",       25, "common"),
    ("item_shield",                 "Shield",               35, "common"),
    # Uncommon Gear & Regalia (8) - Disabled in Strict MP
    ("item_plate_armour",           "Plate Armor",          65, "uncommon"),
    ("item_grand_helmet",           "Grand Helmet",         55, "uncommon"),
    ("item_masterwork_sword",       "Masterwork Sword",     95, "uncommon"),
    ("item_masterwork_great_sword", "Masterwork Greatsword",110, "uncommon"),
    ("item_masterwork_bow",         "Masterwork Bow",       80, "uncommon"),
    ("item_crown",                  "Royal Crown",          75, "uncommon"),
    ("item_royal_banner",           "Royal Banner",         65, "uncommon"),
    ("item_ring_of_confidence",     "Ring of Confidence",   80, "uncommon"),
    # Rare & Pre-Cataclysm (8) - Requires Heroic or Unlimited Gear
    ("item_masterwork_armour",      "Masterwork Armor",    120, "rare"),
    ("item_masterwork_helmet",      "Masterwork Helmet",   110, "rare"),
    ("item_pre_catalysm_sword",     "Pre-Cataclysm Sword", 160, "rare"),
    ("item_pre_catalysm_armour",    "Pre-Cataclysm Armor", 150, "rare"),
    ("item_angelic_spear",          "Angelic Spear",       160, "rare"),
    ("item_groms_warhammer",        "Grom's Warhammer",    190, "rare"),
    ("item_conquerors_banner",      "Conqueror's Banner",  145, "rare"),
    ("item_dark_arts_scripture",    "Dark Arts Scripture", 135, "rare"),
]

# Starting Spells (verified spell IDs from OMNI_starting_spells_generated.txt)
# (spell_id, label, min_tier)  min_tier: 1=Mage+, 2=Archmage+, 3=Archmage+, 4=Grand Archmage
SPELLS = [
    # Tier I (Mage, Archmage, Grand Archmage)
    ("fireball",                    "Fireball (I)",          1),
    ("light_shields",               "Light Shields (I)",     1),
    ("sword_of_zanis",              "Sword of Zanis (I)",    1),
    ("restoration",                 "Restoration (I)",       1),
    ("arcane_aegis",                "Arcane Aegis (I)",      1),
    ("plant_growth",                "Plant Growth (I)",      1),
    ("summon_warborn",              "Summon Warborn (I)",    1),
    ("fear_hex",                    "Fear Hex (I)",          1),
    # Tier II (Archmage, Grand Archmage)
    ("battle_hymn",                 "Battle Hymn (II)",      2),
    ("blessing",                    "Blessing (II)",         2),
    ("illusion_walls",              "Illusion Walls (II)",   2),
    ("earthen_armor",               "Earthen Armor (II)",    2),
    ("breaching_tremor",            "Breaching Tremor (II)", 2),
    ("hammer_of_melodias",          "Hammer of Melodias (II)",2),
    ("soul_armor",                  "Soul Armor (II)",       2),
    ("death_ray",                   "Death Ray (II)",        2),
    # Tier III (Archmage, Grand Archmage)
    ("chain_lightning",             "Chain Lightning (III)", 3),
    ("blessing_of_war",             "Blessing of War (III)", 3),
    ("meteor_strike",               "Meteor Strike (III)",   3),
    ("glacial_tomb",                "Glacial Tomb (III)",    3),
    # Tier IV Capstones (Grand Archmage only)
    ("gravity_well",                "Gravity Well (IV)",     4),
    ("word_of_annihilation",        "Word of Annihilation (IV)", 4),
    ("summon_dragon",               "Summon Dragon (IV)",    4),
    ("summon_elemental_colossus",   "Elemental Colossus (IV)",4),
]

# ---------------------------------------------------------------------------
# 2. GENERATE common/script_values/omni_char_creator_values.txt
# ---------------------------------------------------------------------------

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

# ---------------------------------------------------------------------------
# 3. GENERATE common/scripted_effects/omni_char_creator_sync_generated.txt
# ---------------------------------------------------------------------------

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
    lines.append("\t\tif = { limit = { root = { has_variable = omni_cc_bald var:omni_cc_bald = 1 } } set_variable = { name = bald value = yes } }")
    lines.append("\t\telse = { remove_variable = bald }")
    lines.append("\t}")
    lines.append("}")
    lines.append("")

    # Legacy event dispatcher retained for existing references; use the shared full roll.
    lines += [
        "omni_cc_surprise_me_effect = {",
        "\tif = { limit = { is_ai = no omni_cc_is_open = yes } omni_cc_randomize_character = yes }",
        "}", "",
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

# ---------------------------------------------------------------------------
# 4. GENERATE gfx/portraits/portrait_modifiers/zz_omni_char_creator.txt
# ---------------------------------------------------------------------------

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

# ---------------------------------------------------------------------------
# 5. GENERATE common/scripted_guis/omni_char_creator.txt
# ---------------------------------------------------------------------------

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
    blocks.append(build_template_scripts(TRAITS, sgui_block)['buttons'])
    blocks.append(build_randomizer_scripts(TRAITS, RACES, RACE_SUBCULTURES, RELIGIONS,
                  AGE_PRESETS, NICKNAMES, sgui_block, EQUIPMENT, SPELLS, fantasy=True)['buttons'])
    for key, name, stats, trait in BACKGROUNDS:
        blocks.append(sgui_block('omni_cc_background_' + key, 'omni_cc_is_open = yes',
            background_effect(stats, trait, [t[0] for t in TRAITS if t[3] == 'personality'])))

    # Core actions (ZERO inline scripted effect calls — all dispatched via instant hidden events!)
    blocks.append(sgui_block("omni_cc_ach_disabled_indicator", "always = yes", "", is_shown="omni_cc_rules_disable_achievements = yes"))
    blocks.append(sgui_block("omni_cc_btn_cancel", "omni_cc_is_open = yes", "trigger_event = { id = omni_cc_ev.11 }"))
    blocks.append(sgui_block("omni_cc_btn_reset", "omni_cc_is_open = yes", "trigger_event = { id = omni_cc_ev.12 }"))
    blocks.append(sgui_block(
        "omni_cc_btn_finalize",
        "omni_cc_is_open = yes OR = { NOT = { has_variable = omni_cc_courtier_mode } treasury >= 50 } OR = { NOT = { var:omni_cc_role = 2 } omni_cc_can_be_coruler = yes } custom_tooltip = { text = omni_cc_tt_pick_race var:omni_cc_race >= 1 } custom_tooltip = { text = omni_cc_tt_over_budget OR = { omni_cc_is_unlimited = yes omni_cc_points_remaining >= 0 } } custom_tooltip = { text = omni_cc_tt_over_gear_budget omni_cc_gear_budget_valid = yes } custom_tooltip = { text = omni_cc_tt_over_spell_budget omni_cc_spell_budget_valid = yes }",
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

# ---------------------------------------------------------------------------
# 6. GENERATE gui/omni_char_creator.gui
# ---------------------------------------------------------------------------

BTN_STYLE = (
    'texture = "gfx/interface/omniluxia/arena/ui_button.dds" '
    'spriteType = Corneredtiled spriteborder = { 6 6 } '
    'gfxtype = framedbuttongfx framesize = { 200 200 } '
    'upframe = 1 overframe = 2 downframe = 3 disableframe = 4'
)
SEL_ICON = (
    'icon = { size = { 100% 100% } '
    'texture = "gfx/interface/omniluxia/arena/ui_selected.dds" '
    'spriteType = Corneredtiled spriteborder = { 8 8 } alwaystransparent = yes'
)

def gui_sgui_button(x, y, w, h, sgui, text_key, selected_expr=None, tooltip_key=None, fontsize=14, gold=False) -> str:
    if sgui.startswith('omni_cc_btn_fam_'):
        tooltip_key = 'omni_cc_fam_' + sgui[-1] + '_tt'
    elif sgui.startswith('omni_cc_btn_sons_'):
        tooltip_key = 'omni_cc_sons_tt'
    elif sgui.startswith('omni_cc_btn_daughters_'):
        tooltip_key = 'omni_cc_daughters_tt'
    fc = "{ 0.96 0.79 0.42 1 }" if gold else "{ 0.95 0.91 0.82 1 }"
    tt = f' tooltip = "{tooltip_key}"' if tooltip_key else ""
    sel = f'\n\t\t\t\t{SEL_ICON} visible = "{selected_expr}" }}' if selected_expr else ""
    return (
        f'\t\t\tbutton = {{\n'
        f'\t\t\t\tposition = {{ {x} {y} }} size = {{ {w} {h} }}\n'
        f'\t\t\t\t{BTN_STYLE}\n'
        f'\t\t\t\tdatacontext = "[GetScriptedGui(\'{sgui}\')]"\n'
        f'\t\t\t\tenabled = "[ScriptedGui.IsValid( GuiScope.SetRoot( Player.MakeScope ).End )]"\n'
        f'\t\t\t\tclicksound = "event:/SFX/UI/Generic/2.0/sfx_ui_button_primary"\n'
        f'\t\t\t\tonclick = "[ScriptedGui.Execute( GuiScope.SetRoot( Player.MakeScope ).End )]"{tt}\n'
        f'\t\t\t\ttextbox = {{ position = {{ 4 0 }} size = {{ {w - 8} {h} }} using = BaseFontM fontsize = {fontsize} fontsize_min = 10 fontcolor = {fc} align = center|vcenter elide = right text = "{text_key}" alwaystransparent = yes }}{sel}\n'
        f'\t\t\t}}'
    )

def build_gui() -> str:
    parts = [
        "# Generated by tools/build_char_creator_gui.py - do not edit by hand.",
        "# Instanced in gui/ingame_topbar.gui. Uses GetVariableSystem for client-local tab state (MP-safe).",
        "types OmniCharCreator {",
        "\ttype omni_char_creator_window = base_window {",
        '\t\tname = "omni_char_creator_window"',
        "\t\tsize = { 1200 760 }",
        "\t\tmovable = yes",
        "\t\tallow_outside = yes",
        '\t\tvisible = "[And( Player.Exists, Player.MakeScope.Var(\'omni_cc_open\').IsSet )]"',
        '\t\tstate = { name = _show start_sound = { soundeffect = "event:/SFX/UI/Generic/2.0/sfx_ui_window_queued_events_open" } }',
        "",
        "\t\ttop_window_header_for_layout_centered = {",
        "\t\t\tposition = { 0 0 } size = { 100% 40 }",
        "\t\t\tparentanchor = top|left widgetanchor = top|left",
        '\t\t\tblockoverride "Title_text" { text = "omni_cc_window_title" }',
        '\t\t\tblockoverride "White_buttons" {',
        "\t\t\t\tbutton_close = {",
        '\t\t\t\t\ttooltip = "omni_cc_cancel_tt"',
        '\t\t\t\t\tonclick = "[GetScriptedGui(\'omni_cc_btn_cancel\').Execute( GuiScope.SetRoot( Player.MakeScope ).End )]"',
        "\t\t\t\t}",
        "\t\t\t}",
        "\t\t}",
        "",
        '\t\ticon = { position = { 6 44 } size = { 1188 710 } texture = "gfx/interface/base_parts/background_black_texture.dds" spriteType = Corneredtiled spriteborder = { 12 12 } alwaystransparent = yes }',
        '\t\ticon = { position = { 0 10 } size = { 756 137 } texture = "gfx/interface/ornamental/event_top_red.dds" parentanchor = top|hcenter widgetanchor = bottom|hcenter alwaystransparent = yes }',
        '\t\t# Vertical gold divider between Left Preview Pane and Right Tabs Pane',
        '\t\ticon = { position = { 384 52 } size = { 2 692 } texture = "gfx/interface/omniluxia/arena/ui_selected.dds" spriteType = Corneredtiled spriteborder = { 1 1 } alpha = 0.55 alwaystransparent = yes }',
        "",
        "\t\t# ======================================================================",
        "\t\t# LEFT PANE: Ornate Portrait Niche, Name/Nickname, Stat Icons, Budget & Trophy",
        "\t\t# ======================================================================",
        "\t\twidget = {",
        "\t\t\tposition = { 14 50 } size = { 366 696 }",
        '\t\t\t# Anchored dark card backdrop for left column',
        '\t\t\ticon = { position = { 0 0 } size = { 366 696 } texture = "gfx/interface/omniluxia/arena/ui_button.dds" spriteType = Corneredtiled spriteborder = { 8 8 } alpha = 0.35 alwaystransparent = yes }',
        '\t\t\t# Live 3D portrait inside ornate Omniluxia niche',
        "\t\t\twidget = {",
        "\t\t\t\tposition = { 43 8 } size = { 280 306 }",
        '\t\t\t\tdatacontext = "[Player.MakeScope.GetVariable(\'omni_cc_draft\').GetCharacter]"',
        '\t\t\t\ticon = { position = { 22 2 } size = { 236 300 } texture = "gfx/interface/omniluxia/arena/ui_niche.dds" alwaystransparent = yes }',
        "\t\t\t\tportrait_button = {",
        "\t\t\t\t\tposition = { 40 6 }",
        "\t\t\t\t\tusing = pt_button_large",
        '\t\t\t\t\tblockoverride "PortraitSize" { size = { 200 290 } }',
        "\t\t\t\t\tpop_out = yes",
        '\t\t\t\t\tportrait_texture = "[Character.GetPortrait(\'default\', \'looking_right\')]"',
        "\t\t\t\t}",
        "\t\t\t}",
        "",
        "\t\t\t# Character Full Name + Live Culture/Religion Subtitle",
        '\t\t\ttextbox = { position = { 6 318 } size = { 354 26 } using = HeaderFont fontsize = 18 fontsize_min = 12 fontcolor = { 0.96 0.79 0.42 1 } align = center|vcenter elide = right text = "[Player.MakeScope.GetVariable(\'omni_cc_draft\').GetCharacter.GetNameWithNoTooltip]" alwaystransparent = yes }',
        '\t\t\ttextbox = { position = { 6 344 } size = { 354 20 } using = BaseFontM fontsize = 13 fontsize_min = 10 fontcolor = { 0.85 0.81 0.72 1 } align = center|vcenter text = "omni_cc_draft_subtitle" alwaystransparent = yes }',
        "",
        "\t\t\t# Quick Roll Face / Name (< Prev | Roll | Next >) / Gender",
        gui_sgui_button(8,   372, 120, 32, "omni_cc_btn_roll_face", "omni_cc_roll_face", tooltip_key="omni_cc_roll_face_tt"),
        gui_sgui_button(134, 372, 42,  32, "omni_cc_btn_name_prev", "omni_cc_prev", tooltip_key="omni_cc_name_prev_tt", fontsize=15),
        gui_sgui_button(180, 372, 130, 32, "omni_cc_btn_roll_name", "omni_cc_roll_name", tooltip_key="omni_cc_roll_name_tt"),
        gui_sgui_button(314, 372, 42,  32, "omni_cc_btn_name_next", "omni_cc_next", tooltip_key="omni_cc_name_next_tt", fontsize=15),
        gui_sgui_button(8,   410, 170, 30, "omni_cc_btn_male",   "omni_cc_male",   selected_expr="[EqualTo_CFixedPoint( Player.MakeScope.Var('omni_cc_female').GetValue, '(CFixedPoint)0' )]"),
        gui_sgui_button(186, 410, 170, 30, "omni_cc_btn_female", "omni_cc_female", selected_expr="[EqualTo_CFixedPoint( Player.MakeScope.Var('omni_cc_female').GetValue, '(CFixedPoint)1' )]"),
        "",
        "\t\t\t# Live Stat Strip with Imperator Attribute Icons",
        '\t\t\ticon = { position = { 16 450 } size = { 26 26 } texture = "gfx/interface/icons/shared_icons/military.dds" alwaystransparent = yes }',
        '\t\t\ttextbox = { position = { 44 450 } size = { 42 26 } using = HeaderFont fontsize = 17 fontcolor = { 0.95 0.91 0.82 1 } align = left|vcenter text = "omni_cc_stat_martial_val" alwaystransparent = yes }',
        '\t\t\ticon = { position = { 102 450 } size = { 26 26 } texture = "gfx/interface/icons/shared_icons/civic.dds" alwaystransparent = yes }',
        '\t\t\ttextbox = { position = { 130 450 } size = { 42 26 } using = HeaderFont fontsize = 17 fontcolor = { 0.95 0.91 0.82 1 } align = left|vcenter text = "omni_cc_stat_finesse_val" alwaystransparent = yes }',
        '\t\t\ticon = { position = { 188 450 } size = { 26 26 } texture = "gfx/interface/icons/shared_icons/oratory.dds" alwaystransparent = yes }',
        '\t\t\ttextbox = { position = { 216 450 } size = { 42 26 } using = HeaderFont fontsize = 17 fontcolor = { 0.95 0.91 0.82 1 } align = left|vcenter text = "omni_cc_stat_charisma_val" alwaystransparent = yes }',
        '\t\t\ticon = { position = { 274 450 } size = { 26 26 } texture = "gfx/interface/icons/shared_icons/religious.dds" alwaystransparent = yes }',
        '\t\t\ttextbox = { position = { 302 450 } size = { 42 26 } using = HeaderFont fontsize = 17 fontcolor = { 0.95 0.91 0.82 1 } align = left|vcenter text = "omni_cc_stat_zeal_val" alwaystransparent = yes }',
        "",
        "\t\t\t# CK3-style Point Budget Card + Achievement Eligibility Badge",
        '\t\t\ticon = { position = { 8 484 } size = { 350 96 } texture = "gfx/interface/base_parts/background_black_texture.dds" spriteType = Corneredtiled spriteborder = { 8 8 } alpha = 0.7 alwaystransparent = yes }',
        '\t\t\ttextbox = { position = { 12 488 } size = { 342 24 } using = HeaderFont fontsize = 16 fontsize_min = 12 fontcolor = { 0.96 0.79 0.42 1 } align = center|vcenter text = "omni_cc_budget_line" alwaystransparent = yes }',
        '\t\t\tprogressbar = { position = { 16 515 } size = { 334 18 } progresstexture = "gfx/interface/omniluxia/arena/ui_bar_crowd.dds" noprogresstexture = "gfx/interface/omniluxia/arena/ui_bar_empty.dds" min = 0 max = 1 value = "[FixedPointToFloat( GuiScope.SetRoot( Player.MakeScope ).ScriptValue(\'omni_cc_budget_fraction\') )]" tooltip = "omni_cc_budget_tt" }',
        '\t\t\ttextbox = { position = { 12 536 } size = { 342 20 } using = BaseFontM fontsize = 12 fontsize_min = 10 fontcolor = { 0.82 0.78 0.68 1 } align = center|vcenter text = "omni_cc_budget_detail" alwaystransparent = yes }',
        '\t\t\ttextbox = { position = { 12 556 } size = { 342 20 } using = BaseFontM fontsize = 12 fontcolor = { 0.95 0.91 0.82 1 } align = center|vcenter text = "omni_cc_ach_eligible_lbl" visible = "[Not( GetScriptedGui(\'omni_cc_ach_disabled_indicator\').IsShown( GuiScope.SetRoot( Player.MakeScope ).End ) )]" alwaystransparent = yes }',
        '\t\t\ttextbox = { position = { 12 556 } size = { 342 20 } using = BaseFontM fontsize = 12 fontcolor = { 0.95 0.91 0.82 1 } align = center|vcenter text = "omni_cc_ach_disabled_lbl" visible = "[GetScriptedGui(\'omni_cc_ach_disabled_indicator\').IsShown( GuiScope.SetRoot( Player.MakeScope ).End )]" alwaystransparent = yes }',
        "",
        "\t\t\t# Action Buttons",
        gui_sgui_button(8,   590, 126, 36, "omni_cc_btn_randomize", "omni_cc_randomize", tooltip_key="omni_cc_randomize_tt", fontsize=13),
        gui_sgui_button(140, 590, 105, 36, "omni_cc_btn_reset",       "omni_cc_reset",       tooltip_key="omni_cc_reset_tt",       fontsize=13),
        gui_sgui_button(251, 590, 105, 36, "omni_cc_btn_cancel",      "omni_cc_cancel",      tooltip_key="omni_cc_cancel_tt",      fontsize=13),
        gui_sgui_button(8,   636, 348, 48, "omni_cc_btn_finalize",    "omni_cc_finalize",    tooltip_key="[ScriptedGui.BuildTooltip( GuiScope.SetRoot( Player.MakeScope ).End )]", fontsize=17, gold=True),
        "\t\t}",
        "",
        "\t\t# ======================================================================",
        "\t\t# RIGHT PANE: 4-Tab Bar (Client-local GetVariableSystem) + Tab Views",
        "\t\t# ======================================================================",
        "\t\twidget = {",
        "\t\t\tposition = { 392 52 } size = { 792 692 }",
    ]

    # Tab buttons (0/unset = Identity, 1 = Attributes, 2 = Traits, 3 = Gear & Spells, 4 = Appearance)
    tabs = [
        ("0", "omni_cc_tab_identity",   "Not( GetVariableSystem.Exists('omni_cc_tab') )"),
        ("1", "omni_cc_tab_attributes", "GetVariableSystem.HasValue('omni_cc_tab', '1')"),
        ("2", "omni_cc_tab_traits",     "GetVariableSystem.HasValue('omni_cc_tab', '2')"),
        ("3", "omni_cc_tab_gear",       "GetVariableSystem.HasValue('omni_cc_tab', '3')"),
        ("4", "omni_cc_tab_appearance", "GetVariableSystem.HasValue('omni_cc_tab', '4')"),
        ("5", "omni_cc_tab_templates", "GetVariableSystem.HasValue('omni_cc_tab', '5')"),
    ]
    for i, (tid, tkey, vis_expr) in enumerate(tabs):
        x = i * 131
        click_expr = "[GetVariableSystem.Clear('omni_cc_tab')]" if tid == "0" else f"[GetVariableSystem.Set('omni_cc_tab', '{tid}')]"
        parts.append(
            f'\t\t\tbutton = {{\n'
            f'\t\t\t\tposition = {{ {x} 4 }} size = {{ 127 38 }}\n'
            f'\t\t\t\t{BTN_STYLE}\n'
            f'\t\t\t\tclicksound = "event:/SFX/UI/Generic/2.0/sfx_ui_button_primary"\n'
            f'\t\t\t\tonclick = "{click_expr}"\n'
            f'\t\t\t\ttextbox = {{ position = {{ 4 0 }} size = {{ 119 38 }} using = HeaderFont fontsize = 13 fontsize_min = 10 fontcolor = {{ 0.96 0.79 0.42 1 }} align = center|vcenter text = "{tkey}" alwaystransparent = yes }}\n'
            f'\t\t\t\t{SEL_ICON} visible = "[{vis_expr}]" }}\n'
            f'\t\t\t}}'
        )

    # ---------------- TAB 1: IDENTITY & ORIGIN ----------------
    parts += [
        "\t\t\t# TAB 1: IDENTITY & ORIGIN (scrollable: Role, Age, Family, Race, Smart Culture, Religion, Nickname)",
        "\t\t\twidget = {",
        "\t\t\t\tposition = { 0 48 } size = { 792 640 }",
        '\t\t\t\tvisible = "[Not( GetVariableSystem.Exists(\'omni_cc_tab\') )]"',
        "\t\t\t\tscrollarea = {",
        "\t\t\t\t\tposition = { 0 0 } size = { 792 636 }",
        "\t\t\t\t\tscrollbarpolicy_horizontal = always_off",
        "\t\t\t\t\tscrollbar_vertical = { using = VerticalScrollBar }",
        "\t\t\t\t\tscrollwidget = {",
        "\t\t\t\t\t\twidget = {",
        "\t\t\t\t\t\t\tsize = { 774 960 }",
        '\t\t\t\t\t\t\ttextbox = { position = { 4 4 } size = { 380 22 } using = HeaderFont fontsize = 15 fontcolor = { 0.96 0.79 0.42 1 } align = left|vcenter text = "omni_cc_sec_role" alwaystransparent = yes }',
        gui_sgui_button(4,   28, 176, 30, "omni_cc_btn_role_1", "omni_cc_role_1", selected_expr="[EqualTo_CFixedPoint( Player.MakeScope.Var('omni_cc_role').GetValue, '(CFixedPoint)1' )]"),
        gui_sgui_button(186, 28, 176, 30, "omni_cc_btn_role_2", "omni_cc_role_2", selected_expr="[EqualTo_CFixedPoint( Player.MakeScope.Var('omni_cc_role').GetValue, '(CFixedPoint)2' )]"),
        gui_sgui_button(368, 28, 176, 30, "omni_cc_btn_role_3", "omni_cc_role_3", selected_expr="[EqualTo_CFixedPoint( Player.MakeScope.Var('omni_cc_role').GetValue, '(CFixedPoint)3' )]"),
        "",
        '\t\t\t\t\t\t\ttextbox = { position = { 556 4 } size = { 212 22 } using = HeaderFont fontsize = 15 fontcolor = { 0.96 0.79 0.42 1 } align = left|vcenter text = "omni_cc_sec_age" alwaystransparent = yes }',
        gui_sgui_button(556, 28, 40, 30, "omni_cc_btn_age_prev", "omni_cc_minus"),
        '\t\t\t\t\t\t\ttextbox = { position = { 598 28 } size = { 126 30 } using = BaseFontM fontsize = 13 fontcolor = { 0.95 0.91 0.82 1 } align = center|vcenter text = "omni_cc_age_val" alwaystransparent = yes }',
        gui_sgui_button(726, 28, 40, 30, "omni_cc_btn_age_next", "omni_cc_plus"),
        "",
        '\t\t\t\t\t\t\ttextbox = { position = { 4 64 } size = { 380 22 } using = HeaderFont fontsize = 15 fontcolor = { 0.96 0.79 0.42 1 } align = left|vcenter text = "omni_cc_sec_family" alwaystransparent = yes }',
        gui_sgui_button(4,   88, 176, 28, "omni_cc_btn_fam_1", "omni_cc_fam_1", selected_expr="[EqualTo_CFixedPoint( Player.MakeScope.Var('omni_cc_family_mode').GetValue, '(CFixedPoint)1' )]"),
        gui_sgui_button(186, 88, 176, 28, "omni_cc_btn_fam_2", "omni_cc_fam_2", selected_expr="[EqualTo_CFixedPoint( Player.MakeScope.Var('omni_cc_family_mode').GetValue, '(CFixedPoint)2' )]"),
        gui_sgui_button(368, 88, 176, 28, "omni_cc_btn_fam_3", "omni_cc_fam_3", selected_expr="[EqualTo_CFixedPoint( Player.MakeScope.Var('omni_cc_family_mode').GetValue, '(CFixedPoint)3' )]"),
        gui_sgui_button(556, 88, 102, 28, "omni_cc_btn_old_1", "omni_cc_old_1", selected_expr="[EqualTo_CFixedPoint( Player.MakeScope.Var('omni_cc_old_ruler_mode').GetValue, '(CFixedPoint)1' )]", tooltip_key="omni_cc_old_1_tt", fontsize=11),
        gui_sgui_button(664, 88, 102, 28, "omni_cc_btn_old_2", "omni_cc_old_2", selected_expr="[EqualTo_CFixedPoint( Player.MakeScope.Var('omni_cc_old_ruler_mode').GetValue, '(CFixedPoint)2' )]", tooltip_key="omni_cc_old_2_tt", fontsize=11),
        "",
        '\t\t\t\t\t\t\ttextbox = { position = { 4 124 } size = { 762 22 } using = HeaderFont fontsize = 15 fontcolor = { 0.96 0.79 0.42 1 } align = left|vcenter text = "omni_cc_sec_race" alwaystransparent = yes }',
    ]
    for i, (idx, _tr, _cost, _lbl, *_) in enumerate(RACES):
        col, row = i % 4, i // 4
        parts.append(gui_sgui_button(
            4 + col * 191, 148 + row * 31, 185, 28,
            f"omni_cc_race_{idx}", f"omni_cc_race_lbl_{idx}",
            selected_expr=f"[EqualTo_CFixedPoint( Player.MakeScope.Var('omni_cc_race').GetValue, '(CFixedPoint){idx}' )]",
            tooltip_key=f"omni_cc_race_tt_{idx}",
            fontsize=12,
        ))

    # Smart Culture section: HIDDEN until a Race is picked!
    parts += [
        "",
        '\t\t\t\t\t\t\t# Smart Culture section (locked/hidden until a Race is selected)',
        '\t\t\t\t\t\t\ttextbox = { position = { 4 310 } size = { 762 22 } using = HeaderFont fontsize = 15 fontcolor = { 0.96 0.79 0.42 1 } align = left|vcenter text = "omni_cc_sec_culture" alwaystransparent = yes }',
        '\t\t\t\t\t\t\ttextbox = { position = { 4 334 } size = { 762 56 } using = BaseFontM fontsize = 14 fontcolor = { 0.75 0.70 0.60 1 } align = center|vcenter text = "omni_cc_culture_locked_msg" visible = "[EqualTo_CFixedPoint( Player.MakeScope.Var(\'omni_cc_race\').GetValue, \'(CFixedPoint)0\' )]" alwaystransparent = yes }',
    ]
    for idx, *_ in RACES:
        subs = RACE_SUBCULTURES[idx]
        parts.append(f'\t\t\t\t\t\t\twidget = {{')
        parts.append(f'\t\t\t\t\t\t\t\tposition = {{ 0 334 }} size = {{ 770 64 }}')
        parts.append(f'\t\t\t\t\t\t\t\tvisible = "[EqualTo_CFixedPoint( Player.MakeScope.Var(\'omni_cc_race\').GetValue, \'(CFixedPoint){idx}\' )]"')
        for j, _ckey in enumerate(subs):
            col, row = j % 4, j // 4
            cidx = j + 1
            parts.append(gui_sgui_button(
                4 + col * 191, row * 31, 185, 28,
                f"omni_cc_cult_{idx}_{cidx}", f"omni_cc_cult_lbl_{idx}_{cidx}",
                selected_expr=f"[EqualTo_CFixedPoint( Player.MakeScope.Var('omni_cc_culture_idx').GetValue, '(CFixedPoint){cidx}' )]",
                fontsize=12,
            ))
        parts.append("\t\t\t\t\t\t\t}")

    # Religion section (+ Adopt Faith for Realm toggle)
    parts += [
        "",
        '\t\t\t\t\t\t\ttextbox = { position = { 4 406 } size = { 340 22 } using = HeaderFont fontsize = 15 fontcolor = { 0.96 0.79 0.42 1 } align = left|vcenter text = "omni_cc_sec_religion" alwaystransparent = yes }',
        gui_sgui_button(360, 402, 186, 26, "omni_cc_rel_0", "omni_cc_rel_default_lbl", selected_expr="[EqualTo_CFixedPoint( Player.MakeScope.Var('omni_cc_religion').GetValue, '(CFixedPoint)0' )]", fontsize=12),
        gui_sgui_button(552, 402, 214, 26, "omni_cc_btn_convert_realm", "omni_cc_convert_realm_lbl", selected_expr="[EqualTo_CFixedPoint( Player.MakeScope.Var('omni_cc_convert_realm').GetValue, '(CFixedPoint)1' )]", tooltip_key="omni_cc_convert_realm_tt", fontsize=11),
    ]
    for i, (ridx, _rkey, _rlbl) in enumerate(RELIGIONS):
        col, row = i % 4, i // 4
        parts.append(gui_sgui_button(
            4 + col * 191, 432 + row * 31, 185, 28,
            f"omni_cc_rel_{ridx}", f"omni_cc_rel_lbl_{ridx}",
            selected_expr=f"[EqualTo_CFixedPoint( Player.MakeScope.Var('omni_cc_religion').GetValue, '(CFixedPoint){ridx}' )]",
            tooltip_key=f"omni_cc_rel_tt_{ridx}",
            fontsize=12,
        ))

    # Nickname section
    parts += [
        "",
        '\t\t\t\t\t\t\ttextbox = { position = { 4 596 } size = { 560 22 } using = HeaderFont fontsize = 15 fontcolor = { 0.96 0.79 0.42 1 } align = left|vcenter text = "omni_cc_sec_nickname" alwaystransparent = yes }',
        gui_sgui_button(606, 592, 160, 26, "omni_cc_nick_clear", "omni_cc_nick_clear_lbl", fontsize=12),
    ]
    for i, (idx, _nick, _lbl) in enumerate(NICKNAMES):
        col, row = i % 4, i // 4
        parts.append(gui_sgui_button(
            4 + col * 191, 622 + row * 31, 185, 28,
            f"omni_cc_nick_{idx}", f"omni_cc_nick_lbl_{idx}",
            selected_expr=f"[EqualTo_CFixedPoint( Player.MakeScope.Var('omni_cc_nickname').GetValue, '(CFixedPoint){idx}' )]",
            fontsize=12,
        ))
    # Spouse & Heirs section at bottom of Tab 1
    parts += [
        "",
        '\t\t\t\t\t\t\ttextbox = { position = { 4 790 } size = { 762 22 } using = HeaderFont fontsize = 15 fontcolor = { 0.96 0.79 0.42 1 } align = left|vcenter text = "omni_cc_sec_spouse_heirs" alwaystransparent = yes }',
        gui_sgui_button(4, 816, 210, 32, "omni_cc_btn_married", "omni_cc_married_lbl", selected_expr="[EqualTo_CFixedPoint( Player.MakeScope.Var('omni_cc_married').GetValue, '(CFixedPoint)1' )]", tooltip_key="omni_cc_married_tt", fontsize=12),
        gui_sgui_button(234, 816, 36, 32, "omni_cc_btn_sons_dec", "omni_cc_minus"),
        '\t\t\t\t\t\t\ttextbox = { position = { 274 816 } size = { 174 32 } using = BaseFontM fontsize = 13 fontcolor = { 0.95 0.91 0.82 1 } align = center|vcenter text = "omni_cc_sons_val" alwaystransparent = yes }',
        gui_sgui_button(452, 816, 36, 32, "omni_cc_btn_sons_inc", "omni_cc_plus"),
        gui_sgui_button(508, 816, 36, 32, "omni_cc_btn_daughters_dec", "omni_cc_minus"),
        '\t\t\t\t\t\t\ttextbox = { position = { 548 816 } size = { 174 32 } using = BaseFontM fontsize = 13 fontcolor = { 0.95 0.91 0.82 1 } align = center|vcenter text = "omni_cc_daughters_val" alwaystransparent = yes }',
        gui_sgui_button(726, 816, 36, 32, "omni_cc_btn_daughters_inc", "omni_cc_plus"),
        gui_sgui_button(4,   858, 374, 34, "omni_cc_btn_companion", "omni_cc_companion_lbl", selected_expr="[EqualTo_CFixedPoint( Player.MakeScope.Var('omni_cc_companion').GetValue, '(CFixedPoint)1' )]", tooltip_key="omni_cc_companion_tt", fontsize=12),
        gui_sgui_button(388, 858, 374, 34, "omni_cc_btn_nemesis",   "omni_cc_nemesis_lbl",   selected_expr="[EqualTo_CFixedPoint( Player.MakeScope.Var('omni_cc_nemesis').GetValue, '(CFixedPoint)1' )]",   tooltip_key="omni_cc_nemesis_tt",   fontsize=12),
        "\t\t\t\t\t\t}",
        "\t\t\t\t\t}",
        "\t\t\t\t}",
        "\t\t\t}",
    ]

    # ---------------- TAB 2: ATTRIBUTES, STANDING & ARCHETYPES ----------------
    parts += [
        "",
        "\t\t\t# TAB 2: ATTRIBUTES, STANDING & 12 ARCHETYPES",
        "\t\t\twidget = {",
        "\t\t\t\tposition = { 0 48 } size = { 792 640 }",
        '\t\t\t\tvisible = "[GetVariableSystem.HasValue(\'omni_cc_tab\', \'1\')]"',
        '\t\t\t\ttextbox = { position = { 12 6 } size = { 768 24 } using = HeaderFont fontsize = 16 fontcolor = { 0.96 0.79 0.42 1 } align = left|vcenter text = "omni_cc_sec_stats" alwaystransparent = yes }',
        '\t\t\t\ttextbox = { position = { 12 30 } size = { 768 22 } using = BaseFontM fontsize = 12 fontcolor = { 0.82 0.78 0.68 1 } align = left|vcenter text = "omni_cc_stats_help" alwaystransparent = yes }',
    ]
    stat_icons = [
        ("martial",  "gfx/interface/icons/shared_icons/military.dds"),
        ("finesse",  "gfx/interface/icons/shared_icons/civic.dds"),
        ("charisma", "gfx/interface/icons/shared_icons/oratory.dds"),
        ("zeal",     "gfx/interface/icons/shared_icons/religious.dds"),
    ]
    for i, (stat, icon_path) in enumerate(stat_icons):
        y = 60 + i * 54
        parts += [
            f'\t\t\t\ticon = {{ position = {{ 16 {y + 3} }} size = {{ 32 32 }} texture = "{icon_path}" alwaystransparent = yes }}',
            f'\t\t\t\ttextbox = {{ position = {{ 56 {y} }} size = {{ 146 38 }} using = HeaderFont fontsize = 17 fontcolor = {{ 0.96 0.79 0.42 1 }} align = left|vcenter text = "omni_cc_stat_{stat}" alwaystransparent = yes }}',
            gui_sgui_button(210, y + 2, 52, 34, f"omni_cc_stat_{stat}_dec", "omni_cc_minus", fontsize=17),
            f'\t\t\t\ttextbox = {{ position = {{ 268 {y} }} size = {{ 76 38 }} using = HeaderFont fontsize = 20 fontcolor = {{ 0.95 0.91 0.82 1 }} align = center|vcenter text = "omni_cc_stat_{stat}_val" alwaystransparent = yes }}',
            gui_sgui_button(350, y + 2, 52, 34, f"omni_cc_stat_{stat}_inc", "omni_cc_plus", fontsize=17),
            f'\t\t\t\ttextbox = {{ position = {{ 420 {y} }} size = {{ 340 38 }} using = BaseFontM fontsize = 14 fontcolor = {{ 0.82 0.78 0.68 1 }} align = left|vcenter text = "omni_cc_stat_{stat}_cost_lbl" alwaystransparent = yes }}',
        ]
    parts += [
        '\t\t\t\ttextbox = { position = { 12 280 } size = { 768 22 } using = HeaderFont fontsize = 15 fontcolor = { 0.96 0.79 0.42 1 } align = left|vcenter text = "omni_cc_sec_standing" alwaystransparent = yes }',
        gui_sgui_button(12,  306, 248, 34, "omni_cc_btn_wealthy",  "omni_cc_wealthy_lbl",  selected_expr="[EqualTo_CFixedPoint( Player.MakeScope.Var('omni_cc_wealthy').GetValue, '(CFixedPoint)1' )]",  tooltip_key="omni_cc_wealthy_tt", fontsize=12),
        gui_sgui_button(270, 306, 248, 34, "omni_cc_btn_beloved",  "omni_cc_beloved_lbl",  selected_expr="[EqualTo_CFixedPoint( Player.MakeScope.Var('omni_cc_beloved').GetValue, '(CFixedPoint)1' )]",  tooltip_key="omni_cc_beloved_tt", fontsize=12),
        gui_sgui_button(528, 306, 248, 34, "omni_cc_btn_renowned", "omni_cc_renowned_lbl", selected_expr="[EqualTo_CFixedPoint( Player.MakeScope.Var('omni_cc_renowned').GetValue, '(CFixedPoint)1' )]", tooltip_key="omni_cc_renowned_tt", fontsize=12),
        '\t\t\t\ttextbox = { position = { 12 352 } size = { 768 22 } using = HeaderFont fontsize = 15 fontcolor = { 0.96 0.79 0.42 1 } align = left|vcenter text = "omni_cc_sec_presets" alwaystransparent = yes }',
        gui_sgui_button(12,  378, 148, 32, "omni_cc_preset_balanced", "omni_cc_preset_balanced_lbl", fontsize=12),
        gui_sgui_button(168, 378, 148, 32, "omni_cc_preset_warlord",  "omni_cc_preset_warlord_lbl", fontsize=12),
        gui_sgui_button(324, 378, 148, 32, "omni_cc_preset_steward",  "omni_cc_preset_steward_lbl", fontsize=12),
        gui_sgui_button(480, 378, 148, 32, "omni_cc_preset_arcane",   "omni_cc_preset_arcane_lbl", fontsize=12),
        gui_sgui_button(636, 378, 148, 32, "omni_cc_preset_reset",    "omni_cc_preset_reset_lbl", fontsize=12),
        '\t\t\t\ttextbox = { position = { 12 424 } size = { 768 22 } using = HeaderFont fontsize = 15 fontcolor = { 0.96 0.79 0.42 1 } align = left|vcenter text = "omni_cc_sec_archetypes" alwaystransparent = yes }',
    ]
    arch_keys = ["warlord", "archmage", "diplomat", "shadow", "monarch", "builder", "cleric", "necromancer", "druid", "lycan", "illusionist", "crusader"]
    for i, akey in enumerate(arch_keys):
        col, row = i % 4, i // 4
        parts.append(gui_sgui_button(
            12 + col * 192, 452 + row * 40, 184, 34,
            f"omni_cc_arch_{akey}", f"omni_cc_arch_{akey}_lbl",
            tooltip_key=f"omni_cc_arch_{akey}_tt",
            fontsize=12,
        ))
    parts.append('textbox = { position = { 12 574 } size = { 768 22 } using = HeaderFont text = "omni_cc_background_heading" alwaystransparent = yes }')
    for i, (key, name, stats, trait) in enumerate(BACKGROUNDS):
        parts.append(gui_sgui_button(12 + i * 192, 600, 184, 30,
            'omni_cc_background_' + key, 'omni_cc_background_' + key + '_lbl',
            tooltip_key='omni_cc_background_' + key + '_tt', fontsize=12))
    parts.append("\t\t\t}")

    # ---------------- TAB 3: TRAITS & POWERS ----------------
    parts += [
        "",
        "\t\t\t# TAB 3: TRAITS & POWERS",
        "\t\t\twidget = {",
        "\t\t\t\tposition = { 0 48 } size = { 792 640 }",
        '\t\t\t\tvisible = "[GetVariableSystem.HasValue(\'omni_cc_tab\', \'2\')]"',
        "\t\t\t\tscrollarea = {",
        "\t\t\t\t\tposition = { 0 0 } size = { 792 636 }",
        "\t\t\t\t\tscrollbarpolicy_horizontal = always_off",
        "\t\t\t\t\tscrollbar_vertical = { using = VerticalScrollBar }",
        "\t\t\t\t\tscrollwidget = {",
        "\t\t\t\t\t\twidget = {",
        "\t\t\t\t\t\t\tsize = { 774 1020 }",
    ]
    y_cur = 6
    cat_order = [
        ("personality",  "omni_cc_cat_personality"),
        ("military",     "omni_cc_cat_military"),
        ("congenital",   "omni_cc_cat_congenital"),
        ("magic_tier",   "omni_cc_cat_magic_tier"),
        ("magic_school", "omni_cc_cat_magic_school"),
        ("supernatural", "omni_cc_cat_supernatural"),
        ("bloodline",    "omni_cc_cat_bloodline"),
    ]
    for cat, hdr_key in cat_order:
        cat_traits = [t for t in TRAITS if t[3] == cat]
        parts.append(f'\t\t\t\t\t\t\ttextbox = {{ position = {{ 6 {y_cur} }} size = {{ 760 22 }} using = HeaderFont fontsize = 15 fontcolor = {{ 0.96 0.79 0.42 1 }} align = left|vcenter text = "{hdr_key}" alwaystransparent = yes }}')
        y_cur += 26
        for i, (key, _lbl, _cost, _c, _opp, _gate) in enumerate(cat_traits):
            col, row = i % 4, i // 4
            parts.append(gui_sgui_button(
                6 + col * 190, y_cur + row * 34, 184, 30,
                f"omni_cc_trait_{key}", f"omni_cc_t_lbl_{key}",
                selected_expr=f"[Player.MakeScope.Var('omni_cc_t_{key}').IsSet]",
                tooltip_key=f"omni_cc_t_tt_{key}",
                fontsize=12,
            ))
        rows = (len(cat_traits) + 3) // 4
        y_cur += rows * 34 + 12
    parts += [
        "\t\t\t\t\t\t}",
        "\t\t\t\t\t}",
        "\t\t\t\t}",
        "\t\t\t}",
    ]

    # ---------------- TAB 4: STARTING GEAR & SPELLS ----------------
    parts += [
        "",
        "\t\t\t# TAB 4: STARTING GEAR & SPELLS",
        "\t\t\twidget = {",
        "\t\t\t\tposition = { 0 48 } size = { 792 640 }",
        '\t\t\t\tvisible = "[GetVariableSystem.HasValue(\'omni_cc_tab\', \'3\')]"',
        "\t\t\t\tscrollarea = {",
        "\t\t\t\t\tposition = { 0 0 } size = { 792 636 }",
        "\t\t\t\t\tscrollbarpolicy_horizontal = always_off",
        "\t\t\t\t\tscrollbar_vertical = { using = VerticalScrollBar }",
        "\t\t\t\t\tscrollwidget = {",
        "\t\t\t\t\t\twidget = {",
        "\t\t\t\t\t\t\tsize = { 774 880 }",
    ]
    yg = 6
    parts.append(f'\t\t\t\t\t\t\ttextbox = {{ position = {{ 6 {yg} }} size = {{ 760 22 }} using = HeaderFont fontsize = 15 fontcolor = {{ 0.96 0.79 0.42 1 }} align = left|vcenter text = "omni_cc_gear_hdr" alwaystransparent = yes }}')
    yg += 26
    for tier_code, tier_hdr in [("common", "omni_cc_gear_common"), ("uncommon", "omni_cc_gear_uncommon"), ("rare", "omni_cc_gear_rare")]:
        t_items = [e for e in EQUIPMENT if e[3] == tier_code]
        parts.append(f'\t\t\t\t\t\t\ttextbox = {{ position = {{ 6 {yg} }} size = {{ 760 20 }} using = BaseFontM fontsize = 13 fontcolor = {{ 0.85 0.81 0.72 1 }} align = left|vcenter text = "{tier_hdr}" alwaystransparent = yes }}')
        yg += 22
        for i, (item_id, _lbl, _cost, _t) in enumerate(t_items):
            col, row = i % 4, i // 4
            parts.append(gui_sgui_button(
                6 + col * 190, yg + row * 34, 184, 30,
                f"omni_cc_gear_{item_id}", f"omni_cc_g_lbl_{item_id}",
                selected_expr=f"[Player.MakeScope.Var('omni_cc_g_{item_id}').IsSet]",
                tooltip_key=f"omni_cc_g_tt_{item_id}",
                fontsize=11,
            ))
        yg += ((len(t_items) + 3) // 4) * 34 + 10

    parts.append(f'\t\t\t\t\t\t\ttextbox = {{ position = {{ 6 {yg} }} size = {{ 760 24 }} using = HeaderFont fontsize = 15 fontcolor = {{ 0.96 0.79 0.42 1 }} align = left|vcenter text = "omni_cc_spells_hdr" alwaystransparent = yes }}')
    yg += 28
    for i, (sp_id, _lbl, _mt) in enumerate(SPELLS):
        col, row = i % 4, i // 4
        parts.append(gui_sgui_button(
            6 + col * 190, yg + row * 34, 184, 30,
            f"omni_cc_spell_{sp_id}", f"omni_cc_sp_lbl_{sp_id}",
            selected_expr=f"[Player.MakeScope.Var('omni_cc_sp_{sp_id}').IsSet]",
            tooltip_key=f"omni_cc_sp_tt_{sp_id}",
            fontsize=11,
        ))
    parts += [
        "\t\t\t\t\t\t}",
        "\t\t\t\t\t}",
        "\t\t\t\t}",
        "\t\t\t}",
    ]

    # ---------------- TAB 5: APPEARANCE ----------------
    parts += [
        "",
        "\t\t\t# TAB 5: APPEARANCE (LIVE PORTRAIT MODIFIERS)",
        "\t\t\twidget = {",
        "\t\t\t\tposition = { 0 48 } size = { 792 640 }",
        '\t\t\t\tvisible = "[GetVariableSystem.HasValue(\'omni_cc_tab\', \'4\')]"',
        '\t\t\t\ttextbox = { position = { 12 10 } size = { 560 26 } using = HeaderFont fontsize = 16 fontcolor = { 0.96 0.79 0.42 1 } align = left|vcenter text = "omni_cc_sec_appearance" alwaystransparent = yes }',
        gui_sgui_button(610, 8, 170, 30, "omni_cc_app_reset", "omni_cc_app_reset_lbl", fontsize=13),
        '\t\t\t\ttextbox = { position = { 12 40 } size = { 768 22 } using = BaseFontM fontsize = 13 fontcolor = { 0.82 0.78 0.68 1 } align = left|vcenter text = "omni_cc_app_help" alwaystransparent = yes }',
    ]
    app_rows = [
        ("skin",       "omni_cc_app_skin_hdr",       "omni_cc_app_skin_val"),
        ("hair_color", "omni_cc_app_hair_color_hdr", "omni_cc_app_hair_color_val"),
        ("eye_color",  "omni_cc_app_eye_color_hdr",  "omni_cc_app_eye_color_val"),
        ("hairstyle",  "omni_cc_app_hairstyle_hdr",  "omni_cc_app_hairstyle_val"),
        ("beard",      "omni_cc_app_beard_hdr",      "omni_cc_app_beard_val"),
        ("clothes",    "omni_cc_app_clothes_hdr",    "omni_cc_app_clothes_val"),
        ("cloak",      "omni_cc_app_cloak_hdr",      "omni_cc_app_cloak_val"),
    ]
    for i, (cname, hdr, val_key) in enumerate(app_rows):
        y = 82 + i * 62
        parts += [
            f'\t\t\t\ttextbox = {{ position = {{ 20 {y} }} size = {{ 210 38 }} using = HeaderFont fontsize = 16 fontcolor = {{ 0.96 0.79 0.42 1 }} align = left|vcenter text = "{hdr}" alwaystransparent = yes }}',
            gui_sgui_button(240, y, 60, 38, f"omni_cc_app_{cname}_prev", "omni_cc_prev", fontsize=16),
            f'\t\t\t\ttextbox = {{ position = {{ 308 {y} }} size = {{ 220 38 }} using = BaseFontM fontsize = 15 fontcolor = {{ 0.95 0.91 0.82 1 }} align = center|vcenter text = "{val_key}" alwaystransparent = yes }}',
            gui_sgui_button(536, y, 60, 38, f"omni_cc_app_{cname}_next", "omni_cc_next", fontsize=16),
        ]
    # Bald toggle row
    parts += [
        '\t\t\t\ttextbox = { position = { 20 524 } size = { 210 38 } using = HeaderFont fontsize = 16 fontcolor = { 0.96 0.79 0.42 1 } align = left|vcenter text = "omni_cc_app_bald_hdr" alwaystransparent = yes }',
        gui_sgui_button(240, 524, 356, 38, "omni_cc_app_bald_toggle", "omni_cc_app_bald_lbl", selected_expr="[EqualTo_CFixedPoint( Player.MakeScope.Var('omni_cc_bald').GetValue, '(CFixedPoint)1' )]"),
        "\t\t\t}",
    ]
    parts += [
        '\t\t\twidget = { position = { 0 48 } size = { 792 640 } visible = "[GetVariableSystem.HasValue(\'omni_cc_tab\', \'5\')]"',
        'textbox = { position = { 12 10 } size = { 768 28 } using = HeaderFont text = "omni_cc_templates_heading" alwaystransparent = yes }',
        'textbox = { position = { 12 42 } size = { 768 32 } using = BaseFontM fontsize = 13 multiline = yes text = "omni_cc_templates_help" alwaystransparent = yes }',
    ]
    for i, template in enumerate(CHARACTER_TEMPLATES):
        x, y = 12 + (i % 2) * 384, 86 + (i // 2) * 134
        key = 'omni_cc_template_' + template['key']
        parts.append(gui_sgui_button(x, y, 370, 36, 'omni_cc_btn_template_' + template['key'],
                                     key + '_lbl', tooltip_key=key + '_tt', fontsize=15, gold=True))
        parts.append(f'textbox = {{ position = {{ {x + 6} {y + 42} }} size = {{ 358 70 }} using = BaseFontM fontsize = 13 multiline = yes text = "{key}_summary" alwaystransparent = yes }}')
    parts += [
        "\t\t\t}",
        "\t\t}",
        "\t}",
        "}",
        "",
    ]
    return "\n".join(parts)

# ---------------------------------------------------------------------------
# 7. GENERATE localization/english/omni_char_creator_l_english.yml
# ---------------------------------------------------------------------------

def build_localization() -> str:
    loc = [
        "l_english:",
        " # Lobby Game Rules",
        ' omni_rule_cc_mode_name:0 "Character Creator"',
        ' omni_rule_cc_mode_desc:0 "Allows human players to design a custom ruler (or additional courtiers) in-game using a CK3-style point-buy creator."',
        ' omni_rule_cc_mode_ruler_name:0 "Ruler Only (Default)"',
        ' omni_rule_cc_mode_ruler_desc:0 "Each player may design one custom ruler or starting courtier at campaign start."',
        ' omni_rule_cc_mode_courtiers_name:0 "Ruler & Courtiers"',
        ' omni_rule_cc_mode_courtiers_desc:0 "Allows designing a starting ruler plus additional custom courtiers later in the campaign (50 gold each). Disables Omniluxia Custom Achievements when used."',
        ' omni_rule_cc_mode_off_name:0 "Disabled"',
        ' omni_rule_cc_mode_off_desc:0 "Disables the Character Creator."',
        ' omni_rule_cc_budget_name:0 "Character Creator Point Budget"',
        ' omni_rule_cc_budget_desc:0 "Sets the point budget and unlocks high-power fantasy traits (Lich, Vampire, Grand Archmage) in Heroic and Unlimited modes."',
        ' omni_rule_cc_budget_strict_name:0 "Strict (250 pts)"',
        ' omni_rule_cc_budget_strict_desc:0 "Competitive multiplayer balance. 250 points, max 1 Common item, no Bloodlines/Archmage/Werewolf/Uncommon Gear, and Lich/Vampire/Grand Archmage locked. Achievement-eligible."',
        ' omni_rule_cc_budget_standard_name:0 "Standard (400 pts)"',
        ' omni_rule_cc_budget_standard_desc:0 "Balanced CK3-style 400-point budget. Lich, Vampire, and Grand Archmage remain locked to Heroic/Unlimited. Achievement-eligible."',
        ' omni_rule_cc_budget_heroic_name:0 "Heroic (600 pts)"',
        ' omni_rule_cc_budget_heroic_desc:0 "High-fantasy 600-point budget. Unlocks Lich, Vampire, and Grand Archmage traits. Disables Omniluxia Custom Achievements when used."',
        ' omni_rule_cc_budget_unlimited_name:0 "Unlimited (Sandbox)"',
        ' omni_rule_cc_budget_unlimited_desc:0 "No point limit and all Heroic traits unlocked. Category slot caps still apply. Disables Omniluxia Custom Achievements when used."',
        ' omni_rule_cc_cutoff_name:0 "Character Creator Time Window"',
        ' omni_rule_cc_cutoff_desc:0 "Controls how long the starting Ruler Designer decision remains available."',
        ' omni_rule_cc_cutoff_30d_name:0 "First 30 Days (Default)"',
        ' omni_rule_cc_cutoff_30d_desc:0 "Must be opened before 1001.2.1 (recommended for multiplayer)."',
        ' omni_rule_cc_cutoff_none_name:0 "No Cutoff"',
        ' omni_rule_cc_cutoff_none_desc:0 "The starting Character Creator can be used at any time (once per country)."',
        ' omni_rule_cc_gear_name:0 "Character Creator Starting Equipment"',
        ' omni_rule_cc_gear_desc:0 "Controls whether custom characters can start with weapons, armor, and relics from the Armory catalog."',
        ' omni_rule_cc_gear_shared_name:0 "Shared Point Budget (Default)"',
        ' omni_rule_cc_gear_shared_desc:0 "Starting equipment is purchased from your main character point budget."',
        ' omni_rule_cc_gear_separate_name:0 "Separate Gear Points"',
        ' omni_rule_cc_gear_separate_desc:0 "Grants a dedicated equipment point pool (150 pts; 250 pts in Heroic) separate from character points."',
        ' omni_rule_cc_gear_unlimited_name:0 "Unlimited Equipment"',
        ' omni_rule_cc_gear_unlimited_desc:0 "Equip any starting weapons, armor, and rare Pre-Cataclysm items for free at game start. Disables Omniluxia Custom Achievements when used."',
        ' omni_rule_cc_gear_off_name:0 "No Starting Equipment"',
        ' omni_rule_cc_gear_off_desc:0 "Disables starting equipment selection in the Character Creator."',
        "",
        " # Decisions",
        ' omni_cc_open_ruler_decision:0 "Open Character Creator"',
        ' omni_cc_open_ruler_decision_desc:0 "Forge a custom ruler or starting champion with custom stats, race, traits, nickname, and appearance using the CK-style point-buy designer."',
        ' omni_cc_open_courtier_decision:0 "Summon Custom Courtier"',
        ' omni_cc_open_courtier_decision_desc:0 "Spend 50 gold to design and recruit a custom courtier or commander into your realm."',
        "",
        " # Window & Controls",
        ' omni_cc_window_title:0 "CHARACTER CREATOR"',
        ' omni_cc_draft_subtitle:0 "Age [Player.MakeScope.GetVariable(\'omni_cc_draft\').GetCharacter.GetAge]  |  [Player.MakeScope.GetVariable(\'omni_cc_draft\').GetCharacter.GetCulture.GetName]  |  [Player.MakeScope.GetVariable(\'omni_cc_draft\').GetCharacter.GetReligion.GetName]"',
        ' omni_cc_roll_face:0 "Randomize face"',
        ' omni_cc_roll_face_tt:0 "Generate a new procedural face while keeping all your chosen stats, traits, and wardrobe."',
        ' omni_cc_roll_name:0 "Randomize name"',
        ' omni_cc_roll_name_tt:0 "Pick a random authentic name from your chosen race\'s name pool."',
        ' omni_cc_name_prev_tt:0 "Previous name in your chosen race\'s name list."',
        ' omni_cc_name_next_tt:0 "Next name in your chosen race\'s name list."',
        ' omni_cc_male:0 "Male"',
        ' omni_cc_female:0 "Female"',
        ' omni_cc_minus:0 "-"',
        ' omni_cc_plus:0 "+"',
        ' omni_cc_prev:0 "<"',
        ' omni_cc_next:0 ">"',
        ' omni_cc_reset:0 "Reset All"',
        ' omni_cc_reset_tt:0 "Reset all stats, traits, nickname, and appearance back to defaults."',
        ' omni_cc_surprise_me:0 "Randomize"',
        ' omni_cc_surprise_me_tt:0 "Randomly generate a complete character build (Race, Culture, Gender, Age, Archetype, Name & Nickname)."',
        ' omni_cc_lobby_btn:0 "Create Custom Ruler"',
        ' omni_cc_lobby_btn_tt:0 "Toggle ON to automatically open the CK-style Character Creator the moment your campaign loads on Day 1 (1001.1.1). You can also open it anytime within the first 30 days from the Decisions menu."',
        ' omni_cc_companion_lbl:0 "Sworn Companion: Loyal Friend (+55)"',
        ' omni_cc_companion_tt:0 "Spawns a capable, loyal friend in your court on Finalize (+55 pts)."',
        ' omni_cc_nemesis_lbl:0 "Bitter Nemesis: Court Rival (-15)"',
        ' omni_cc_nemesis_tt:0 "Spawns a capable, disloyal rival in your court on Finalize (refunds -15 pts toward flaw cap)."',
        ' omni_cc_tribal_ruler_loyalty:0 "Acclaimed New Chief"',
        ' omni_cc_sworn_companion_loyalty:0 "Sworn Companion"',
        ' omni_cc_bitter_nemesis_loyalty:0 "Bitter Nemesis"',
        ' omni_cc_cancel:0 "Cancel"',
        ' omni_cc_cancel_tt:0 "Discard the draft character and close the Character Creator."',
        ' omni_cc_finalize:0 "Finalize Character"',
        ' omni_cc_finalize_tt:0 "Add this character to your realm with the selected role and family."',
        ' omni_cc_stat_strip:0 "MAR [Player.MakeScope.Var(\'omni_cc_martial\').GetValue|0]   FIN [Player.MakeScope.Var(\'omni_cc_finesse\').GetValue|0]   CHA [Player.MakeScope.Var(\'omni_cc_charisma\').GetValue|0]   ZEA [Player.MakeScope.Var(\'omni_cc_zeal\').GetValue|0]"',
        ' omni_cc_budget_line:0 "Points: [GuiScope.SetRoot( Player.MakeScope ).ScriptValue(\'omni_cc_points_spent\')|0] / [GuiScope.SetRoot( Player.MakeScope ).ScriptValue(\'omni_cc_budget_max\')|0]"',
        ' omni_cc_budget_detail:0 "Remaining: [GuiScope.SetRoot( Player.MakeScope ).ScriptValue(\'omni_cc_points_remaining\')|0] pts  (Flaw Refund: [GuiScope.SetRoot( Player.MakeScope ).ScriptValue(\'omni_cc_flaw_refund_capped\')|0] / -60 max)"',
        ' omni_cc_ach_eligible_lbl:0 "#G Achievements Eligible#!"',
        ' omni_cc_ach_disabled_lbl:0 "#R Achievements Disabled (Heroic / Sandbox)#!"',
        ' omni_cc_budget_tt:0 "Total points spent across attributes, age, race, traits, and gear. Negative traits and low stats refund up to -60 points total."',
        "",
        " # Tabs",
        ' omni_cc_tab_identity:0 "Identity"',
        ' omni_cc_tab_attributes:0 "Attributes"',
        ' omni_cc_tab_traits:0 "Traits"',
        ' omni_cc_tab_gear:0 "Gear & Spells"',
        ' omni_cc_tab_appearance:0 "Appearance"',
        "",
        " # Tab 4: Gear & Spells",
        ' omni_cc_gear_hdr:0 "Starting Equipment ([GuiScope.SetRoot( Player.MakeScope ).ScriptValue(\'omni_cc_count_gear\')|0] / [GuiScope.SetRoot( Player.MakeScope ).ScriptValue(\'omni_cc_gear_cap_max\')|0] slots  |  Spent: [GuiScope.SetRoot( Player.MakeScope ).ScriptValue(\'omni_cc_gear_spent\')|0] pts)"',
        ' omni_cc_gear_common:0 "Common Arms & Armor"',
        ' omni_cc_gear_uncommon:0 "Uncommon Gear & Regalia (Standard+ / Unlimited Gear)"',
        ' omni_cc_gear_rare:0 "Rare & Pre-Cataclysm Relics (Heroic / Unlimited Gear)"',
        ' omni_cc_spells_hdr:0 "Starting Spell Picks  ([GuiScope.SetRoot( Player.MakeScope ).ScriptValue(\'omni_cc_spell_points_spent\')|0] / [GuiScope.SetRoot( Player.MakeScope ).ScriptValue(\'omni_cc_spell_points_max\')|0] Spell Points — Mage: 2, Archmage: 3, Grand Archmage: 5)"',
        ' omni_cc_tt_gear_disabled:0 "Starting Equipment is disabled by the current lobby rule."',
        ' omni_cc_tt_cap_gear:0 "You have reached your starting equipment slot limit (1 in Strict, 2 in Standard/Heroic)."',
        ' omni_cc_tt_uncommon_gear:0 "Uncommon gear is disabled under the Strict (250 pts) lobby rule."',
        ' omni_cc_tt_rare_gear:0 "Rare and Pre-Cataclysm gear requires Heroic (600 pts), Unlimited Budget, or Unlimited Equipment."',
        ' omni_cc_tt_spell_pts:0 "You have spent all of your Starting Spell Points."',
        ' omni_cc_tt_needs_archmage:0 "Requires Archmage or Grand Archmage."',
        ' omni_cc_tt_needs_grand_archmage:0 "Requires Grand Archmage."',
        "",
        " # Tab 1: Identity",
        ' omni_cc_sec_role:0 "Role in Realm"',
        ' omni_cc_role_1:0 "Replace Ruler"',
        ' omni_cc_role_2:0 "Co-Ruler"',
        ' omni_cc_role_3:0 "Courtier / General"',
        ' omni_cc_sec_age:0 "Age"',
        ' omni_cc_age_val:0 "Age [Player.MakeScope.GetVariable(\'omni_cc_draft\').GetCharacter.GetAge] ([GuiScope.SetRoot( Player.MakeScope ).ScriptValue(\'omni_cc_cost_age\')|+=0])"',
        ' omni_cc_sec_family:0 "Dynasty & Displaced Ruler"',
        ' omni_cc_fam_1:0 "Ruler\'s Family"',
        ' omni_cc_fam_2:0 "New Great Family"',
        ' omni_cc_fam_3:0 "Minor Character"',
        ' omni_cc_old_1:0 "Keep Old Ruler at Court"',
        ' omni_cc_old_1_tt:0 "The current ruler is replaced by your new character but stays alive as a regular member of your court."',
        ' omni_cc_old_2:0 "Remove Old Ruler"',
        ' omni_cc_old_2_tt:0 "The current ruler is replaced by your new character and dies at once (permanent). Their family and relatives remain."',
        ' omni_cc_sec_race:0 "1. Race / Species (Required — unlocks Cultures & Name Pool)"',
        ' omni_cc_sec_culture:0 "2. Culture (Filtered by Selected Race)"',
        ' omni_cc_culture_locked_msg:0 "Select a Race above to unlock its Cultures."',
        ' omni_cc_sec_religion:0 "3. Religion"',
        ' omni_cc_rel_default_lbl:0 "Country Religion"',
        ' omni_cc_convert_realm_lbl:0 "Adopt Faith for Realm (+50)"',
        ' omni_cc_convert_realm_tt:0 "(Heroic / Unlimited Only) Also converts your country\'s state religion to match your custom ruler\'s chosen faith on Finalize (+50 pts)."',
        ' omni_cc_sec_spouse_heirs:0 "5. Starting Spouse & Heirs (CK3 Style)"',
        ' omni_cc_married_lbl:0 "Start Married (+15)"',
        ' omni_cc_married_tt:0 "Spawns a matching-culture spouse married to your character on Finalize (+15 pts)."',
        ' omni_cc_sons_val:0 "Sons: [Player.MakeScope.Var(\'omni_cc_sons\').GetValue|0] (+15 ea)"',
        ' omni_cc_daughters_val:0 "Daughters: [Player.MakeScope.Var(\'omni_cc_daughters\').GetValue|0] (+15 ea)"',
        ' omni_cc_sec_standing:0 "Starting Standing Bonuses"',
        ' omni_cc_wealthy_lbl:0 "Wealthy: +200 Gold (+20)"',
        ' omni_cc_wealthy_tt:0 "Start with +200 personal gold (+20 pts)."',
        ' omni_cc_beloved_lbl:0 "Beloved: +25 Popularity (+25)"',
        ' omni_cc_beloved_tt:0 "Start with +25 popularity (+25 pts)."',
        ' omni_cc_renowned_lbl:0 "Renowned: +25 Prominence (+20)"',
        ' omni_cc_renowned_tt:0 "Start with +25 prominence (+20 pts)."',
        ' omni_cc_sec_archetypes:0 "One-Click Fantasy Archetypes (Sets Stats, Traits, Gear & Spells)"',
        ' omni_cc_arch_warlord_lbl:0 "Warlord"',
        ' omni_cc_arch_warlord_tt:0 "MAR 10 / FIN 5 / CHA 4 / ZEA 5 — Conqueror, Sword & Plate Armor."',
        ' omni_cc_arch_archmage_lbl:0 "Archmage"',
        ' omni_cc_arch_archmage_tt:0 "MAR 4 / FIN 5 / CHA 4 / ZEA 9 — Scholar, Archmage, Elementalist + Fireball & Chain Lightning."',
        ' omni_cc_arch_diplomat_lbl:0 "Diplomat"',
        ' omni_cc_arch_diplomat_tt:0 "MAR 4 / FIN 6 / CHA 10 / ZEA 4 — Silver-Tongued, Orator, Fair & Ring of Confidence."',
        ' omni_cc_arch_shadow_lbl:0 "Shadowblade"',
        ' omni_cc_arch_shadow_tt:0 "MAR 7 / FIN 9 / CHA 5 / ZEA 4 — Crafty, Cruel & Chainmail."',
        ' omni_cc_arch_monarch_lbl:0 "Philosopher King"',
        ' omni_cc_arch_monarch_tt:0 "MAR 6 / FIN 7 / CHA 8 / ZEA 6 — Just, Righteous, Royal Crown & Royal Banner."',
        ' omni_cc_arch_builder_lbl:0 "Master Builder"',
        ' omni_cc_arch_builder_tt:0 "MAR 4 / FIN 11 / CHA 5 / ZEA 4 — Founder, Scholar & Chainmail."',
        ' omni_cc_arch_cleric_lbl:0 "Battle Cleric"',
        ' omni_cc_arch_cleric_tt:0 "MAR 7 / FIN 4 / CHA 5 / ZEA 9 — Pious, Mage, Cleric, Shield + Restoration & Light Shields."',
        ' omni_cc_arch_necromancer_lbl:0 "Necromancer"',
        ' omni_cc_arch_necromancer_tt:0 "MAR 4 / FIN 5 / CHA 4 / ZEA 9 — Cruel, Archmage, Necromancer + Summon Warborn & Death Ray."',
        ' omni_cc_arch_druid_lbl:0 "Druid Warden"',
        ' omni_cc_arch_druid_tt:0 "MAR 6 / FIN 6 / CHA 5 / ZEA 8 — Tolerant, Mage, Druid, Elven Bow + Plant Growth & Arcane Aegis."',
        ' omni_cc_arch_lycan_lbl:0 "Lycan Hunter"',
        ' omni_cc_arch_lycan_tt:0 "MAR 9 / FIN 6 / CHA 4 / ZEA 6 — Werewolf, Conqueror & Battle Axe."',
        ' omni_cc_arch_illusionist_lbl:0 "Illusionist Spy"',
        ' omni_cc_arch_illusionist_tt:0 "MAR 4 / FIN 8 / CHA 8 / ZEA 7 — Crafty, Mage, Illusionist + Fear Hex & Arcane Aegis."',
        ' omni_cc_arch_crusader_lbl:0 "Zealot Crusader"',
        ' omni_cc_arch_crusader_tt:0 "MAR 8 / FIN 4 / CHA 6 / ZEA 9 — Zealous, Victorious, Spear & Grand Helmet."',
        ' omni_cc_tt_pick_race:0 "You must select a Race first."',
        ' omni_cc_sec_nickname:0 "4. Nickname / Epithet"',
        ' omni_cc_nick_clear_lbl:0 "Clear Nickname"',
        "",
        " # Tab 2: Attributes",
        ' omni_cc_sec_stats:0 "Attributes (0 to 15)"',
        ' omni_cc_stats_help:0 "Baseline is 4 (0 pts). 0-3 refunds -3/pt; 5-6 costs +6; 7-8 costs +12; 9-10 costs +22; 11-12 costs +35; 13-15 costs +55."',
        ' omni_cc_stat_martial:0 "Martial"',
        ' omni_cc_stat_finesse:0 "Finesse"',
        ' omni_cc_stat_charisma:0 "Charisma"',
        ' omni_cc_stat_zeal:0 "Zeal"',
        ' omni_cc_stat_martial_val:0 "[Player.MakeScope.Var(\'omni_cc_martial\').GetValue|0]"',
        ' omni_cc_stat_finesse_val:0 "[Player.MakeScope.Var(\'omni_cc_finesse\').GetValue|0]"',
        ' omni_cc_stat_charisma_val:0 "[Player.MakeScope.Var(\'omni_cc_charisma\').GetValue|0]"',
        ' omni_cc_stat_zeal_val:0 "[Player.MakeScope.Var(\'omni_cc_zeal\').GetValue|0]"',
        ' omni_cc_stat_martial_cost_lbl:0 "Cost: [GuiScope.SetRoot( Player.MakeScope ).ScriptValue(\'omni_cc_cost_martial\')|+=0] pts"',
        ' omni_cc_stat_finesse_cost_lbl:0 "Cost: [GuiScope.SetRoot( Player.MakeScope ).ScriptValue(\'omni_cc_cost_finesse\')|+=0] pts"',
        ' omni_cc_stat_charisma_cost_lbl:0 "Cost: [GuiScope.SetRoot( Player.MakeScope ).ScriptValue(\'omni_cc_cost_charisma\')|+=0] pts"',
        ' omni_cc_stat_zeal_cost_lbl:0 "Cost: [GuiScope.SetRoot( Player.MakeScope ).ScriptValue(\'omni_cc_cost_zeal\')|+=0] pts"',
        ' omni_cc_sec_presets:0 "Quick Attribute Presets"',
        ' omni_cc_preset_balanced_lbl:0 "Balanced (6/6/6/6)"',
        ' omni_cc_preset_warlord_lbl:0 "Warlord (10/5/4/5)"',
        ' omni_cc_preset_steward_lbl:0 "Steward (4/10/6/4)"',
        ' omni_cc_preset_arcane_lbl:0 "Arcane (4/5/5/10)"',
        ' omni_cc_preset_reset_lbl:0 "Baseline (4/4/4/4)"',
        "",
        " # Tab 3: Trait Categories & Guard Tooltips",
        ' omni_cc_cat_personality:0 "Personality Traits ([GuiScope.SetRoot( Player.MakeScope ).ScriptValue(\'omni_cc_count_personality\')|0] / 3)"',
        ' omni_cc_cat_military:0 "Military & Status Traits ([GuiScope.SetRoot( Player.MakeScope ).ScriptValue(\'omni_cc_count_military\')|0] / 1)"',
        ' omni_cc_cat_congenital:0 "Congenital Traits & Flaws ([GuiScope.SetRoot( Player.MakeScope ).ScriptValue(\'omni_cc_count_congenital\')|0] / 2)"',
        ' omni_cc_cat_magic_tier:0 "Magic Tier ([GuiScope.SetRoot( Player.MakeScope ).ScriptValue(\'omni_cc_count_magic_tier\')|0] / 1)"',
        ' omni_cc_cat_magic_school:0 "Magic School ([GuiScope.SetRoot( Player.MakeScope ).ScriptValue(\'omni_cc_count_magic_school\')|0] / 1 — Requires Magic Tier)"',
        ' omni_cc_cat_supernatural:0 "Supernatural Form ([GuiScope.SetRoot( Player.MakeScope ).ScriptValue(\'omni_cc_count_supernatural\')|0] / 1 — Heroic/Unlimited for Lich & Vampire)"',
        ' omni_cc_cat_bloodline:0 "Bloodlines ([GuiScope.SetRoot( Player.MakeScope ).ScriptValue(\'omni_cc_count_bloodline\')|0] / 1)"',
        ' omni_cc_tt_over_budget:0 "You must stay within your point budget to finalize."',
        ' omni_cc_tt_over_gear_budget:0 "You must stay within your starting equipment point budget to finalize."',
        ' omni_cc_tt_over_spell_budget:0 "You have spent more Starting Spell Points than your Magic Tier allows."',
        ' omni_cc_tt_needs_heroic:0 "Requires the Heroic (600 pts) or Unlimited Character Creator lobby rule."',
        ' omni_cc_tt_no_strict_trait:0 "Disabled under the Strict (250 pts) lobby rule. Requires Standard, Heroic, or Unlimited."',
        ' omni_cc_tt_no_strict_bloodline:0 "Bloodlines are disabled under the Strict (250 pts) lobby rule."',
        ' omni_cc_tt_needs_magic_tier:0 "Select a Magic Tier (Mage / Archmage / Grand Archmage) first."',
        ' omni_cc_tt_cap_personality:0 "Maximum 3 Personality traits."',
        ' omni_cc_tt_cap_military:0 "Maximum 1 Military/Status trait."',
        ' omni_cc_tt_cap_congenital:0 "Maximum 2 Congenital/Flaw traits."',
        ' omni_cc_tt_cap_magic_tier:0 "Maximum 1 Magic Tier."',
        ' omni_cc_tt_cap_magic_school:0 "Maximum 1 Magic School."',
        ' omni_cc_tt_cap_supernatural:0 "Maximum 1 Supernatural Form."',
        ' omni_cc_tt_cap_bloodline:0 "Maximum 1 Bloodline."',
        "",
        " # Tab 4: Appearance",
        ' omni_cc_sec_appearance:0 "Appearance & Wardrobe (Live Preview)"',
        ' omni_cc_app_help:0 "Style overrides apply live to the 3D portrait. Set any row to 0 for Natural/Default."',
        ' omni_cc_app_reset_lbl:0 "Reset to Natural"',
        ' omni_cc_app_skin_hdr:0 "Skin Tone"',
        ' omni_cc_app_hair_color_hdr:0 "Hair Color"',
        ' omni_cc_app_eye_color_hdr:0 "Eye Color"',
        ' omni_cc_app_hairstyle_hdr:0 "Hairstyle"',
        ' omni_cc_app_beard_hdr:0 "Beard (Male)"',
        ' omni_cc_app_clothes_hdr:0 "Attire / Armor"',
        ' omni_cc_app_cloak_hdr:0 "Cloak / Crown"',
        ' omni_cc_app_bald_hdr:0 "Baldness"',
        ' omni_cc_app_bald_lbl:0 "Toggle Bald"',
        ' omni_cc_app_skin_val:0 "Preset [Player.MakeScope.Var(\'omni_cc_skin\').GetValue|0] / 10"',
        ' omni_cc_app_hair_color_val:0 "Preset [Player.MakeScope.Var(\'omni_cc_hair_color\').GetValue|0] / 10"',
        ' omni_cc_app_eye_color_val:0 "Preset [Player.MakeScope.Var(\'omni_cc_eye_color\').GetValue|0] / 8"',
        ' omni_cc_app_hairstyle_val:0 "Preset [Player.MakeScope.Var(\'omni_cc_hairstyle\').GetValue|0] / 10"',
        ' omni_cc_app_beard_val:0 "Preset [Player.MakeScope.Var(\'omni_cc_beard\').GetValue|0] / 8"',
        ' omni_cc_app_clothes_val:0 "Preset [Player.MakeScope.Var(\'omni_cc_clothes\').GetValue|0] / 10"',
        ' omni_cc_app_cloak_val:0 "Preset [Player.MakeScope.Var(\'omni_cc_cloak\').GetValue|0] / 8"',
        "",
        " # Races",
    ]
    for idx, tr, cost, lbl, *_ in RACES:
        cstr = f" (+{cost})" if cost > 0 else " (0)"
        loc.append(f' omni_cc_race_lbl_{idx}:0 "{lbl}{cstr}"')
        mods = get_trait_mods(tr)
        mod_str = "\\n" + "\\n".join(mods) if mods else "\\nNo special stat modifiers."
        loc.append(f' omni_cc_race_tt_{idx}:0 "#T {lbl}#! — Cost: {cost} pts{mod_str}"')

    loc.append("")
    loc.append(" # Narrowed Per-Race Cultures")
    for idx, *_ in RACES:
        for cidx, ckey in enumerate(RACE_SUBCULTURES[idx], 1):
            pretty = ckey.replace("_", " ").title()
            loc.append(f' omni_cc_cult_lbl_{idx}_{cidx}:0 "{pretty}"')

    loc.append("")
    loc.append(" # Religions")
    for ridx, rkey, rlbl in RELIGIONS:
        loc.append(f' omni_cc_rel_lbl_{ridx}:0 "{rlbl}"')
        rmods = get_religion_mods(rkey)
        rmod_str = "\\n" + "\\n".join(rmods) if rmods else "\\nCountry religion bonuses apply if adopted."
        loc.append(f' omni_cc_rel_tt_{ridx}:0 "#T {rlbl}#!{rmod_str}"')

    loc.append("")
    loc.append(" # Traits")
    for key, lbl, cost, _cat, _opp, gate in TRAITS:
        cstr = f"+{cost}" if cost > 0 else f"{cost}"
        tag = " (Heroic)" if gate == "heroic" else (" (Standard+)" if gate in ("no_strict", "bloodline") else "")
        tmods = get_trait_mods(key)
        tmod_str = "\\n" + "\\n".join(tmods) if tmods else ""
        loc.append(f' omni_cc_t_lbl_{key}:0 "{lbl} ({cstr})"')
        loc.append(f' omni_cc_t_tt_{key}:0 "#T {lbl}#!{tag} — Cost: {cstr} pts{tmod_str}"')

    loc.append("")
    loc.append(" # Nicknames")
    for idx, nick, lbl in NICKNAMES:
        loc.append(f' omni_cc_nick_lbl_{idx}:0 "{lbl}"')
        if nick.startswith("OMNI_CC_NICK_"):
            loc.append(f' {nick}:0 "{lbl}"')

    loc.append("")
    loc.append(" # Equipment")
    for item_id, lbl, cost, tier in EQUIPMENT:
        tag = " (Heroic/Unlimited)" if tier == "rare" else (" (Standard+)" if tier == "uncommon" else "")
        imods = get_item_mods(item_id)
        imod_str = "\\n" + "\\n".join(imods) if imods else ""
        loc.append(f' omni_cc_g_lbl_{item_id}:0 "{lbl} ({cost})"')
        loc.append(f' omni_cc_g_tt_{item_id}:0 "#T {lbl}#!{tag} — Cost: {cost} pts (free in Unlimited Gear){imod_str}"')

    loc.append("")
    loc.append(" # Starting Spells")
    for sp_id, lbl, mt in SPELLS:
        treq = "Mage+" if mt == 1 else ("Archmage+" if mt in (2, 3) else "Grand Archmage")
        loc.append(f' omni_cc_sp_lbl_{sp_id}:0 "{lbl}"')
        loc.append(f' omni_cc_sp_tt_{sp_id}:0 "Learn {lbl} immediately at game start (1 Spell Point, requires {treq})."')

    loc.append("")
    loc.append(" # Per-Race Authentic First Names (extracted from common/cultures/*.txt)")
    for idx, _tr, _cost, _lbl, *_ in RACES:
        males, females = RACE_NAMES[idx]
        for i, name in enumerate(males, 1):
            safe = name.replace('"', "")
            loc.append(f' omni_cc_rn_{idx}_m_{i}:0 "{safe}"')
        for i, name in enumerate(females, 1):
            safe = name.replace('"', "")
            loc.append(f' omni_cc_rn_{idx}_f_{i}:0 "{safe}"')

    loc.append("")
    # Replace existing household text so regenerated files never contain duplicate keys.
    shared_loc = dict(HOUSEHOLD_TOOLTIPS)
    shared_loc['omni_cc_randomize'] = 'Randomize'
    shared_loc['omni_cc_randomize_tt'] = RANDOMIZE_TOOLTIP + '\\nOmniluxia also rolls permitted magic, bloodlines, supernatural traits, equipment and spells.'
    shared_loc['omni_cc_tab_templates'] = 'Templates'
    shared_loc['omni_cc_templates_heading'] = '#Y Ready-made character templates#!'
    shared_loc['omni_cc_templates_help'] = 'Choose a starting build, then edit it. Identity, appearance controls, role and family placement stay as selected.'
    trait_labels = {t[0]: t[1] for t in TRAITS}
    for template in CHARACTER_TEMPLATES:
        key = 'omni_cc_template_' + template['key']
        shared_loc[key + '_lbl'] = template['name']
        shared_loc[key + '_tt'] = template_tooltip(template, trait_labels)
        shared_loc[key + '_summary'] = '#G Age ' + str(template['age']) + ' | ' + ' / '.join(map(str, template['stats'])) + '#!\\n' + template['description']
    shared_loc['omni_cc_background_heading'] = '#Y Backgrounds — stats and personality#!'
    for key, name, stats, trait in BACKGROUNDS:
        shared_loc['omni_cc_background_' + key + '_lbl'] = name
        shared_loc['omni_cc_background_' + key + '_tt'] = background_tooltip(name, stats, trait)
    for key, value in shared_loc.items():
        loc = [line for line in loc if not line.lstrip().startswith(key + ':')]
        loc.append(' ' + key + ':0 "' + value + '"')
    # Keep titles and controls in title case; explanatory prose remains sentence case.
    for i, line in enumerate(loc):
        match = re.match(r'(\s*(omni_cc_[^:]+):0 ")(.*)(")$', line)
        if match:
            key = match[2]
            if (key.startswith(('omni_cc_sec_', 'omni_cc_tab_')) or key.endswith('_lbl')
                    or key in ('omni_cc_roll_face', 'omni_cc_roll_name',
                               'omni_cc_templates_heading', 'omni_cc_background_heading')):
                loc[i] = match[1] + title_case_label(match[3]) + match[4]
    return "\n".join(loc)

# ---------------------------------------------------------------------------
# 8. GENERATE common/scripted_effects/omni_char_creator_names_generated.txt
# ---------------------------------------------------------------------------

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

# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main() -> None:
    templates = build_template_scripts(TRAITS, sgui_block)
    randomizer = build_randomizer_scripts(TRAITS, RACES, RACE_SUBCULTURES, RELIGIONS,
                  AGE_PRESETS, NICKNAMES, sgui_block, EQUIPMENT, SPELLS, fantasy=True)
    outputs = [
        (ROOT / 'common/scripted_effects/omni_char_creator_randomizer.txt', randomizer['effects'], 'utf-8-sig'),
        (ROOT / 'events/omni_char_creator_randomizer.txt', randomizer['events'], 'utf-8-sig'),
        (ROOT / 'common/scripted_effects/omni_char_creator_templates.txt', templates['effects'], 'utf-8-sig'),
        (ROOT / 'events/omni_char_creator_templates.txt', templates['events'], 'utf-8-sig'),
        (ROOT / "common/script_values/omni_char_creator_values.txt", build_script_values(), "utf-8-sig"),
        (ROOT / "common/scripted_effects/omni_char_creator_sync_generated.txt", build_sync_effects(), "utf-8-sig"),
        (ROOT / "common/scripted_effects/omni_char_creator_names_generated.txt", build_names_effects(), "utf-8-sig"),
        (ROOT / "gfx/portraits/portrait_modifiers/zz_omni_char_creator.txt", build_portrait_modifiers(), "utf-8-sig"),
        (ROOT / "common/scripted_guis/omni_char_creator.txt", build_scripted_guis(), "utf-8-sig"),
        (ROOT / "gui/omni_char_creator.gui", build_gui(), "utf-8-sig"),
        (ROOT / "localization/english/omni_char_creator_l_english.yml", build_localization(), "utf-8-sig"),
    ]
    for path, content, enc in outputs:
        if path.suffix == '.gui':
            content = re.sub(r"Player.MakeScope.Var\('([^']+)'\).IsSet",
                r"EqualTo_CFixedPoint( Player.MakeScope.Var('\1').GetValue, '(CFixedPoint)1' )", content)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding=enc, newline="\n")
        print(f"Wrote {path.relative_to(ROOT)} ({len(content.splitlines())} lines)")

if __name__ == "__main__":
    main()
