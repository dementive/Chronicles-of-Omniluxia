"""Gives every building in the city view its own click sound, and puts the sounds back after build.py runs.

NOTE: build.py is retired and deleted, and the city view is now edited by hand. Do not restore build.py from git
history and run it: it would erase the buttons and events added since. This script is still safe to run.

build.py rewrites gui/omni_city_view.gui from scratch, which puts the plain button click back on
every building. Run this right after build.py (before or after reapply_court_rolls.py):

    python content_source/city_view/reapply_building_sounds.py

It is safe to run any number of times. It stops with an error, changing nothing, if it meets a
building that has no sound listed below or if the file no longer looks the way it expects.

Every sound is one the base game ships, plays once and is under nine seconds long. Do not use:
  - anything under SFX/Ambience: those loop and never stop once a click has started them
  - sfx_event_generic_marketplace: it has a loop at its end, so a click would never let go of it
  - sfx_event_generic_wonder: seventeen seconds of music
Some names in the game's sound bank are empty and make no sound at all, so check a new one in game.
"""
import os
import re
import sys

UI = "event:/SFX/UI/"
EVENTS = "event:/SFX/Events/Generic/"

SOUNDS = {
    # Places to visit
    "library": EVENTS + "sfx_event_generic_scholar",                      # pages turning, a pen
    "market": UI + "Diplomacy/sfx_ui_diplomacy_trade",                    # cart, coins, bells
    "arena": UI + "Character/Unique/sfx_ui_character_hold_games",         # arena crowd cheering
    "tavern": EVENTS + "sfx_event_generic_happy",                         # guitar and chimes
    "guild": UI + "Missions/sfx_ui_mission_accept",                       # taking on a quest
    "tower": UI + "Diplomacy/sfx_ui_diplomacy_peace_minor",               # bell tree, magic dust
    "folk": UI + "Diplomacy/sfx_ui_diplomacy_peace",                      # wings, bells, magic dust
    "academy": UI + "Diplomacy/sfx_ui_diplomacy_offer_accept",            # wind, magic dust
    "gate": UI + "Character/Unique/sfx_ui_character_release_prisoner",    # keys and a heavy door
    "shrine": UI + "Religion/sfx_ui_religion_holy_site_create",           # choir and drums
    # Public buildings
    "palace": UI + "Character/Generic/sfx_ui_character_diplomacy",        # horn call
    "forum": UI + "Actions/sfx_ui_action_select_idea_civic",              # crowd
    "temple": EVENTS + "sfx_event_generic_religion",                      # bells and choir
    "theater": UI + "Actions/sfx_ui_action_endorse_party",                # applause
    "school": UI + "Actions/sfx_ui_action_select_idea_oratory",           # writing, bell tree
    "tribunal": EVENTS + "sfx_event_generic_senate",                      # murmuring hall
    "legation": EVENTS + "sfx_event_generic_diplomacy",                   # parchment and pen
    "baths": UI + "Character/Unique/sfx_ui_character_befriend",           # friendly crowd
    "treasury": EVENTS + "sfx_event_generic_trade",                       # bags of coins
    # Soldiers and walls
    "camp": UI + "Actions/sfx_ui_action_select_idea_military",            # swords and shouting
    "barracks": UI + "Unit/sfx_ui_unit_new_unit",                         # recruits falling in
    "fortress": EVENTS + "sfx_event_generic_marching",                    # marching garrison
    "hillfort": UI + "Unit/sfx_ui_unit_reorganization",                   # voices and footsteps
    "earthworks": UI + "GreatWork/sfx_ui_great_work_swap_material",       # stone and hammers
    # Work, food and housing
    "foundry": EVENTS + "sfx_event_generic_civic",                        # hammer on anvil
    "mill": UI + "Province/sfx_ui_province_build_building",               # workshop hammering
    "mine": UI + "Unit/sfx_ui_unit_build_road",                           # digging, chisel
    "granary": UI + "Diplomacy/sfx_ui_diplomacy_trade_new_route",         # loaded cart
    "farms": UI + "Province/sfx_ui_province_improvement",                 # the game's own settlement sound
    "estate": UI + "Character/Generic/sfx_ui_character_economy",          # ledger and coins
    "port": UI + "Unit/sfx_ui_unit_select_navy",                          # sails, oars, water
    "aqueduct": UI + "GreatWork/sfx_ui_great_work_open_panel",            # great works
    "slum": UI + "Province/sfx_ui_province_pop_convert",                  # close crowd
    # Monuments
    "wonder": UI + "GreatWork/sfx_ui_great_work_open_panel",              # great works
    "colossus": UI + "Religion/sfx_ui_religion_ruler_deify",              # a ruler made a god
    "column": UI + "Character/Generic/sfx_ui_character_reward",           # honors
    "arch": UI + "Character/Unique/sfx_ui_character_hold_triumph",        # a triumph
    "obelisks": UI + "Religion/sfx_ui_religion_select_deity",             # deity chosen
    "guardians": UI + "Religion/sfx_ui_religion_treasure_view",           # treasures revealed
    "rider": UI + "Actions/sfx_ui_action_unlock_military_tradition",      # military honors
    "gardens": UI + "Character/Unique/sfx_ui_character_arrange_marriage", # birdsong and bells
    "fountain": UI + "Province/sfx_ui_province_pop_promote",              # people gathering
    "avenue_1": UI + "Province/sfx_ui_province_pop_move",                 # footsteps, passers-by
    "avenue_2": UI + "Province/sfx_ui_province_pop_move",
}
RUIN = EVENTS + "sfx_event_generic_sad"                                   # low mournful drone

PLAIN = 'clicksound = "event:/SFX/UI/Generic/2.0/sfx_ui_button_primary"'
CLICK = re.compile(r"\bonclick = \"\[GetScriptedGui\('omni_city_view_(focus|ruin)_(\w+)'\)\.Execute\(")
# The older per-card sounds. The click plays the sound now, so these would only double it.
CARD_SOUND = re.compile(
    r'\s*widget = \{ size = \{ 1 1 \} alwaystransparent = yes state = \{ name = "_show" '
    r'start_sound = \{ soundeffect = "[^"]+" \} \} \}\s*'
)


def find_root():
    here = os.path.dirname(os.path.abspath(__file__))
    while not os.path.isfile(os.path.join(here, "descriptor.mod")):
        parent = os.path.dirname(here)
        if parent == here:
            sys.exit("Could not find the mod folder (no descriptor.mod above this script).")
        here = parent
    return here


def fail(number, why):
    sys.exit(f"gui line {number + 1}: {why}. Nothing was changed.")


def type_block(lines, name):
    start = next((i for i, line in enumerate(lines) if line.startswith(f"\ttype {name} = ")), None)
    if start is None:
        sys.exit(f"gui: no type called {name}. Nothing was changed.")
    return start, next(i for i in range(start, len(lines)) if lines[i] == "\t}")


def patch(text):
    lines = [line for line in text.split("\n") if not CARD_SOUND.fullmatch(line)]

    # The label buttons get a slot, so the ones that stand for a building can fill it.
    start, end = type_block(lines, "city_atlas_button")
    slot = f'\t\tblock "ClickSound" {{ {PLAIN} }}'
    if slot not in lines[start:end]:
        if "\t\t" + PLAIN not in lines[start:end]:
            fail(start, "city_atlas_button has no plain click sound to replace")
        lines[lines.index("\t\t" + PLAIN, start)] = slot
    # The great wonder cards all lead to the wonder.
    start, end = type_block(lines, "city_atlas_wonder_card")
    for i in range(start, end):
        if lines[i].startswith("\t\tclicksound = "):
            lines[i] = f'\t\tclicksound = "{SOUNDS["wonder"]}"'
            break
    else:
        fail(start, "city_atlas_wonder_card has no click sound")

    out, clicks = [], 0
    for i, line in enumerate(lines):
        out.append(line)
        if out[-1].lstrip().startswith('blockoverride "ClickSound"'):
            out.pop()  # written again below, next to its onclick
            continue
        match = CLICK.search(line)
        if not match:
            continue
        kind, place = match.groups()
        if place not in SOUNDS and kind == "focus":
            fail(i, f"no sound is listed for the building '{place}'")
        sound = SOUNDS[place] if kind == "focus" else RUIN
        clicks += 1
        if 'blockoverride "Execute"' in line:
            indent = line[: len(line) - len(line.lstrip())]
            out.append(f'{indent}blockoverride "ClickSound" {{ clicksound = "{sound}" }}')
        elif re.match(r"\t\tonclick = ", line):
            out[-2], found = re.subn(r'\bclicksound = "[^"]+"', f'clicksound = "{sound}"', out[-2])
            if found != 1:
                fail(i, f"'{place}' has no click sound on the line above its onclick")
        elif not any("city_atlas_wonder_card = {" in above for above in lines[max(0, i - 4):i]):
            fail(i, f"'{place}' is clicked in a way this script does not know")
    return "\n".join(out), clicks


def main():
    path = os.path.join(find_root(), "gui", "omni_city_view.gui")
    with open(path, "rb") as f:
        raw = f.read()
    bom, crlf = raw.startswith(b"\xef\xbb\xbf"), b"\r\n" in raw
    text = raw.decode("utf-8-sig").replace("\r\n", "\n")
    new, clicks = patch(text)
    if new == text:
        print(f"All {clicks} building clicks already have their sounds.")
        return
    data = (new.replace("\n", "\r\n") if crlf else new).encode("utf-8")
    with open(path, "wb") as f:
        f.write((b"\xef\xbb\xbf" if bom else b"") + data)
    print(f"Sounds set on {clicks} building clicks.")


if __name__ == "__main__":
    main()
