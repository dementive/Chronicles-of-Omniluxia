"""Puts the paid-roll buttons back into the generated city view after build.py runs.

NOTE: build.py is retired and deleted, and the city view is now edited by hand. Do not restore build.py from git
history and run it: it would erase the buttons and events added since. This script is still safe to run.

build.py rewrites gui/omni_city_view.gui and common/scripted_effects/omni_city_view_destinations.txt
from scratch, which drops the buttons of the court rolls (palace, theater, training camp,
foundry, barracks), the Grand Temple's two buttons and the lines that bring the map back to those buildings afterwards.
Run this right after build.py:

    python content_source/city_view/reapply_court_rolls.py

It is safe to run any number of times: anything already in place is left alone. It changes nothing
and stops with an error if it can't find the spots it expects, so a changed generator is noticed.
When build.py itself writes these buttons and lines, this script is no longer needed.
"""
import os
import sys

# Card focus number -> (building name in the generated file, scripted GUI of the button).
BUTTONS = {
    11: ("palace", "omni_city_view_debut"),
    14: ("theater", "omni_city_view_play"),
    15: ("camp", "omni_city_view_muster"),
    18: ("foundry", "omni_city_view_forge"),
    28: ("barracks", "omni_city_view_rough"),
    13: ("temple", "omni_city_view_temple_visit"),
}

RESUME_COMMENT = "\t\t# The paid rolls in omni_court_roll come back to the building they started from.\n"
RESUME_ANCHOR = "\t\telse_if = { limit = { var:omni_city_view_return = 9 has_variable = omni_city_view_gate }"
# Card focus number -> building name used by its lot variable and aim effect, in the order they are written.
RESUME_ORDER = [(11, "palace"), (15, "camp"), (18, "foundry"), (28, "barracks"), (14, "theater"), (13, "temple")]


def find_root():
    here = os.path.dirname(os.path.abspath(__file__))
    while True:
        if os.path.isfile(os.path.join(here, "descriptor.mod")):
            return here
        parent = os.path.dirname(here)
        if parent == here:
            sys.exit("Could not find the mod folder (no descriptor.mod above this script).")
        here = parent


def read(path):
    with open(path, "rb") as f:
        raw = f.read()
    bom = raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("utf-8-sig")
    crlf = "\r\n" in text
    return text.replace("\r\n", "\n"), bom, crlf


def write(path, text, bom, crlf):
    if crlf:
        text = text.replace("\n", "\r\n")
    data = text.encode("utf-8")
    with open(path, "wb") as f:
        f.write((b"\xef\xbb\xbf" if bom else b"") + data)


def button(gui):
    run = "GuiScope.SetRoot( Player.MakeScope ).End"
    return (
        "\t\t\tcity_atlas_footer_primary = {\n"
        "\t\t\t\tposition = { 702 684 } size = { 254 38 }\n"
        f"\t\t\t\tblockoverride \"Execute\" {{ onclick = \"[GetScriptedGui('{gui}').Execute( {run} )]\" }}\n"
        f"\t\t\t\tenabled = \"[GetScriptedGui('{gui}').IsValid( {run} )]\"\n"
        f"\t\t\t\tblockoverride \"Hint\" {{ tooltip = \"[GetScriptedGui('{gui}').BuildTooltip( {run} )]\" }}\n"
        f"\t\t\t\tblockoverride \"Label\" {{ text = \"{gui}_btn\" }}\n"
        "\t\t\t}\n"
    )


def patch_gui(text):
    added = []
    for focus, (work, gui) in BUTTONS.items():
        marker = (
            "\t\t\tvisible = \"[EqualTo_CFixedPoint( Player.MakeScope.Var('omni_city_view_focus')"
            f".GetValue, '(CFixedPoint){focus}' )]\"\n"
        )
        if text.count(marker) != 1:
            sys.exit(f"gui: expected one card for focus {focus} ({work}), found {text.count(marker)}. Nothing was changed.")
        start = text.index(marker) + len(marker)
        city_end = text.index("\n", start)
        about_end = text.index("\n", city_end + 1)
        city, about = text[start:city_end], text[city_end + 1:about_end]
        if "omni_city_view_city_line" not in city or f"omni_city_view_work_{work}_about" not in about:
            sys.exit(f"gui: the {work} card no longer starts the way this script expects. Nothing was changed.")
        if f"GetScriptedGui('{gui}').Execute" in text[about_end:about_end + 1200]:
            continue
        city = city.replace("size = { 730 20 }", "size = { 464 20 }", 1)
        about = about.replace("size = { 730 24 }", "size = { 464 24 }", 1)
        text = text[:start] + city + "\n" + about + "\n" + button(gui) + text[about_end + 1:]
        added.append(work)
    return text, added


def patch_consecrate(text):
    """The Grand Temple's second button, in a panel of its own at the foot of the card."""
    gui = "omni_city_view_consecrate"
    if f"GetScriptedGui('{gui}').Execute" in text:
        return text, []
    run = "GuiScope.SetRoot( Player.MakeScope ).End"
    anchor = "blockoverride \"Execute\" { onclick = \"[GetScriptedGui('omni_city_view_plunder_confirm_temple').Execute"
    if text.count(anchor) != 1:
        sys.exit("gui: the temple card has no single plunder button to put the priest's button after. Nothing was changed.")
    end = "\t\t\t\t\t\t}\n"
    at = text.index("\n" + end, text.index(anchor)) + 1 + len(end)
    t = "\t" * 6
    panel = (
        f"{t}widget = {{\n"
        f"{t}\tsize = {{ 300 44 }}\n"
        f"{t}\tvisible = \"[EqualTo_CFixedPoint( Player.MakeScope.Var('omni_city_view_owned').GetValue, '(CFixedPoint)1' )]\"\n"
        f"{t}\ticon = {{ size = {{ 100% 100% }} texture = \"gfx/interface/omniluxia/city_view/stat_card.dds\" spriteType = Corneredtiled spriteborder = {{ 6 6 }} alwaystransparent = yes }}\n"
        f"{t}\tcity_atlas_footer_primary = {{\n"
        f"{t}\t\tposition = {{ 6 6 }} size = {{ 288 32 }}\n"
        f"{t}\t\tenabled = \"[GetScriptedGui('{gui}').IsValid( {run} )]\"\n"
        f"{t}\t\tblockoverride \"Execute\" {{ onclick = \"[GetScriptedGui('{gui}').Execute( {run} )]\" }}\n"
        f"{t}\t\tblockoverride \"Hint\" {{ tooltip = \"[GetScriptedGui('{gui}').BuildTooltip( {run} )]\" }}\n"
        f"{t}\t\tblockoverride \"FooterTypography\" {{ fontsize = 14 }}\n"
        f"{t}\t\tblockoverride \"Label\" {{ text = \"{gui}_btn\" }}\n"
        f"{t}\t}}\n"
        f"{t}}}\n"
    )
    return text[:at] + panel + text[at:], ["temple priest"]


def resume_line(focus, work):
    return (
        f"\t\telse_if = {{ limit = {{ var:omni_city_view_return = {focus} has_variable = omni_city_view_lot_{work} "
        f"NOT = {{ var:omni_city_view_lot_{work} = 0 }} }} set_variable = {{ name = omni_city_view_focus value = {focus} }} "
        f"omni_city_view_aim_{work} = yes }}\n"
    )


def patch_resume(text):
    if text.count(RESUME_ANCHOR) != 1:
        sys.exit("destinations: omni_city_view_resume no longer has the gate line this script expects. Nothing was changed.")
    block = RESUME_COMMENT + "".join(resume_line(focus, work) for focus, work in RESUME_ORDER)
    anchor_end = text.index("\n", text.index(RESUME_ANCHOR)) + 1
    if text.startswith(block, anchor_end):
        return text, []
    added = [work for focus, work in RESUME_ORDER if resume_line(focus, work) not in text]
    # Take out any of this script's own lines, then write the whole block back in order after the gate line.
    for line in [RESUME_COMMENT] + [resume_line(focus, work) for focus, work in RESUME_ORDER]:
        text = text.replace(line, "")
    # A return line that build.py writes itself one day wins over ours.
    own = [(f, w) for f, w in RESUME_ORDER if f"var:omni_city_view_return = {f} " not in text]
    added = [w for f, w in own if w in added]
    block = RESUME_COMMENT + "".join(resume_line(f, w) for f, w in own) if own else ""
    anchor_end = text.index("\n", text.index(RESUME_ANCHOR)) + 1
    return text[:anchor_end] + block + text[anchor_end:], added


def main():
    root = find_root()
    gui_path = os.path.join(root, "gui", "omni_city_view.gui")
    dest_path = os.path.join(root, "common", "scripted_effects", "omni_city_view_destinations.txt")
    gui, gui_bom, gui_crlf = read(gui_path)
    dest, dest_bom, dest_crlf = read(dest_path)
    new_gui, gui_added = patch_gui(gui)
    new_gui, priest_added = patch_consecrate(new_gui)
    gui_added += priest_added
    new_dest, dest_added = patch_resume(dest)
    # Both files are checked before either is written, so a failure leaves both untouched.
    if new_gui != gui:
        write(gui_path, new_gui, gui_bom, gui_crlf)
    if new_dest != dest:
        write(dest_path, new_dest, dest_bom, dest_crlf)
    print("Buttons added: " + (", ".join(gui_added) if gui_added else "none, all were already there"))
    print("Return lines added: " + (", ".join(dest_added) if dest_added else "none, all were already there"))


if __name__ == "__main__":
    main()
