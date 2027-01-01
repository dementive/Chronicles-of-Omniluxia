"""Static release checks; does not replace an in-game test."""
from pathlib import Path
import argparse
import re
import json
import struct
from collections import Counter

ap=argparse.ArgumentParser()
ap.add_argument('--game',type=Path,required=True)
ap.add_argument('--invictus',type=Path,required=True)
a=ap.parse_args()
root=Path(__file__).resolve().parent.parent
files=[p for folder in ('common','decisions','events','gfx','gui','localization') for p in (root/folder).rglob('*') if p.suffix in ('.txt','.gui','.yml')]
errors=[]
def check(ok,message):
    if not ok: errors.append(message)

def clean(text):
    return re.sub(r'"(?:\\.|[^"\\])*"|#[^\n]*', '',text)

contents={p:p.read_text(encoding='utf-8-sig') for p in files}
for p,t in contents.items():
    if p.suffix=='.yml': continue
    depth=0
    for c in clean(t):
        depth+=(c=='{')-(c=='}')
        check(depth>=0,f'{p.name}: unexpected closing brace')
    check(depth==0,f'{p.name}: unbalanced braces')
    check(not re.search(r'\b(?:give_character_an_item|omni_learn_spell|recalculate_character_magic_vars|human_trait|mage_trait|omni_rule_\w+|omni_cc\w*|ivcc_\w*(?:gear|spell|magic)\w*)\b',clean(t)),f'{p.name}: parent-mod dependency')

text='\n'.join(contents.values())
definitions=re.findall(r'^\s*(ivcc\w+)\s*=\s*\{',text,re.M)
# Variables and nested invocations are intentionally not treated as definitions.
defined=set(re.findall(r'^(ivcc\w+)\s*=\s*\{',text,re.M))
for ref in set(re.findall(r'\b(?:value|add|subtract|min|max)\s*=\s*(ivcc\w+)',text)):
    check(ref in defined,'Undefined script arithmetic value: '+ref)
for ref in set(re.findall(r'(?<![:\w])(ivcc\w+)\s*=\s*yes\b',clean(text))):
    check(ref in defined,'Undefined custom trigger/effect: '+ref)
for name in set(re.findall(r"GetScriptedGui\('([^']+)'\)",text)):
    check(name in defined,'Undefined scripted GUI: '+name)
for name in set(re.findall(r"ScriptValue\('([^']+)'\)",text)):
    check(name in defined,'Undefined script value: '+name)
for name in set(re.findall(r'\bid\s*=\s*(ivcc_[a-z_]+\.\d+)',text)):
    check(bool(re.search(r'^'+re.escape(name)+r'\s*=\s*\{',text,re.M)),'Undefined event: '+name)
loc={}
for p,t in contents.items():
    if p.suffix=='.yml':
        check(p.read_bytes().startswith(b'\xef\xbb\xbf'),str(p)+': missing localization BOM')
        keys=re.findall(r'^\s+([^\s:]+):',t,re.M)
        check(len(keys)==len(set(keys)),p.name+': duplicate localization')
        loc.update({k:True for k in keys})
for p,t in contents.items():
    if p.suffix!='.gui':continue
    for key in re.findall(r'\b(?:text|tooltip)\s*=\s*"((?:icc|ivcc)_\w+)"',t):
        check(key in loc,'Undefined localization: '+key)
    for asset in re.findall(r'texture\s*=\s*"([^"]+)"',t):
        if asset.startswith('['): continue
        check(any((base/asset).exists() for base in (root,a.invictus,a.game)),'Missing texture: '+asset)
    check('default_button' not in t and 'GetVariableSystem.IsValue' not in t,'Unverified GUI API: '+p.name)
for p in (root/'common/scripted_effects').glob('*.txt'):
    t=p.read_text(encoding='utf-8-sig')
    for trait in re.findall(r'\b(?:add_trait|remove_trait|has_trait)\s*=\s*(\w+)',t):
        traitfiles=[q for base in (a.game,a.invictus) for q in (base/'common/traits').glob('*.txt')]
        check(any(re.search(r'^'+re.escape(trait)+r'\s*=\s*\{',q.read_text(encoding='utf-8-sig'),re.M) for q in traitfiles),'Unknown trait: '+trait)
check('remote_file_id' not in (root/'descriptor.mod').read_text(),'Existing Workshop ID must not be reused')
check((root/'thumbnail.png').exists(),'Missing Workshop thumbnail')
manifest=json.loads((root/'BUILD.json').read_text())
sync=(root/'common/scripted_effects/icc_sync.txt').read_text(encoding='utf-8-sig')
core=(root/'common/scripted_effects/icc_lifecycle.txt').read_text(encoding='utf-8-sig')
gui=(root/'gui/icc_creator.gui').read_text(encoding='utf-8-sig')
check('yellow_button_color_200fs.dds' not in gui,'Creator buttons use the icon colour strip')
button_texture=a.game/'gfx/interface/base_parts/button_color_400fs.dds'
header=button_texture.read_bytes()[:128]
height,width=struct.unpack_from('<II',header,12)
check(header[:4]==b'DDS ' and (width,height)==(800,200),'Unexpected native button atlas dimensions')
styles=re.findall(r'texture = "gfx/interface/base_parts/button_color_400fs.dds"[^\n]*',gui)
check(bool(styles) and all('framesize = { 200 200 }' in s for s in styles),'Button states do not match their texture atlas')
scripts=(root/'common/scripted_guis/icc_buttons.txt').read_text(encoding='utf-8-sig')
events=(root/'events/icc_events.txt').read_text(encoding='utf-8-sig')
choices=set(re.findall(r'^ivcc_culture_choice_(\d+)\s*=',scripts,re.M))
check(len(choices)==manifest['cultures'],'Missing culture selector buttons')
check(len(re.findall(r'limit = \{ culture = culture:',core))==manifest['cultures'],'Country culture resolution is incomplete')
check('ivcc_select_country_culture = yes' in core.split('ivcc_init_defaults = {',1)[1].split('ivcc_respawn_draft = {',1)[0],'Default culture is not initialized')
check('current_ruler = { exists = family }' in core.split('ivcc_init_defaults = {',1)[1].split('ivcc_respawn_draft = {',1)[0],'Missing fallback for rulers without families')
check('ivcc_can_finalize = yes' in scripts,'Finalization does not recheck role and treasury')
check('while =' not in events,'Stability restore still contains an unbounded loop')
check('change_variable = { name = ivcc_stability_delta subtract = stability }' in events,'Missing precise stability adjustment')
check('is_republic = yes' not in (root/'common/scripted_triggers/icc_triggers.txt').read_text(encoding='utf-8-sig'),'Co-ruler availability still assumes all republics support it')
check(set(re.findall(r'^ivcc\w+\s*=',scripts,re.M))=={n+' =' for n in set(re.findall(r"GetScriptedGui\('([^']+)'\)",gui))},'Unused or missing scripted GUI controls')
check('Omniluxia' not in (root/'descriptor.mod').read_text(),'Descriptor depends on parent mod')
check(not re.search(r'ivcc_\w*(?:race|heroic|achievements)\w*',clean(text)),'Unused fantasy-era settings remain')
randomizer=(root/'common/scripted_effects/icc_randomizer.txt').read_text(encoding='utf-8-sig')
check("GetScriptedGui('ivcc_btn_randomize')" in gui,'Missing full-character Randomize button')
check('ivcc_randomize_character = {' in randomizer,'Missing full-character randomizer effect')
check('while =' not in randomizer,'Character randomization must be bounded')
check('ivcc_points_remaining >= 0' in randomizer,'Randomizer does not check the point budget')
for field in ('role','family_mode','old_ruler_mode','courtier_mode','ruler_done','draft'):
    check(not re.search(r'name = ivcc_'+field+r'\s',randomizer),'Randomizer changes protected session setting: '+field)
for p in files:
    if p.is_relative_to(root/'localization'):continue
    for asset in re.findall(r'"((?:gfx|fonts|sound|music)/[^\"]+)"',contents[p]):
        if asset.endswith('.shader'): continue # compiled engine shaders are not loose game files
        check(any((base/asset).exists() for base in (root,a.invictus,a.game)),'Missing referenced asset: '+asset)
if errors:
    raise SystemExit('\n'.join(sorted(set(errors))))
print(f'PASS: {len(files)} runtime text files; balanced syntax, GUI/event/value references, localization, textures, traits, namespaces, and release metadata.')
