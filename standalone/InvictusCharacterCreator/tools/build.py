"""Build the standalone creator against installed Invictus and vanilla data.
Usage: python tools/build.py --invictus PATH --game PATH
"""
from pathlib import Path
import argparse
import json
import re
import creator_helpers as h
from char_creator_shared import (HOUSEHOLD_TOOLTIPS, BACKGROUNDS, background_effect, background_tooltip,
                                 CHARACTER_TEMPLATES, build_template_scripts, template_tooltip,
                                 build_randomizer_scripts, RANDOMIZE_TOOLTIP, title_case_label)

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument('--invictus', type=Path, required=True)
ap.add_argument('--game', type=Path, required=True)
args = ap.parse_args()

def read(p):
    return p.read_text(encoding='utf-8-sig')

def blocks(text):
    # Ignore comments and quoted strings while balancing braces.
    tokens = list(re.finditer(r'"(?:\\.|[^"\\])*"|#[^\n]*|[{}]|[A-Za-z0-9_.-]+|=', text))
    depth = 0
    start = None
    key = None
    for i, t in enumerate(tokens):
        v = t.group()
        if v.startswith(('#', '"')):
            continue
        if v == '{':
            if depth == 0 and i >= 2 and tokens[i-1].group() == '=':
                key = tokens[i-2].group(); start = t.end()
            depth += 1
        elif v == '}':
            depth -= 1
            if depth == 0 and key is not None:
                yield key, text[start:t.start()]
                key = None

def merged(folder):
    files = {}
    for base in (args.game, args.invictus):
        files.update({p.name:p for p in sorted((base/folder).glob('*.txt'))})
    result = {}
    for p in files.values():
        result.update(dict(blocks(read(p))))
    return result

loc = {}
for base in (args.game, args.invictus):
    for p in sorted((base/'localization/english').rglob('*.yml')):
        for k,v in re.findall(r'^\s*([^\s:#]+):\d*\s+"(.*)"', read(p), re.M):
            loc[k] = v

def label(key):
    value = loc.get(key, key.replace('_',' ').title())
    return re.sub(r'\$([^$]+)\$', lambda m:loc.get(m[1],m[1]), value)

def names(body, gender, fallback=''):
    m = re.search(r'\b'+gender+r'_names\s*=\s*\{([^}]*)}', body)
    if not m:
        return names(fallback,gender) if fallback else []
    text = re.sub(r'#[^\n]*','',m[1])
    return list(dict.fromkeys(a or b for a,b in re.findall(r'"([^"]+)"|([^\s]+)',text)))[:70]

h.RACES=[]; h.RACE_SUBCULTURES={}; h.RACE_NAMES={}
for group, body in sorted(merged('common/cultures').items()):
    culture_block = dict(blocks(body)).get('culture','')
    for culture, detail in blocks(culture_block):
        idx=len(h.RACES)+1
        males=names(detail,'male',body); females=names(detail,'female',body)
        if not males or not females:
            raise ValueError('Missing inherited name pool: '+culture)
        h.RACES.append((idx,'',0,label(culture),'',group))
        h.RACE_SUBCULTURES[idx]=[culture]
        h.RACE_NAMES[idx]=(males,females)
assert h.RACES, 'No Invictus cultures found'
h.RELIGIONS=[(i,k,label(k)) for i,k in enumerate(sorted(merged('common/religions')),1)]
traits=merged('common/traits')
governments=merged('common/governments')
coruler_governments=[key for key,body in governments.items() if re.search(r'\bhas_co_ruler\s*=\s*yes\b',body)]
h.TRAITS=[(k,l,c,cat,[o for o in opp if o in traits],g) for k,l,c,cat,opp,g in h.TRAITS if k in traits and cat in ('personality','military','congenital')]
for k,l,c,cat,opp,g in list(h.TRAITS):
    # Use Invictus opposites rather than the fantasy mod's trait relationships.
    actual=dict(blocks(traits[k])).get('opposites','')
    if actual:
        h.TRAITS[h.TRAITS.index((k,l,c,cat,opp,g))]=(k,l,c,cat,re.findall(r'\b[a-zA-Z_]\w*\b',actual),g)
h.EQUIPMENT=[];h.SPELLS=[]
h.NICKNAMES=[(i,'icc_nickname_'+str(i),name) for i,(_,key,name) in enumerate(h.NICKNAMES[:12],1)]
gene_text='\n'.join(read(p) for base in (args.game,args.invictus) for p in (base/'common/genes').glob('*.txt'))
for setting in ('HAIRSTYLE_PRESETS','BEARD_PRESETS','CLOTHES_PRESETS','CLOAK_PRESETS'):
    presets=[x for x in getattr(h,setting) if re.search(r'\b'+re.escape(x[2])+r'\s*=',gene_text)]
    setattr(h,setting,[(i,*x[1:]) for i,x in enumerate(presets,1)])

def strip_blocks(text, predicate):
    return '\n\n'.join(k+' = {\n'+v+'\n}' for k,v in blocks(text) if not predicate(k))+'\n'

def write(rel,text):
    # A separate namespace prevents accidental collisions with the parent mod.
    text=text.replace('omni_cc','ivcc')
    text=text.replace('ivcc_race','ivcc_culture_choice')
    if rel.endswith(('.txt','.gui')):
        # Retain source attribution in the release notes, without stale parent-mod
        # paths, race instructions, or fantasy feature comments in runtime files.
        text='\n'.join(line for line in text.splitlines() if not line.lstrip().startswith('#'))
        text=text.replace('# 0=Unselected (must pick Race to unlock Culture)', '# 0=Country culture fallback')
    p=ROOT/rel;p.parent.mkdir(parents=True,exist_ok=True)
    if rel.endswith(('.txt','.gui')) and rel != 'gui/ingame_topbar.gui':
        depth=0;lines=[]
        for line in text.splitlines():
            structural=re.sub(r'"(?:\\.|[^"\\])*"|#[^\n]*','',line)
            leading=re.match(r'^\s*([}\s]*)',structural)[1].count('}')
            lines.append('\t'*max(0,depth-leading)+line.strip())
            depth+=structural.count('{')-structural.count('}')
        text='\n'.join(lines)+'\n'
    p.write_text(text,encoding='utf-8-sig' if rel.endswith(('.yml','.txt')) else 'utf-8',newline='\n')

values=h.build_script_values()
values=strip_blocks(values,lambda k:any(x in k for x in ('gear','spell','magic','supernatural','bloodline','cost_race')))
values=values.replace('\tadd = omni_cc_cost_race','')
values=re.sub(r'\n\tif = \{\n\t\tlimit = \{ NOR = .*?\n\t}', '',values,flags=re.S)
values='\n'.join(line for line in values.splitlines() if 'omni_rule_' not in line)
write('common/script_values/icc_values.txt',values)
sync=h.build_sync_effects()
sync=sync.replace('name = bald value = 1','name = bald value = yes')
sync=strip_blocks(sync,lambda k:any(x in k for x in ('grant_gear','grant_spells','surprise','archetype')))
sync='\n'.join(line for line in sync.splitlines() if 'has_trait =  ' not in line and 'add_trait =  ' not in line)
write('common/scripted_effects/icc_sync.txt',sync)
write('gfx/portraits/portrait_modifiers/zz_icc_portraits.txt',h.build_portrait_modifiers())
name_effects=h.build_names_effects()
# Reuse the game's existing name localization keys, avoiding tens of thousands
# of redundant keys (and the engine's 32-bit localization key collisions).
name_keys={f'omni_cc_rn_{idx}_{gender}_{i}':name for idx,pools in h.RACE_NAMES.items() for gender,pool in zip(('m','f'),pools) for i,name in enumerate(pool,1)}
name_effects=re.sub(r'"(omni_cc_rn_\d+_[mf]_\d+)"',lambda m:'"'+name_keys[m[1]]+'"',name_effects)
write('common/scripted_effects/icc_names.txt',name_effects)
templates=build_template_scripts(h.TRAITS,h.sgui_block)
write('common/scripted_effects/icc_templates.txt',templates['effects'])
write('events/icc_templates.txt',templates['events'])
randomizer=build_randomizer_scripts(h.TRAITS,h.RACES,h.RACE_SUBCULTURES,h.RELIGIONS,
                                   h.AGE_PRESETS,h.NICKNAMES,h.sgui_block)
write('common/scripted_effects/icc_randomizer.txt',randomizer['effects'])
write('events/icc_randomizer.txt',randomizer['events'])
sgui=h.build_scripted_guis()+'\n'+templates['buttons']+'\n'+randomizer['buttons']
sgui=strip_blocks(sgui,lambda k:any(x in k for x in ('ach_disabled','surprise','arch_')))
sgui=re.sub(r'custom_tooltip = \{ text = omni_cc_tt_over_(?:gear|spell)_budget .*? = yes }','',sgui)
sgui=sgui.replace('custom_tooltip = { text = omni_cc_tt_pick_race var:omni_cc_race >= 1 }','')
sgui=sgui.replace('custom_tooltip = { text = omni_cc_tt_needs_heroic omni_cc_heroic_traits_allowed = yes }','')
sgui=sgui.replace('OR = { omni_cc_is_unlimited = yes omni_cc_points_remaining >= 0 }','omni_cc_points_remaining >= 0')
sgui=sgui.replace('is_valid = { omni_cc_is_open = yes  custom_tooltip', 'is_valid = { omni_cc_can_finalize = yes custom_tooltip',1)
sgui += h.sgui_block('omni_cc_culture_default','omni_cc_is_open = yes','omni_cc_select_country_culture = yes trigger_event = { id = omni_cc_ev.1 }')+'\n'
for key, name, stats, trait in BACKGROUNDS:
    assert trait in traits
    sgui += h.sgui_block('omni_cc_background_'+key,'omni_cc_is_open = yes',background_effect(stats,trait,[t[0] for t in h.TRAITS if t[3]=='personality']))+'\n'
# Name pool and ethnicity must follow a culture change, so every culture respawns the draft.
write('common/scripted_guis/icc_buttons.txt',sgui)

core=read(ROOT/'tools/source/common/scripted_effects/omni_char_creator_effects.txt')
core='\n'.join(line for line in core.splitlines() if not any(x in line for x in ('grant_gear','grant_spells')))
core=core.replace('add_legitimacy = 25','add_legitimacy = 0')
core=re.sub(r'if = \{\s*limit = \{ is_monarchy = yes }\s*add_legitimacy = 0\s*}\s*else_if =', 'if =',core)
core=re.sub(r'\n\t# Flag custom achievements.*?\n\t}\n','\n',core,flags=re.S)
country_culture='omni_cc_select_country_culture = {\n\tset_variable = { name = omni_cc_race value = 0 }\n\tset_variable = { name = omni_cc_culture_idx value = 1 }\n\tset_variable = { name = omni_cc_name_idx value = 1 }\n'
for idx,_,_,_,_,_ in h.RACES:
    country_culture+=f'\tif = {{ limit = {{ culture = culture:{h.RACE_SUBCULTURES[idx][0]} }} set_variable = {{ name = omni_cc_race value = {idx} }} }}\n'
country_culture+='}\n'
core=country_culture+core
start=core.index('omni_cc_init_defaults = {')
end=core.index('\n# Spawns a fresh draft',start)
core=core[:end].rstrip()[:-1]+'\tomni_cc_select_country_culture = yes\n\tif = { limit = { NOT = { current_ruler = { exists = family } } } set_variable = { name = omni_cc_family_mode value = 3 } }\n}\n'+core[end:]
write('common/scripted_effects/icc_lifecycle.txt',core)
events=read(ROOT/'tools/source/events/omni_char_creator_events.txt')
events=strip_blocks(events,lambda k:k in ('omni_cc_ev.14','omni_cc_ev.15'))
events=events.replace('immediate = { omni_cc_finalize = yes }','immediate = { if = { limit = { omni_cc_can_finalize = yes } omni_cc_finalize = yes } }')
events=re.sub(r'while = \{\s*limit = \{ stability < var:omni_cc_saved_stab }\s*add_stability = 1\s*}', '''if = {
limit = { stability < var:omni_cc_saved_stab }
set_variable = { name = omni_cc_stability_delta value = var:omni_cc_saved_stab }
change_variable = { name = omni_cc_stability_delta subtract = stability }
add_stability = var:omni_cc_stability_delta
remove_variable = omni_cc_stability_delta
}''',events)
write('events/icc_events.txt','namespace = omni_cc_ev\n'+events)
write('common/loyalty/icc_loyalty.txt',read(ROOT/'tools/source/common/loyalty/omni_char_creator_loyalty.txt'))
write('common/scripted_triggers/icc_triggers.txt','''
omni_cc_is_open = { has_variable = omni_cc_open has_variable = omni_cc_draft var:omni_cc_draft = { is_alive = yes } }
omni_cc_within_cutoff = { current_date < 451.1.1 }
omni_cc_can_open_ruler_creator = { is_ai = no NOT = { has_variable = omni_cc_open } NOT = { has_variable = omni_cc_ruler_done } omni_cc_within_cutoff = yes exists = current_ruler }
omni_cc_can_open_courtier_creator = { is_ai = no NOT = { has_variable = omni_cc_open } has_variable = omni_cc_ruler_done treasury >= 50 }
omni_cc_can_replace_ruler = { NOT = { has_variable = omni_cc_courtier_mode } }
omni_cc_can_be_coruler = { NOT = { has_variable = omni_cc_courtier_mode } OR = { CORULER_GOVERNMENTS } }
omni_cc_can_finalize = {
is_ai = no
omni_cc_is_open = yes
omni_cc_points_remaining >= 0
OR = { NOT = { has_variable = omni_cc_courtier_mode } treasury >= 50 }
OR = {
    AND = { var:omni_cc_role = 1 omni_cc_can_replace_ruler = yes exists = current_ruler }
    AND = { var:omni_cc_role = 2 omni_cc_can_be_coruler = yes }
    var:omni_cc_role = 3
}
OR = { NOT = { var:omni_cc_family_mode = 1 } current_ruler = { exists = family } }
}
'''.replace('CORULER_GOVERNMENTS',' '.join('government = '+k for k in coruler_governments)))
write('decisions/icc_decisions.txt','''country_decisions = {
omni_cc_open_ruler_decision = {
potential = { is_ai = no NOT = { has_variable = omni_cc_ruler_done } omni_cc_within_cutoff = yes }
allow = { omni_cc_can_open_ruler_creator = yes }
effect = { hidden_effect = { omni_cc_open_ruler = yes } }
ai_will_do = { base = 0 }
}
omni_cc_open_courtier_decision = {
potential = { is_ai = no has_variable = omni_cc_ruler_done }
allow = { omni_cc_can_open_courtier_creator = yes }
effect = { hidden_effect = { omni_cc_open_courtier = yes } }
ai_will_do = { base = 0 }
}
}''')

L={}
# Match vanilla text_button_square: four 200px states in an 800x200 atlas.
# yellow_button_color_200fs is an icon colour strip, not a button-state atlas.
BUTTON_STYLE = ('texture = "gfx/interface/base_parts/button_color_400fs.dds" '
                'spriteType = Corneredtiled spriteborder = { 200 200 } '
                'gfxtype = framedbuttongfx framesize = { 200 200 } '
                'upframe = 1 overframe = 2 downframe = 3 disableframe = 4')
def text(x,y,w,key,value):
    if key.startswith(('icc_section_', 'icc_cat_', 'icc_app_')) or key in ('icc_templates_heading', 'icc_budget'):
        value=title_case_label(value)
    L[key]=value
    return f'textbox = {{ position = {{ {x} {y} }} size = {{ {w} 28 }} using = BaseFontM fontsize = 15 align = left|vcenter text = "{key}" alwaystransparent = yes }}'

def button(x,y,w,sg,key,value,selected=None,tip=None):
    value=title_case_label(value)
    L[key]=value
    tt=''
    if tip:
        L[key+'_tt']=tip;tt=f' tooltip = "{key}_tt"'
    select=''
    if selected:
        select=f'textbox = {{ position = {{ 2 0 }} size = {{ 12 30 }} using = BaseFontM text = "icc_selected" visible = "{selected}" alwaystransparent = yes }}'
    return f'''button = {{ position = {{ {x} {y} }} size = {{ {w} 30 }} {BUTTON_STYLE}
datacontext = "[GetScriptedGui('{sg}')]"
enabled = "[ScriptedGui.IsValid( GuiScope.SetRoot( Player.MakeScope ).End )]"
onclick = "[ScriptedGui.Execute( GuiScope.SetRoot( Player.MakeScope ).End )]"{tt}
textbox = {{ position = {{ 12 0 }} size = {{ {w-16} 30 }} using = BaseFontM fontsize = 13 fontsize_min = 10 align = center|vcenter elide = right text = "{key}" alwaystransparent = yes }} {select} }}'''

def selected(var,n):
    return f"[EqualTo_CFixedPoint( Player.MakeScope.Var('{var}').GetValue, '(CFixedPoint){n}' )]"

def local_button(x,y,w,key,value,action):
    value=title_case_label(value)
    L[key]=value
    return f'''button = {{ position = {{ {x} {y} }} size = {{ {w} 30 }} {BUTTON_STYLE}
onclick = "[{action}]"
textbox = {{ using = BaseFontM size = {{ 100% 100% }} align = center text = "{key}" }} }}'''

panes=[]
def pane(n,items,height):
    panes.append(f'''widget = {{ position = {{ 320 100 }} size = {{ 750 560 }} visible = "[GetVariableSystem.HasValue('icc_tab', '{n}')]"
scrollarea = {{ size = {{ 750 560 }} scrollbarpolicy_horizontal = always_off scrollbar_vertical = {{ using = VerticalScrollBar }}
scrollwidget = {{ widget = {{ size = {{ 730 {height} }} {' '.join(items)} }} }} }} }}''')

items=[];y=0
for title,options in [
    ('Role',[('role_1','Ruler',1),('role_2','Co-ruler',2),('role_3','Courtier',3)]),
    ('Family placement',[('fam_1',"Ruler's family",1),('fam_2','New great family',2),('fam_3','Minor character',3)]),
    ('Displaced ruler',[('old_1','Retain at court',1),('old_2','Retire quietly',2)])]:
    items.append(text(0,y,720,'icc_section_'+title.replace(' ','_'),'#Y '+title+'#!'));y+=32
    for j,(action,name,n) in enumerate(options):
        var={'Role':'omni_cc_role','Family placement':'omni_cc_family_mode','Displaced ruler':'omni_cc_old_ruler_mode'}[title]
        tips={'role_1':'#Y Ruler#!\\nReplaces the current ruler on finalization.\\nYour laws and government continue to govern succession.', 'role_2':'#Y Co-ruler#!\\nAvailable only under governments that support a second ruler, including appropriate Invictus monarchies.\\n#G Leaves the principal ruler in place.#!', 'role_3':'#Y Courtier#!\\nCreates a court character without replacing a ruler.\\nLater courtier creation costs #R 50 treasury gold#!.', 'fam_1':"#Y Ruler's family#!\\n#G Joins the existing ruler's family.#!\\nUses that family's surname and membership; does not create a parent or sibling relationship.", 'fam_2':'#Y New great family#!\\n#G Founds a new great family#! with your character as its founding member.\\nExisting great families remain in the country.', 'fam_3':'#Y Minor character#!\\nBegins #Y outside the great families#!.\\nCan later join or found a family through normal gameplay.', 'old_1':'#Y Retain at court#!\\nThe former ruler remains #G alive and available#! in your court.', 'old_2':'#Y Retire quietly#!\\n#R Removes the former ruler by death.#!\\nTheir existing family and relatives remain.'}
        items.append(button(j*240,y,232,'omni_cc_btn_'+action,'icc_'+action,name,selected(var,n),tips.get(action)))
    y+=40
items.append(text(0,y,720,'icc_age',"#Y Age#!: [Player.MakeScope.GetVariable('omni_cc_draft').GetCharacter.GetAge]") );y+=32
items += [button(0,y,110,'omni_cc_btn_age_prev','icc_younger','Younger'),button(120,y,110,'omni_cc_btn_age_next','icc_older','Older'),button(250,y,180,'omni_cc_btn_male','icc_male','Male',selected('omni_cc_female',0)),button(440,y,180,'omni_cc_btn_female','icc_female','Female',selected('omni_cc_female',1))];y+=42
for action,name,var,cost,tip in [
 ('married','Starting spouse','married',15,'Creates an adult spouse of the same culture and religion.\\n#G Marries your character when finalized.#!'),
 ('wealthy','Wealthy','wealthy',20,'#G +200 personal gold#! when finalized.'),
 ('beloved','Popular','beloved',25,'#G +25 popularity#! when finalized.'),
 ('renowned','Prominent','renowned',20,'#G +25 prominence#! when finalized.'),
 ('companion','Loyal companion','companion',55,'Creates a #G loyal friend#! at court.'),
 ('nemesis','Bitter rival','nemesis',-15,'Creates a #R capable rival#! at court.')]:
    items.append(button(0,y,700,'omni_cc_btn_'+action,'icc_'+action,name,selected('omni_cc_'+var,1),f'#Y {name}#!\\n{tip}\\n'+(f'#R Cost: {cost} points#!' if cost>=0 else f'#G Refund: {-cost} points#!')));y+=36
for var,name in [('sons','Sons'),('daughters','Daughters')]:
    items.append(text(0,y,380,'icc_'+var,f"#Y {name}#!: [Player.MakeScope.Var('omni_cc_{var}').GetValue|0]"))
    tip=f'#Y Starting {name.lower()}#!\\nCreates up to two young children with your culture and religion.\\n#G Your character is recorded as their parent.#!\\nChildren join your family if you have one.\\n#R Cost: 15 points per child#!\\nThey are not guaranteed a succession position.'
    items += [button(400,y,100,'omni_cc_btn_'+var+'_dec','icc_'+var+'_less','Fewer',tip=tip),button(510,y,100,'omni_cc_btn_'+var+'_inc','icc_'+var+'_more','More',tip=tip)];y+=38
pane(0,items,y+10)
items=[button(0,0,720,'omni_cc_culture_default','icc_country_culture','Use country culture and names',tip='#Y Country culture#!\\nSelects your country’s current culture and enables its name controls. Selecting another culture regenerates the draft character.')]
groups=sorted({r[5] for r in h.RACES},key=lambda g:(g!='latin',label(g)))
max_height=0
for page,group in enumerate(groups):
    cultures=[r for r in h.RACES if r[5]==group]
    group_items=[local_button(0,42,130,'icc_group_previous','Previous group',f"GetVariableSystem.Set('icc_culture_group', '{(page-1)%len(groups)}')"),
        text(142,42,430,'icc_group_'+str(page),f'#Y {label(group)}#! — {page+1}/{len(groups)}'),
        local_button(590,42,130,'icc_group_next','Next group',f"GetVariableSystem.Set('icc_culture_group', '{(page+1)%len(groups)}')")]
    for j,(idx,_,_,name,_,_) in enumerate(cultures):
        group_items.append(button(j%3*240,82+j//3*36,232,'omni_cc_race_'+str(idx),'icc_nationality_'+str(idx),name,selected('omni_cc_race',idx),f'#Y {name}#!\\nCulture group: #G {label(group)}#!\\nUses this culture’s names and natural portrait appearance.'))
    height=130+(len(cultures)+2)//3*36
    max_height=max(max_height,height)
    visible=f"GetVariableSystem.HasValue('icc_culture_group', '{page}')"
    if page==0:visible=f"Or( Not(GetVariableSystem.Exists('icc_culture_group')), {visible} )"
    items.append(f'widget = {{ size = {{ 730 {height} }} visible = "[{visible}]" '+ '\n'.join(group_items)+' }')
pane(1,items,max_height)
items=[button(0,0,700,'omni_cc_rel_0','icc_religion_default','Country religion',selected('omni_cc_religion',0))]
for j,(idx,key,name) in enumerate(h.RELIGIONS):
    items.append(button(j%3*240,40+j//3*36,232,'omni_cc_rel_'+str(idx),'icc_religion_'+str(idx),name,selected('omni_cc_religion',idx),f'#Y {name}#!\\nSets the character’s faith. The state religion changes only if you select Adopt faith.'))
yy=80+(len(h.RELIGIONS)+2)//3*36
items.append(button(0,yy,700,'omni_cc_btn_convert_realm','icc_convert','Adopt selected faith as state religion',selected('omni_cc_convert_realm',1),'#Y Adopt faith#!\\nAvailable when creating a ruler with a selected religion.\\n#G Changes the state religion#! on finalization.\\n#R Cost: 50 points#!'))
pane(2,items,yy+50)
items=[];y=0
for j,(key,name,stats,trait) in enumerate(BACKGROUNDS):
    items.append(button(j%2*360,j//2*36,350,'omni_cc_background_'+key,'icc_background_'+key,name,tip=background_tooltip(name,stats,trait)))
y=80
for cat,heading in [('personality','Personality — up to 3'),('military','Distinction — choose 1'),('congenital','Constitution — up to 2')]:
    items.append(text(0,y,720,'icc_cat_'+cat,'#Y '+heading+'#!'));y+=34
    ts=[t for t in h.TRAITS if t[3]==cat]
    for j,(key,name,cost,_,opp,_) in enumerate(ts):
        tip=f'#Y {label(key)}#!\\n'+('#R Cost: '+str(cost)+' points#!' if cost>=0 else '#G Refund: '+str(-cost)+' points#!')
        desc=loc.get(key+'_desc','')
        if desc: tip+='\\n'+desc
        items.append(button(j%3*240,y+j//3*36,232,'omni_cc_trait_'+key,'icc_trait_'+key,label(key),f"[Player.MakeScope.Var('omni_cc_t_{key}').IsSet]",tip))
    y+=(len(ts)+2)//3*36+12
pane(3,items,y)
items=[];y=0
for cname,setting in [('skin','SKIN_PRESETS'),('hair_color','HAIR_COLOR_PRESETS'),('eye_color','EYE_COLOR_PRESETS'),('hairstyle','HAIRSTYLE_PRESETS'),('beard','BEARD_PRESETS'),('clothes','CLOTHES_PRESETS'),('cloak','CLOAK_PRESETS')]:
    options=getattr(h,setting)
    items.append(text(0,y,300,'icc_app_'+cname,'#Y '+cname.replace('_',' ').title()+'#!'))
    items.append(text(305,y,160,'icc_appval_'+cname,f"[Player.MakeScope.Var('omni_cc_{cname}').GetValue|0]"))
    tip='#Y '+cname.replace('_',' ').title()+'#!\\n0: Natural / culture default\\n'+'\\n'.join(str(i)+': '+name for i,name,*_ in options)
    items += [button(470,y,100,'omni_cc_app_'+cname+'_prev','icc_app_prev_'+cname,'Previous',tip=tip),button(580,y,100,'omni_cc_app_'+cname+'_next','icc_app_next_'+cname,'Next',tip=tip)];y+=38
items.append(button(0,y,700,'omni_cc_app_reset','icc_app_reset','Restore natural appearance'));y+=45
items.append(button(0,y,700,'omni_cc_nick_clear','icc_nick_clear','No nickname'));y+=38
for j,(idx,key,name) in enumerate(h.NICKNAMES):
    L[key]=name
    items.append(button(j%3*240,y+j//3*36,232,'omni_cc_nick_'+str(idx),'icc_nick_'+str(idx),name,selected('omni_cc_nickname',idx)))
pane(4,items,y+180)

items=[text(0,0,720,'icc_templates_heading','#Y Ready-made character templates#!'),
       text(0,32,720,'icc_templates_help','Choose a build, then adjust any of its settings.')]
trait_labels={t[0]:label(t[0]) for t in h.TRAITS}
for i,template in enumerate(CHARACTER_TEMPLATES):
    x,y=(i%2)*360,80+(i//2)*134
    key='icc_template_'+template['key']
    items.append(button(x,y,350,'omni_cc_btn_template_'+template['key'],key,template['name'],
                        tip=template_tooltip(template,trait_labels)))
    L[key+'_summary']='#G Age '+str(template['age'])+' | '+' / '.join(map(str,template['stats']))+'#!\\n'+template['description']
    items.append(f'textbox = {{ position = {{ {x+6} {y+38} }} size = {{ 338 78 }} using = BaseFontM fontsize = 13 multiline = yes text = "{key}_summary" alwaystransparent = yes }}')
pane(5,items,630)

left=[text(20,25,1040,'icc_title',"#Y Zorgo's Character Creator#!"),text(20,365,280,'icc_name',"[Player.MakeScope.GetVariable('omni_cc_draft').GetCharacter.GetNameWithNoTooltip]")]
left.append('''widget = { position = { 45 95 } size = { 230 260 } datacontext = "[Player.MakeScope.GetVariable('omni_cc_draft').GetCharacter]"
portrait_button = { using = pt_button_large blockoverride "PortraitSize" { size = { 200 250 } } portrait_texture = "[Character.GetPortrait('default', 'looking_right')]" } }''')
for j,stat in enumerate(('martial','finesse','charisma','zeal')):
    yy=405+j*38
    left.append(text(20,yy,175,'icc_stat_'+stat,f"#Y {stat.title()}#!: [Player.MakeScope.Var('omni_cc_{stat}').GetValue|0]"))
    left += [button(200,yy,44,'omni_cc_stat_'+stat+'_dec','icc_minus','−'),button(250,yy,44,'omni_cc_stat_'+stat+'_inc','icc_plus','+')]
left.append(text(20,565,280,'icc_budget',"#Y Points left#!: [GuiScope.SetRoot( Player.MakeScope ).ScriptValue('omni_cc_points_remaining')|0]"))
left += [button(20,605,130,'omni_cc_btn_roll_face','icc_roll_face','Randomize face'),button(160,605,130,'omni_cc_btn_roll_name','icc_roll_name','Randomize name'),button(20,685,150,'omni_cc_btn_reset','icc_reset','Reset'),button(180,685,150,'omni_cc_btn_cancel','icc_cancel','Cancel'),button(840,685,220,'omni_cc_btn_finalize','icc_finalize','#Y Create character#!',tip='#Y Finalize character#!\\nApplies the chosen role and family, creates selected relatives, and spends the selected point budget.\\n#R Ruler creation is available once per country.#!')]
left += [button(20,645,130,'omni_cc_btn_name_prev','icc_prev_name','Previous name'),button(160,645,130,'omni_cc_btn_name_next','icc_next_name','Next name')]
left.append(button(350,685,200,'omni_cc_btn_randomize','icc_randomize','#Y Randomize#!',tip=RANDOMIZE_TOOLTIP))
tabs=[]
for n,name in enumerate(('Household','Culture','Religion','Traits','Appearance','Templates')):
    L['icc_tab_'+str(n)]=name
    tabs.append(f'''button = {{ {BUTTON_STYLE} position = {{ {320+n*125} 60 }} size = {{ 119 30 }} onclick = "[GetVariableSystem.Set('icc_tab', '{n}')]" textbox = {{ using = BaseFontM fontsize = 13 fontsize_min = 10 size = {{ 100% 100% }} align = center text = "icc_tab_{n}" }} }}''')
gui='''types InvictusCharacterCreator { type icc_window = base_window {
name = "icc_window" size = { 1090 740 } movable = yes allow_outside = yes
visible = "[And( Player.Exists, Player.MakeScope.Var('omni_cc_open').IsSet )]"
icon = { size = { 100% 100% } texture = "gfx/interface/base_parts/background_black_texture.dds" spriteType = Corneredtiled spriteborder = { 12 12 } alwaystransparent = yes }
'''+ '\n'.join(left+tabs+panes)+'\n}\n}'
write('gui/icc_creator.gui',gui)
# Keep only buttons actually exposed by this version. No hidden race, magic,
# equipment, or obsolete template controls are shipped in its script registry.
used_guis=set(re.findall(r"GetScriptedGui\('([^']+)'\)",gui))
sgui=strip_blocks(sgui,lambda key:key not in used_guis)
write('common/scripted_guis/icc_buttons.txt',sgui)
# Seed client-local tab state when opening; no global GUI state in multiplayer.
gui=gui.replace('visible = "[GetVariableSystem.HasValue(\'icc_tab\', \'0\')]"','visible = "[Or( Not(GetVariableSystem.Exists(\'icc_tab\')), GetVariableSystem.HasValue(\'icc_tab\', \'0\') )]"')
gui=re.sub(r"Player.MakeScope.Var\('([^']+)'\).IsSet",r"EqualTo_CFixedPoint( Player.MakeScope.Var('\1').GetValue, '(CFixedPoint)1' )",gui)
write('gui/icc_creator.gui',gui)
topbar=args.invictus/'gui/ingame_topbar.gui'
if not topbar.exists(): topbar=args.game/'gui/ingame_topbar.gui'
base=read(topbar)
marker='\t\t\tname = "pause visuals"'
pos=base.index('\t\twindow = {\n'+marker)
base=base[:pos]+'\n icc_window = { parentanchor = center widgetanchor = center layer = top }\n'+base[pos:]
write('gui/ingame_topbar.gui',base)
L.update({
 'icc_selected':'#G •#!',
 'omni_cc_open_ruler_decision':'Create a custom ruler',
 'omni_cc_open_ruler_decision_desc':'#Y Character Creator#!\\nDesign a ruler, co-ruler, or courtier before 451 AUC. Ruler creation is available once per country. The budget is #G 400 points#!.',
 'omni_cc_open_courtier_decision':'Create a custom courtier',
 'omni_cc_open_courtier_decision_desc':'#Y Character Creator#!\\nDesign an additional courtier.\\n#R Cost: 50 treasury gold#!, paid only on finalization.',
 'omni_cc_tt_over_budget':'#R Your character exceeds the point budget.#!',
 'omni_cc_finalize_tt':'#Y Create your custom character#!',
 'omni_cc_tt_cap_personality':'#Y Maximum: 3 personality traits.#!',
 'omni_cc_tt_cap_congenital':'#Y Maximum: 2 constitution traits.#!',
})
for key,source in [('icc_fam_1_tt','omni_cc_fam_1_tt'),('icc_fam_2_tt','omni_cc_fam_2_tt'),('icc_fam_3_tt','omni_cc_fam_3_tt'),('icc_married_tt','omni_cc_married_tt'),('icc_sons_less_tt','omni_cc_sons_tt'),('icc_sons_more_tt','omni_cc_sons_tt'),('icc_daughters_less_tt','omni_cc_daughters_tt'),('icc_daughters_more_tt','omni_cc_daughters_tt')]:
    L[key]=HOUSEHOLD_TOOLTIPS[source]
write('localization/english/icc_l_english.yml','l_english:\n'+'\n'.join(' '+k+':0 "'+v.replace('"',r'\"')+'"' for k,v in L.items())+'\n')
write('descriptor.mod','''version="1.0.0"
tags={ "Gameplay" "Utilities" }
name="Zorgo's Character Creator"
supported_version="2.0.*"
dependencies={ "Imperator: Invictus" }
picture="thumbnail.png"
''')
manifest={'cultures':len(h.RACES),'culture_groups':len(groups),'religions':len(h.RELIGIONS),'traits':len(h.TRAITS),'templates':[t['name'] for t in CHARACTER_TEMPLATES],'coruler_governments':coruler_governments,'invictus_version':read(args.invictus/'descriptor.mod'),'gui_baseline':str(topbar),'appearance':{k:len(getattr(h,k)) for k in ('HAIRSTYLE_PRESETS','BEARD_PRESETS','CLOTHES_PRESETS','CLOAK_PRESETS')}}
write('BUILD.json',json.dumps(manifest,indent=2))
print(json.dumps(manifest,indent=2))
