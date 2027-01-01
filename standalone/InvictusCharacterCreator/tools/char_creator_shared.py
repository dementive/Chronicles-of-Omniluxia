"""Features shared by the Omniluxia and standalone Invictus creators."""
import re


def title_case_label(value):
    """Capitalize UI labels without changing script expressions or formatting tags."""
    parts = re.split(r'(\[[^\]]*\]|#[A-Za-z][A-Za-z0-9_]*|#!|\$[^$]*\$)', value)
    for i in range(0, len(parts), 2):
        parts[i] = re.sub(r"\b[A-Za-z]+(?:['’][A-Za-z]+)*",
                          lambda m: m[0][0].upper() + m[0][1:], parts[i])
    return ''.join(parts)

HOUSEHOLD_TOOLTIPS = {
    'omni_cc_fam_1_tt': "#Y Ruler's Family#!\\n#G Joins the current ruler's family#! on finalization.\\nUses that family's surname and membership.\\nDoes not create a parent or sibling relationship.",
    'omni_cc_fam_2_tt': '#Y New Great Family#!\\n#G Founds a new great family#! with your character as its founding member.\\nYour government and the normal family rules still apply.',
    'omni_cc_fam_3_tt': '#Y Minor Character#!\\nBegins #Y outside the great families#!.\\nCan later join or found a family through normal gameplay.',
    'omni_cc_married_tt': '#Y Starting Spouse#!\\nCreates an adult spouse of the same #G culture and religion#!.\\nMarries your character when you finalize.\\n#R Cost: 15 points#!',
    'omni_cc_sons_tt': '#Y Starting Sons#!\\nCreates up to two boys, aged #Y 4 and 2#!, of your culture and religion.\\n#G Your character is recorded as their parent#!; they join your family if you have one.\\n#R Cost: 15 points per child#!\\nSuccession follows your government and laws.',
    'omni_cc_daughters_tt': '#Y Starting Daughters#!\\nCreates up to two girls, aged #Y 3 and 1#!, of your culture and religion.\\n#G Your character is recorded as their parent#!; they join your family if you have one.\\n#R Cost: 15 points per child#!\\nSuccession follows your government and laws.',
}

# key, label, stats (martial, finesse, charisma, zeal), personality trait
BACKGROUNDS = [
    ('soldier', 'Veteran Soldier', (9, 5, 5, 4), 'just'),
    ('administrator', 'Administrator', (4, 9, 5, 5), 'scholar'),
    ('diplomat', 'Diplomat', (4, 5, 9, 5), 'silver_tongued'),
    ('priest', 'Priest', (4, 5, 5, 9), 'pious'),
]

def background_effect(stats, trait, personality_keys):
    # Changes stats and personality only; preserves race, magic, gear and appearance.
    return ' '.join(
        [f'set_variable = {{ name = omni_cc_{s} value = {v} }}' for s,v in zip(('martial','finesse','charisma','zeal'),stats)]
        + [f'remove_variable = omni_cc_t_{key}' for key in personality_keys]
        + [f'set_variable = {{ name = omni_cc_t_{trait} value = 1 }}',
           'trigger_event = { id = omni_cc_ev.13 }', 'trigger_event = { id = omni_cc_ev.7 }']
    )

def background_tooltip(name, stats, trait):
    return f'#Y {name}#!\\n#G Martial {stats[0]} | Finesse {stats[1]} | Charisma {stats[2]} | Zeal {stats[3]}#!\\nReplaces personality choices with #Y {trait.replace("_", " ").title()}#!.\\n#R Uses the normal stat and trait point costs.#!\\nKeeps your other selections.'


# Ready-made, editable builds. These are buttons in the creator, not saved slots.
# Campaign context (role, family placement and realm conversion) stays untouched.
CHARACTER_TEMPLATES = [
    dict(key='balanced', name='Balanced Leader', age=35, age_idx=5,
         stats=(6, 6, 6, 6), traits=('just', 'merciful'),
         household=dict(married=1, sons=1, daughters=1, beloved=1),
         description='A fair-minded all-rounder with a spouse and two children.'),
    dict(key='conqueror', name='Conqueror', age=35, age_idx=5,
         stats=(10, 5, 6, 4), traits=('conqueror', 'crafty', 'cruel'),
         household=dict(married=1, sons=1, beloved=1, renowned=1),
         description='An ambitious commander, popular at home and feared abroad.'),
    dict(key='diplomat', name='Diplomat', age=35, age_idx=5,
         stats=(4, 6, 10, 4), traits=('silver_tongued', 'tolerant', 'orator'),
         household=dict(married=1, daughters=1),
         description='A persuasive negotiator with a talent for public speaking.'),
    dict(key='administrator', name='Administrator', age=42, age_idx=6,
         stats=(4, 9, 6, 5), traits=('scholar', 'just', 'founder'),
         household=dict(married=1, sons=1, daughters=1, wealthy=1),
         description='A learned builder with an established household and personal wealth.'),
    dict(key='priest', name='Devout Priest', age=42, age_idx=6,
         stats=(4, 6, 5, 10), traits=('pious', 'zealous', 'righteous'),
         household=dict(renowned=1),
         description='A respected religious figure whose convictions shape every decision.'),
    dict(key='scholar', name='Scholar', age=50, age_idx=7,
         stats=(4, 9, 6, 7), traits=('scholar', 'tolerant', 'poet'),
         household=dict(renowned=1),
         description='An experienced thinker, cultured writer and capable adviser.'),
    dict(key='veteran', name='Scarred Veteran', age=50, age_idx=7,
         stats=(9, 5, 6, 5), traits=('victorious', 'just', 'limp'),
         household=dict(married=1, sons=2, daughters=1, renowned=1),
         description='A proven commander with a lasting injury and an established family.'),
    dict(key='heir', name='Young Heir', age=18, age_idx=1,
         stats=(6, 6, 8, 4), traits=('fair', 'merciful'),
         household=dict(beloved=1),
         description='A promising young adult with charm, popularity and room to grow.'),
]

TEMPLATE_HOUSEHOLD_FIELDS = (
    'married', 'sons', 'daughters', 'wealthy', 'beloved', 'renowned', 'companion', 'nemesis',
)


def template_tooltip(template, trait_labels=None):
    labels = trait_labels or {}
    stats = template['stats']
    traits = ', '.join(labels.get(t, t.replace('_', ' ').title()) for t in template['traits'])
    home = template['household']
    household = 'Spouse' if home.get('married') else 'No spouse'
    household += f"; sons {home.get('sons', 0)}, daughters {home.get('daughters', 0)}"
    bonuses = [label for key, label in [('wealthy', '+200 personal gold'), ('beloved', '+25 popularity'),
               ('renowned', '+25 prominence')] if home.get(key)]
    return (f"#Y {template['name']}#!\\n{template['description']}\\n"
            f"#G Age {template['age']} | Martial {stats[0]} | Finesse {stats[1]} | Charisma {stats[2]} | Zeal {stats[3]}#!\\n"
            f"#Y Traits:#! {traits}\\n#Y Household:#! {household}\\n"
            + ("#G " + ', '.join(bonuses) + "#!\\n" if bonuses else '')
            + '#R Replaces age, attributes, ordinary traits and household choices. Normal point costs apply.#!\\n'
            + 'Keeps identity, selected appearance controls, role and family placement. You can edit the result.')


def build_template_scripts(trait_table, sgui_block):
    ordinary = [t[0] for t in trait_table if t[3] in ('personality', 'military', 'congenital')]
    effects, events, buttons = [], ['namespace = omni_cc_template_ev'], []
    for index, template in enumerate(CHARACTER_TEMPLATES, 1):
        assert set(template['traits']).issubset(ordinary), template['key']
        body = [f'remove_variable = omni_cc_t_{key}' for key in ordinary]
        body += [f'set_variable = {{ name = omni_cc_age_idx value = {template["age_idx"]} }}']
        body += [f'set_variable = {{ name = omni_cc_{stat} value = {value} }}'
                 for stat, value in zip(('martial', 'finesse', 'charisma', 'zeal'), template['stats'])]
        body += [f'set_variable = {{ name = omni_cc_t_{key} value = 1 }}' for key in template['traits']]
        body += [f'set_variable = {{ name = omni_cc_{key} value = {template["household"].get(key, 0)} }}'
                 for key in TEMPLATE_HOUSEHOLD_FIELDS]
        body += ['trigger_event = { id = omni_cc_ev.1 }']
        effect = 'omni_cc_template_' + template['key']
        effects.append(effect + ' = {\n\t' + '\n\t'.join(body) + '\n}')
        events.append(f'''omni_cc_template_ev.{index} = {{
    type = country_event
    hidden = yes
    immediate = {{ if = {{ limit = {{ is_ai = no omni_cc_is_open = yes }} {effect} = yes }} }}
}}''')
        buttons.append(sgui_block('omni_cc_btn_template_' + template['key'],
                                  'omni_cc_is_open = yes',
                                  f'trigger_event = {{ id = omni_cc_template_ev.{index} }}'))
    return dict(effects='\n\n'.join(effects) + '\n', events='\n\n'.join(events) + '\n',
                buttons='\n\n'.join(buttons) + '\n')


RANDOMIZE_TOOLTIP = (
    '#Y Randomize the whole character#!\\n'
    '#G Rolls identity, sex, age, attributes, traits, household, name, nickname and a fresh face.#!\\n'
    'Keeps your current role, family placement and treatment of the old ruler. '
    'State-religion conversion is switched off.\\n'
    '#R Replaces the current draft choices. Normal budgets still apply.#!\\n'
    'Review or edit the result before creating the character.'
)


def build_randomizer_scripts(trait_table, races, cultures, religions, ages, nicknames,
                             sgui_block, equipment=(), spells=(), fantasy=False):
    """Generate a bounded, budget-aware full roll using the live creator tables."""
    valid_budget = 'omni_cc_budget_valid = yes' if fantasy else 'omni_cc_points_remaining >= 0'

    def roll(branches):
        return 'random_list = { ' + ' '.join(f'{weight} = {{ {effect} }}' for weight, effect in branches) + ' }'

    def put(key, value):
        return f'set_variable = {{ name = omni_cc_{key} value = {value} }}'

    def affordable(effect, undo):
        return effect + f' if = {{ limit = {{ NOT = {{ {valid_budget} }} }} {undo} }}'

    lines = ['omni_cc_randomize_character = {', '\tomni_cc_clear_all_trait_vars = yes']
    # Only character-build settings are reset; campaign placement and session flags survive.
    for field in TEMPLATE_HOUSEHOLD_FIELDS:
        lines.append('\t' + put(field, 0))
    for field in ('skin', 'hair_color', 'eye_color', 'hairstyle', 'beard', 'clothes', 'cloak', 'bald', 'convert_realm'):
        lines.append('\t' + put(field, 0))
    for stat in ('martial', 'finesse', 'charisma', 'zeal'):
        lines.append('\t' + put(stat, 4))
    lines += ['\t' + put('culture_idx', 1), '\t' + put('name_idx', 1)]
    lines.append('\t' + roll([(1, put('race', index)) for index, *_ in races]))
    for index, *_ in races:
        if len(cultures[index]) > 1:
            lines.append(f'\tif = {{ limit = {{ var:omni_cc_race = {index} }} '
                         + roll([(1, put('culture_idx', i)) for i in range(1, len(cultures[index]) + 1)]) + ' }')
    lines.append('\t' + roll([(1, put('female', 0)), (1, put('female', 1))]))
    lines.append('\t' + roll([(1, put('age_idx', index)) for index, *_ in ages]))
    lines.append('\t' + roll([(6, put('religion', 0))] + [(1, put('religion', index)) for index, *_ in religions]))
    lines.append('\t' + roll([(4, put('nickname', 0))] + [(1, put('nickname', index)) for index, *_ in nicknames]))
    # Commit each paid choice only while it fits the live budget. No retry loops.
    for stat in ('martial', 'finesse', 'charisma', 'zeal'):
        lines.append('\t' + affordable(roll([(1 if n in (3, 10) else 2, put(stat, n)) for n in range(3, 11)]), put(stat, 4)))
    attempts = [('personality', 3, 2), ('military', 1, 3), ('congenital', 2, 6)]
    if fantasy:
        attempts += [('magic_tier', 1, 6), ('magic_school', 1, 0), ('supernatural', 1, 6), ('bloodline', 1, 6)]
    for category, count, none_weight in attempts:
        branches = [(none_weight, '')] if none_weight else []
        for key, _label, _cost, cat, opposites, gate in trait_table:
            if cat != category:
                continue
            guards = [f'NOT = {{ has_variable = omni_cc_t_{key} }}']
            guards += [f'NOT = {{ has_variable = omni_cc_t_{opposite} }}' for opposite in opposites]
            if gate:
                guards.append({'heroic': 'omni_cc_heroic_traits_allowed = yes',
                               'no_strict': 'omni_cc_standard_traits_allowed = yes',
                               'bloodline': 'omni_cc_bloodlines_allowed = yes'}[gate])
            if category == 'magic_school':
                guards.append('omni_cc_count_magic_tier >= 1')
            add = affordable(put('t_' + key, 1), 'remove_variable = omni_cc_t_' + key)
            branches.append((1, 'if = { limit = { ' + ' '.join(guards) + ' } ' + add + ' }'))
        for _ in range(count):
            lines.append('\t' + roll(branches))
    if fantasy:
        gear = [(4, '')]
        for item, _label, _cost, tier in equipment:
            guards = ['omni_cc_gear_enabled = yes', 'omni_cc_gear_slots_remaining >= 1',
                      f'NOT = {{ has_variable = omni_cc_g_{item} }}']
            if tier in ('uncommon', 'rare'):
                guards.append(f'omni_cc_{tier}_gear_allowed = yes')
            add = affordable(put('g_' + item, 1), 'remove_variable = omni_cc_g_' + item)
            gear.append((1, 'if = { limit = { ' + ' '.join(guards) + ' } ' + add + ' }'))
        for _ in range(2):
            lines.append('\t' + roll(gear))
        spell_choices = [(2, '')]
        for spell, _label, tier in spells:
            guards = ['omni_cc_count_magic_tier >= 1', 'omni_cc_spell_points_remaining >= 1',
                      f'NOT = {{ has_variable = omni_cc_sp_{spell} }}']
            if tier in (2, 3):
                guards.append('OR = { has_variable = omni_cc_t_archmage_trait has_variable = omni_cc_t_grand_archmage_trait }')
            elif tier == 4:
                guards.append('has_variable = omni_cc_t_grand_archmage_trait')
            spell_choices.append((1, 'if = { limit = { ' + ' '.join(guards) + ' } ' + put('sp_' + spell, 1) + ' }'))
        for _ in range(3):
            lines.append('\t' + roll(spell_choices))
    lines.append('\t' + affordable(roll([(1, put('married', 0)), (1, put('married', 1))]), put('married', 0)))
    for field in ('sons', 'daughters'):
        lines.append('\tif = { limit = { var:omni_cc_married = 1 var:omni_cc_age_idx >= 2 } '
                     + affordable(roll([(2, put(field, 0)), (2, put(field, 1)), (1, put(field, 2))]), put(field, 0)) + ' }')
    for field in ('wealthy', 'beloved', 'renowned', 'companion', 'nemesis'):
        lines.append('\t' + affordable(roll([(3, put(field, 0)), (1, put(field, 1))]), put(field, 0)))
    # A conservative fallback also protects builds if costs change in a future update.
    fallback = ['omni_cc_clear_all_trait_vars = yes']
    fallback += [put(stat, 4) for stat in ('martial', 'finesse', 'charisma', 'zeal')]
    fallback += [put(field, 0) for field in TEMPLATE_HOUSEHOLD_FIELDS]
    lines.append(f'\tif = {{ limit = {{ NOT = {{ {valid_budget} }} }} ' + ' '.join(fallback) + ' }')
    lines += ['\tif = {', '\t\tlimit = { var:omni_cc_female = 1 }']
    for index, *_ in races:
        lines.append(f'\t\tif = {{ limit = {{ var:omni_cc_race = {index} }} omni_cc_roll_rn_{index}_f = yes }}')
    lines.append('\t} else = {')
    for index, *_ in races:
        lines.append(f'\t\tif = {{ limit = {{ var:omni_cc_race = {index} }} omni_cc_roll_rn_{index}_m = yes }}')
    lines += ['\t}', '\ttrigger_event = { id = omni_cc_ev.1 }', '}']
    events = '''namespace = omni_cc_random_ev
omni_cc_random_ev.1 = {
    type = country_event
    hidden = yes
    immediate = { if = { limit = { is_ai = no omni_cc_is_open = yes } omni_cc_randomize_character = yes } }
}
'''
    return dict(effects='\n'.join(lines) + '\n', events=events,
                buttons=sgui_block('omni_cc_btn_randomize', 'omni_cc_is_open = yes',
                                   'trigger_event = { id = omni_cc_random_ev.1 }') + '\n')
