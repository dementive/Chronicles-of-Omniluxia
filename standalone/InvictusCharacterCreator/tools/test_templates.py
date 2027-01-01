"""Check emitted template builds, budgets and preserved settings in both versions."""
from pathlib import Path
import argparse
import re
from char_creator_shared import CHARACTER_TEMPLATES, TEMPLATE_HOUSEHOLD_FIELDS
import creator_helpers as h

ap = argparse.ArgumentParser()
ap.add_argument('--omniluxia', type=Path)
a = ap.parse_args()
standalone = Path(__file__).resolve().parent.parent


def body(text, key):
    match = re.search(r'^' + re.escape(key) + r'\s*=\s*\{', text, re.M)
    assert match, key
    depth = 1
    for token in re.finditer(r'"(?:\\.|[^"\\])*"|#[^\n]*|[{}]', text[match.end():]):
        if token[0] == '{': depth += 1
        if token[0] == '}': depth -= 1
        if depth == 0: return text[match.end():match.end() + token.start()]
    raise AssertionError('Unclosed block: ' + key)


def check_build(root, prefix, template_path, value_path, gui_path, button_path, event_path):
    read = lambda p: (root / p).read_text(encoding='utf-8-sig')
    effects, values, gui, buttons, events = map(read, (template_path, value_path, gui_path, button_path, event_path))
    trait_data = {t[0]: t for t in h.TRAITS}
    ordinary = {t[0] for t in h.TRAITS if t[3] in ('personality', 'military', 'congenital')}
    if prefix == 'ivcc':
        ordinary -= {'omni_beautiful', 'omni_hideous'}
    protected = {prefix + '_' + k: v for k, v in dict(
        role=3, family_mode=2, old_ruler_mode=2, convert_realm=1, female=1,
        race=8, culture_choice=12, culture_idx=2, religion=7, name_idx=4,
        nickname=6, skin=3, hair_color=2, eye_color=4, hairstyle=1, beard=0,
        clothes=2, cloak=1, bald=0, ruler_done=1, courtier_mode=1, draft=12345,
        open=1, t_mage_trait=1, t_vampire_trait=1, g_item_sword=1, sp_fireball=1,
    ).items()}
    # Point costs are read from the emitted game tables rather than duplicated.
    price = {}
    for stat in ('martial', 'finesse', 'charisma', 'zeal', 'age_idx'):
        key = 'age' if stat == 'age_idx' else stat
        table = body(values, prefix + '_cost_' + key)
        price[stat] = {int(n): int(cost) for n, cost in re.findall(
            re.escape('var:' + prefix + '_' + stat) + r'\s*=\s*(\d+)\s*}\s*add\s*=\s*(-?\d+)', table)}
    trait_price = {key: int(cost) for key, cost in re.findall(
        re.escape('has_variable = ' + prefix + '_t_') + r'(\w+)\s*}\s*add\s*=\s*(-?\d+)', values)}
    home_price = {(key, int(n)): int(cost) for key, n, cost in re.findall(
        re.escape('var:' + prefix + '_') + r'(married|sons|daughters|wealthy|beloved|renowned|companion|nemesis)\s*=\s*(\d+)\s*}\s*add\s*=\s*(-?\d+)', values)}
    report = []
    for i, t in enumerate(CHARACTER_TEMPLATES, 1):
        key = prefix + '_template_' + t['key']
        code = body(effects, key)
        state = dict(protected)
        state.update({prefix + '_t_' + k: 1 for k in ordinary})
        state.update({prefix + '_' + k: 2 if k in ('sons', 'daughters') else 1 for k in TEMPLATE_HOUSEHOLD_FIELDS})
        for command in re.finditer(r'remove_variable\s*=\s*(\w+)|set_variable\s*=\s*\{\s*name\s*=\s*(\w+)\s+value\s*=\s*(\d+)\s*}', code):
            if command[1]: state.pop(command[1], None)
            else: state[command[2]] = int(command[3])
        assert all(state[k] == v for k, v in protected.items()), key + ': context changed'
        assert state[prefix + '_age_idx'] == t['age_idx']
        assert tuple(state[prefix + '_' + s] for s in ('martial', 'finesse', 'charisma', 'zeal')) == t['stats']
        assert {k for k in ordinary if prefix + '_t_' + k in state} == set(t['traits'])
        assert all(state[prefix + '_' + k] == t['household'].get(k, 0) for k in TEMPLATE_HOUSEHOLD_FIELDS)
        for cat, cap in [('personality', 3), ('military', 1), ('congenital', 2)]:
            assert sum(trait_data[k][3] == cat for k in t['traits']) <= cap
        assert all(not (set(trait_data[k][4]) & set(t['traits'])) for k in t['traits'])
        charges = [price[s].get(n, 0) for s, n in zip(('martial', 'finesse', 'charisma', 'zeal'), t['stats'])]
        charges += [price['age_idx'].get(t['age_idx'], 0)]
        charges += [trait_price.get(k, 0) for k in t['traits']]
        charges += [home_price.get((k, t['household'].get(k, 0)), 0) for k in TEMPLATE_HOUSEHOLD_FIELDS]
        cost = max(0, sum(n for n in charges if n > 0) + max(-60, sum(n for n in charges if n < 0)))
        assert cost <= 250, (key, cost)
        assert prefix + '_btn_template_' + t['key'] in gui
        assert f'id = {prefix}_template_ev.{i}' in buttons
        assert f'{prefix}_is_open = yes' in body(events, prefix + '_template_ev.' + str(i))
        assert 'add_treasury' not in code and 'set_as_ruler' not in code
        assert f'id = {prefix}_ev.1' in code
        report.append(f"{t['name']}: {cost}")
    print(root.name + ': PASS — eight editable templates, valid traits/caps, <=250 points on a clean build, preserved context.')
    print('  ' + '; '.join(report))


check_build(standalone, 'ivcc', 'common/scripted_effects/icc_templates.txt',
            'common/script_values/icc_values.txt', 'gui/icc_creator.gui',
            'common/scripted_guis/icc_buttons.txt', 'events/icc_templates.txt')
if a.omniluxia:
    check_build(a.omniluxia, 'omni_cc', 'common/scripted_effects/omni_char_creator_templates.txt',
                'common/script_values/omni_char_creator_values.txt', 'gui/omni_char_creator.gui',
                'common/scripted_guis/omni_char_creator.txt', 'events/omni_char_creator_templates.txt')
