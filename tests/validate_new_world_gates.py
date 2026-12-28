"""Run from the mod root. Exercise New World mission gates without the game."""
import re
from itertools import combinations

from validate_ousri import areas, blocks, checked, keys, one, read, setup, buildings, numbers


def holdings(tag):
    return numbers(one(one(setup, tag), 'own_control_core'))


def area(key):
    return numbers(one(one(areas, key), 'provinces'))


def conquest(allow, direct, subjects):
    """Evaluate just the ownership grammar used by the six conquest tasks."""
    owned = direct | subjects
    for group in blocks(allow, 'OR'):
        assert re.fullmatch(r'(?:\s*owns_or_subject_owns\s*=\s*\d+\s*)+', group)
        if not numbers(group) & owned:
            return False
    rest = re.sub(r'OR\s*=\s*\{[^{}]*\}', '', allow)
    for key, value in re.findall(r'(\w+)\s*=\s*(\w+)', rest):
        assert key in ('owns_or_subject_owns', 'owns_or_subject_owns_area')
        if not (area(value) if key.endswith('_area') else {int(value)}) <= owned:
            return False
    return True


trees = {}
for name in ('mui', 'chivix', 'temraja', 'ulvenar', 'zsskarath', 'southwatch', 'manuskim', 'kadjkar'):
    file = 'kyosh_teshikshyo' if name == 'mui' else name
    mission = checked(f'common/missions/03_{file}.txt')
    events = checked(f'events/mission_events/me_{name}.txt')
    loc = read(f'localization/english/missions/03_{file}_l_english.yml', True)
    ids = re.findall(rf'^\s*03_{name}_task_(\d+)\s*=', mission, re.M)
    assert len(ids) == {'mui': 19, 'chivix': 18, 'temraja': 14, 'ulvenar': 18, 'zsskarath': 18, 'southwatch': 17, 'manuskim': 17, 'kadjkar': 17}[name]
    for i in ids:
        key = f'03_{name}_task_{i}'
        task = one(mission, key)
        allow = one(task, 'allow')
        assert f'{key}_DESC:' in loc and f'{key}:' in loc
        event = re.search(r'trigger_event\s*=\s*(me_\w+\.\d+)', one(task, 'on_completion'))
        assert event, key
        assert one(events, re.escape(event[1])), key
        for kind in re.findall(r'has_building = (\w+)|num_of_(\w+_building)', allow):
            assert ''.join(kind) in keys(buildings), (key, kind)
        trees[name, int(i)] = task

cases = [
    ('mui', 7, 'MU1', 4127, {4110, 4258}, set()),
    ('mui', 8, 'CD1', 2405, {2691, 5951, 5952}, set()),
    ('temraja', 7, 'X10', 1834, {3990, 6627}, set()),
    ('temraja', 12, 'Q17', 50, {467, 1107}, {1834}),
    ('ulvenar', 10, 'Q16', 1476, set(), area('nw_r018_area_05')),
    ('chivix', 9, 'Q11', 6748, {1315, 6471, 6840}, area('nw_r005_area_02')),
]
checks = 0
for name, i, enemy, capital, options, prior in cases:
    task = trees[name, i]
    allow = one(task, 'allow')
    targets = options | {capital}
    assert targets <= holdings(enemy)
    assert targets <= numbers(one(task, 'highlight'))
    for size in range(len(targets) + 1):
        for subset in combinations(targets, size):
            land = set(subset)
            expected = capital in land and (not options or bool(options & land))
            for direct in (land, set(), land & {capital}):
                assert conquest(allow, direct | prior, land - direct) == expected, (name, i, subset)
                checks += 1
    for lost in prior:
        assert not conquest(allow, targets | (prior - {lost}), set()), (name, i, lost)
        checks += 1

settled = holdings('MU1') | holdings('CD1')
final = one(trees['mui', 13], 'allow')
assert set(map(int, re.findall(r'owns_or_subject_owns = (\d+)', final))) == settled
assert 'owns_or_subject_owns_area' not in final and len(settled) == 9
assert [int(re.search(r'num_of_ships >= (\d+)', one(trees['mui', i], 'allow'))[1])
        for i in (3, 11, 13)] == [10, 20, 25]
assert area('nw_r002_area_07') <= holdings('Q17')
assert 'owns_or_subject_owns_area = nw_r002_area_07' in one(trees['temraja', 13], 'allow')
for name, flag, clock, target in [
    ('manuskim', 'manuskim_sworn', 'manuskim_clock', 5454),
    ('ulvenar', 'ulvenar_hunt_sworn', 'ulvenar_blood_moon_hunt', 1476),
]:
    mission = checked(f'common/missions/03_{name}.txt')
    start = one(trees[name, 1], 'on_completion')
    oath = next(blocks(start, 'if'))
    assert f'NOT = {{ has_variable = {flag} }}' in oath
    assert f'set_variable = {flag}' in oath and f'remove_variable = {flag}' not in mission
    timer = one(oath, 'if')
    assert f'NOT = {{ owns_or_subject_owns = {target} }}' in timer
    assert f'name = {clock} days = 3650' in timer
    assert f'remove_variable = {clock}' in one(mission, 'on_abort')
    assert f'has_variable = {clock}' not in one(trees[name, 12], 'allow')

hunt = one(trees['ulvenar', 10], 'on_completion')
assert 'has_variable = ulvenar_blood_moon_hunt' in hunt and 'set_variable = ulvenar_hunt_won' in hunt
for option in blocks(one(checked('events/mission_events/me_ulvenar.txt'), r'me_ulvenar\.10'), 'option'):
    assert 'has_variable = ulvenar_hunt_won' in option and 'remove_variable = ulvenar_hunt_won' in option
print(f'{len(trees)} tasks checked. {checks} ownership scenarios passed.')

# Regression cases for changing borders and the two mutually exclusive timber stories.
from decimal import Decimal
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from audit_new_world_mission_events import parse


def evaluate(node, *, owner='', alive=True, completed=frozenset(), variables=frozenset()):
    def visit(n):
        if n.key in ('OR',):
            return any(visit(c) for c in n.children)
        if n.key == 'NOT':
            return not all(visit(c) for c in n.children)
        if n.key == 'exists':
            return alive
        if n.key == 'owner':
            return owner == n.value
        if n.key == 'owns_or_subject_owns':
            return owner in ('root', 'subject')
        if n.key == 'has_variable':
            return n.value in variables
        if n.key == 'has_completed_mission_task':
            return n.value in completed
        if n.block:
            return all(visit(c) for c in n.children)
        raise AssertionError(('Unhandled regression expression', n.key, n.value))
    return visit(node)


border_cases = 0
for filename, task_key, opponent in (
    ('temraja', '03_temraja_task_11', 'c:Q17'),
    ('manuskim', '03_manuskim_task_13', 'c:AS3'),
    ('southwatch', '03_southwatch_task_15', 'c:SG5'),
):
    tree = parse(read(f'common/missions/03_{filename}.txt')).children[0]
    task = tree.get(task_key)
    for owner_name, alive, expected in (
        (opponent, True, False),
        ('c:OTHER', True, True),
        ('root', True, True),
        ('subject', True, True),
        ('', False, True),
    ):
        assert evaluate(task.get('bypass'), owner=owner_name, alive=alive) == expected, (task_key, owner_name)
        border_cases += 1

redcap = parse(read('common/missions/03_mycelorthal.txt')).children[0]
assert 'owns = 864' in one(one(read('common/missions/03_mycelorthal.txt'), '03_mycelorthal_task_1'), 'allow')
assert 864 in numbers(one(one(setup, 'Q09'), 'own_control_core'))
aftermath = redcap.get('03_mycelorthal_task_16').get('allow').get('OR')
assert not evaluate(aftermath)
for task_key in ('03_mycelorthal_task_17', '03_mycelorthal_task_18'):
    assert evaluate(aftermath, completed={task_key}), task_key
# A subject-held shipyard can finish the fallen-timber path.
port_gate = next(n for n in redcap.get('03_mycelorthal_task_18').get('allow').children if n.key == 'owns_or_subject_owns')
assert evaluate(port_gate, owner='subject')

modifiers = parse(read('common/modifiers/00_from_nw_missions.txt'))
watchers = modifiers.get('ulvenar_watchers_heights_mod')
assert Decimal(watchers.get('glacier_combat_bonus').value) == Decimal('0.20')
assert Decimal(watchers.get('army_movement_speed').value) == Decimal('0.10')
cavalry = sum(Decimal(modifiers.get(key).get('light_cavalry_offensive').value) for key in (
    'ulvenar_high_pack_mod', 'ulvenar_blood_moon_victor_mod', 'ulvenar_wild_pack_mod',
    'ulvenar_riders_lineage_mod', 'ulvenar_wolves_first_mod', 'ulvenar_sung_low_mod',
))
assert cavalry <= Decimal('0.25'), cavalry

# A second charter must not charge stability again or demote an integrated noble culture.
charter = parse(read('common/scripted_effects/omni_nw_mission_rewards.txt')).get('omni_nw_charter_culture_effect').get('random_country_culture')
for integrated, rights in ((False, 'freemen'), (True, 'citizen'), (True, 'nobles')):
    result = {'rights': rights, 'stability': 50}
    for command in charter.children:
        if command.key == 'if' and integrated == (command.get('limit').get('is_integrated').value == 'yes'):
            result['stability'] += int(command.get('root').get('add_stability').value)
            result['rights'] = command.get('set_country_culture_right').value
    assert result == {'rights': rights if integrated else 'citizen', 'stability': 50 if integrated else 47}
print(f'{border_cases} changing-border cases, both timber paths, subject shipyard, charter rights, and Ulvenar reward budget passed.')


# The engine creates one starting cohort. Lists below are the complete reward,
# not reinforcements to be added to an implicit light infantry/liburnian.
from collections import Counter
from audit_new_world_mission_events import TREES
units_by_name = {}
for tree_name, mission_name in TREES.items():
    for path in (f'common/missions/03_{mission_name}.txt', f'events/mission_events/me_{tree_name}.txt'):
        for unit in (n for n in parse(read(path)).walk() if n.key == 'create_unit'):
            assert unit.get('sub_unit') is not None, (path, unit.get('name').value)
            composition = Counter([unit.get('sub_unit').value])
            composition.update(n.value for n in unit.walk() if n.key == 'add_subunit')
            name = unit.get('name').value
            if name in units_by_name:
                assert units_by_name[name] == composition, ('Reward/preview mismatch', name)
            units_by_name[name] = composition
for name, expected in {
    'omni_nw_unit_ulvenar_frost_runners': {'light_infantry': 2, 'light_cavalry': 2, 'archers': 1},
    'omni_nw_unit_the_long_watch': {'heavy_infantry': 6, 'archers': 2, 'folk_mages': 1, 'supply_train': 1},
    'omni_nw_unit_the_drowned_company': {'omni_warborn': 4},
    'omni_nw_unit_the_great_cap_fleet': {'octere': 2, 'tetrere': 3, 'trireme': 5},
    'omni_nw_unit_the_one_that_grew': {'mega_galley': 1},
    'omni_nw_unit_hkkru_dry_hill_scouts': {'horse_archers': 3},
}.items():
    assert units_by_name[name] == Counter(expected), (name, units_by_name[name])

manu_events = parse(read('events/mission_events/me_manuskim.txt'))
retirement = manu_events.get('me_manuskim.23').all('option')[0]
assert any(n.key == 'set_variable' and n.value == 'omni_nw_manuskim_captain_retired' for n in retirement.walk())
final_army = next(n for n in manu_events.get('me_manuskim.12').walk() if n.key == 'create_unit')
assert final_army.get('set_as_commander') is None
recall = final_army.get('hidden_effect').get('if')
assert evaluate(recall.get('limit'))
assert not evaluate(recall.get('limit'), variables={'omni_nw_manuskim_captain_retired'})
assert recall.get('set_as_commander').value == 'scope:manuskim_captain'
print(f'{len(units_by_name)} named unit rewards/previews checked; retired captain cannot be recalled by the finale.')
