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
    assert len(ids) == (13 if name == 'mui' else 12)
    for i in ids:
        key = f'03_{name}_task_{i}'
        task = one(mission, key)
        allow = one(task, 'allow')
        assert not re.search(r'has_land\s*=|exists\s*=\s*c:', allow), key
        assert f'{key}_DESC:' in loc and f'{key}:' in loc
        assert f'trigger_event = me_{name}.{i}' in one(task, 'on_completion')
        assert one(events, rf'me_{name}\.{i}')
        for kind in re.findall(r'has_building = (\w+)|num_of_(\w+_building)', allow):
            assert ''.join(kind) in keys(buildings), (key, kind)
        trees[name, int(i)] = task

cases = [
    ('mui', 7, 'MU1', 4127, {4110, 4258}, set()),
    ('mui', 8, 'CD1', 2405, {2691, 5951, 5952}, set()),
    ('temraja', 6, 'X10', 1834, {3990, 6627}, area('nw_r001_area_04')),
    ('temraja', 10, 'Q17', 50, {467, 1107, 6314}, {1834}),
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
assert 'owns_or_subject_owns_area = nw_r002_area_07' in one(trees['temraja', 12], 'allow')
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
