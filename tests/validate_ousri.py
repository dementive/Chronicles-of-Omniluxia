"""Run from the mod root with python tests/validate_ousri.py [Invictus/common/missions].

Deterministic feasibility model, not an Imperator AI or combat emulator. A
successful player pursues unlocked tasks, wins claimed wars, integrates starting
subjects and can finance construction. Resources, growth, war length and the
order of independent branches vary by seed. Unneeded land stays uncolonized.
"""
from collections import Counter
from pathlib import Path
import random
import re
import statistics
import sys

TREES = {'southwatch': ('AS3', 5454, 34, [1, 3, 4, 3, 1]),
         'kadjkar': ('SAA', 5292, 27, [2, 3, 4, 2, 1]),
         'manuskim': ('SG5', 4992, 24, [1, 4, 3, 3, 1])}


def read(path, check=False):
    data = Path(path).read_bytes()
    if check:
        assert data.startswith(b'\xef\xbb\xbf'), path
    return data.decode('utf-8-sig', errors='strict' if check else 'replace')


def blocks(text, key):
    for m in re.finditer(r'(?<![\w.])(?:' + key + r')\s*=\s*\{', text):
        depth = 1
        for brace in re.finditer('[{}]', text[m.end():]):
            depth += 1 if brace[0] == '{' else -1
            if not depth:
                yield text[m.end():m.end() + brace.start()].strip()
                break
        else:
            raise ValueError(m[0])


def one(text, key):
    result, = blocks(text, key)
    return result


def checked(path):
    text = read(path, True)
    level = 0
    for b in re.findall('[{}]', re.sub(r'#.*', '', text)):
        level += 1 if b == '{' else -1
        assert level >= 0, path
    assert level == 0, path
    return text


def definitions(folder):
    return '\n'.join(read(p) for p in Path('common', folder).glob('*.txt'))


def keys(text):
    return set(re.findall(r'(?m)^\s*(\w+)\s*=\s*\{', text))


def numbers(text):
    return set(map(int, re.findall(r'\b\d+\b', text)))


def number(text, key, default=0):
    m = re.search(r'\b' + key + r'\s*(?:>=|=)\s*(-?\d+)', text)
    return int(m[1]) if m else default


def normalize(text):
    return ' '.join(text.split())


areas = read('map_data/areas.txt')
regions = read('map_data/regions.txt')
land = {}
for side in ('north', 'east', 'west'):
    region = one(regions, 'arame_island_' + side + '_region')
    for area in re.findall(r'arame_island_\w+_area_\d+', region):
        land[area] = numbers(one(one(areas, area), 'provinces'))

island = set.union(*land.values())
setup = read('setup/main/02_countries.txt')
diplomacy = re.sub('#.*', '', read('setup/main/02_diplomacy.txt'))
owner = {}
for tag, body in re.findall(r'(?ms)^\s*([A-Z0-9]{3})\s*=\s*\{(.*?)^\t\t\}', setup):
    for group in blocks(body, 'own_control_core'):
        for pid in numbers(group) & island:
            assert pid not in owner, pid
            owner[pid] = tag
leagues = [set(re.findall(r'member\s*=\s*(\w+)', b)) for b in blocks(diplomacy, 'defensive_league')]
subjects = dict(re.findall(r'first\s*=\s*(\w+)\s+second\s*=\s*(\w+)\s+subject_type\s*=\s*feudatory', diplomacy))
assert subjects['AS3'] == 'SG4' and owner[5362] == 'SG4'
assert all(group in leagues for group in [{'SA1', 'SA7'}, {'SA6', 'SA8', 'SA9'}, {'SA0', 'S10'}])
prov = '\n'.join(read(p) for p in Path('setup/provinces').glob('00_arame_island*txt'))
for side in ('north', 'east', 'west'):
    group = set.union(*(v for k, v in land.items() if side in k))
    print(side, 'unowned:', len(group - owner.keys()), '/', len(group))
    for form in ('njaringa', 'ousri'):
        assert 'owns_or_subject_owns_region = arame_island_' + side + '_region' in read(
            f'decisions/endgame_tags/become_{form}.txt')

mods = checked('common/modifiers/00_ousri_missions.txt')
hook = checked('common/on_action/ousri_oath.txt')
assert all(x in hook for x in ['province_id = 5454', 'has_variable = manuskim_clock',
                              'remove_variable = manuskim_clock', 'trigger_event = me_manuskim.14'])
known_mods = definitions('modifiers')
reference = '\n'.join(read(p) for p in Path('common/modifiers').glob('*.txt')
                      if p.name != '00_ousri_missions.txt')
for key in keys(mods):
    assert key not in keys(reference), key
    for effect in re.findall(r'(\w+)\s*=', one(mods, key)):
        assert re.search(r'\b' + effect + r'\s*=', reference), effect
pictures = definitions('event_pictures')
buildings = definitions('buildings')
traits = keys(definitions('traits'))
goods = keys(definitions('trade_goods'))
lobby = read('localization/english/text_l_english.yml', True)


def check(name, tag, cap, civ, shape):
    tree = '03_' + name
    ns = 'me_' + name
    m = checked(f'common/missions/{tree}.txt')
    e = checked(f'events/mission_events/{ns}.txt')
    loc = read(f'localization/english/missions/{tree}_l_english.yml', True)
    pairs = re.findall(r'^ (\S+):0 "([^"]*)"$', loc, re.M)
    ll = dict(pairs)
    assert len(ll) == len(pairs) == len(loc.splitlines()) - 1
    assert '$HAS_TREE$' in re.search(tag + '_TREE:.*', lobby)[0]
    assert tag != 'SAA' or '$HAS_BLOOD$' in re.search('SAA_TREE:.*', lobby)[0]
    assert 'tag = ' + tag in one(m, 'potential')
    assert owner[cap] == tag and number(one(prov, str(cap)), 'civilization_value') == civ
    assert number(one(setup, tag), 'capital') == cap
    assert 'namespace = ' + ns in e
    all_text = m + e + (hook if tag == 'SG5' else '')
    ids = set(re.findall(r'(?m)^(' + ns + r'\.\d+) =', e))
    calls = set(re.findall(r'(?:trigger_event|id) = (me_\w+\.\d+)', all_text))
    assert calls == ids and len(ids) == (14 if tag == 'SG5' else 13), ids ^ calls
    needed = {tree + suffix for suffix in ('', '_DESCRIPTION', '_CRITERIA_DESCRIPTION',
                                          '_BUTTON_DETAILS', '_BUTTON_TOOLTIP')}
    needed.update(re.findall(r'(?:title|desc|custom_tooltip) = (\w+)', all_text))
    needed.update(re.findall(r'name = "(me_\w+\.[ab])"', e))
    used = set(re.findall(r'add_country_modifier = \{\s*name = (\w+)', all_text))
    assert used <= keys(known_mods), used - keys(known_mods)
    needed.update(used)
    needed.update((f'treasure_{name}', f'treasure_{name}_desc'))
    assert set(re.findall(r'(?:force_)?add_trait = (\w+)', all_text)) <= traits
    assert set(re.findall(r'set_trade_goods = (\w+)', m)) <= goods
    assert set(re.findall(r'(?:add_building_level|has_building) = (\w+)', m)) <= keys(buildings)
    for pic in set(re.findall(r'picture = (\w+)', e)):
        path = re.search(r'picture\s*=\s*"([^"]+)"', one(pictures, pic))[1]
        assert Path(path).is_file(), path
    for tt in re.findall(r'custom_tooltip = (\w+)', all_text):
        assert '[ROOT' not in ll[tt]
    assert m.count('every_region_province') == len(re.findall(
        r'custom_tooltip = \w+_tt\s+hidden_effect = \{\s+region:\w+ = \{\s+every_region_province', m)) == 2
    assert 'owns_or_subject_owns_region' not in m
    assert m.count('final = yes') == m.count('create_country_treasure') == e.count('create_character') == 1
    assert 'days = 75' in m
    if tag == 'SG5':
        assert 'name = manuskim_clock days = 3650' in m
    rows, tasks, durations = {}, {}, []
    for i in range(1, 13):
        k = f'{tree}_task_{i}'
        needed.update([k, k + '_DESC'])
        task = one(m, k)
        deps = set(map(int, re.findall('_task_([0-9]+)', next(blocks(task, 'requires'), ''))))
        rows[i] = 1 + max((rows[j] for j in deps), default=0)
        days = number(task.split('allow =')[0], 'duration')
        if days:
            durations.append(days)
        allow = one(task, 'allow')
        assert number(allow, 'stability') <= 50
        fx = one(task, 'on_completion')
        event = f'{ns}.{i}'
        assert fx.endswith('trigger_event = ' + event)
        shared = fx.removesuffix('trigger_event = ' + event)
        if i == 12:
            assert 'final = yes' in task
            shared += one(m.split(tree + '_task_1')[0], 'on_completion')
        for opt in blocks(one(e, re.escape(event)), 'option'):
            assert normalize(one(opt, 'show_as_tooltip')) == normalize(shared), k
        for resource in ['treasury', 'political_influence']:
            assert number(allow, resource) == -number(fx, 'add_' + resource)
        tasks[i] = deps, days, allow, fx
    assert needed <= ll.keys(), needed - ll.keys()
    assert list(Counter(rows.values()).values()) == shape, rows
    assert 4 <= len(durations) <= 6 and min(durations) >= 30 and max(durations) <= 180
    assert sum(len(list(blocks(one(e, re.escape(event)), 'option'))) == 2
               for event in ids if int(event.split('.')[1]) <= 12) >= 8
    for event in ids:
        body = one(e, re.escape(event))
        assert 'left_portrait = current_ruler' in body and 'right_portrait =' in body
        assert 'option =' in body
        for opt in blocks(body, 'option'):
            assert one(opt, 'show_as_tooltip')
    assert 'war = no' in tasks[12][2] and 'is_subject = no' in tasks[12][2]
    for key, value in ll.items():
        if key == tree or re.fullmatch(tree + r'_task_\d+', key) or key.endswith('_title'):
            assert all(word[0].isupper() for word in re.sub(r'\[.*?\]', '', value).split()), value
        if key.startswith(ns) and key.endswith('_desc'):
            assert value.count(r'\n\n') == 1 and 110 <= len(value.replace(r'\n\n', ' ').split()) <= 160, key
    return tasks


def simulate(tasks, tag, cap, civ, seed):
    rng = random.Random(seed)
    owned = {x for x, t in owner.items() if t == tag}
    vassals = {x for x, t in owner.items() if t == subjects.get(tag)}
    claims, built, done = set(), set(), set()
    clock, bonus = None, False
    day = 0
    gold, pi, manpower = 40, 10, 2
    # Net annual surpluses after ordinary upkeep. Slow and fast campaigns.
    income = rng.uniform(42, 105)
    influence = rng.uniform(9, 19)
    growth = rng.uniform(.35, .85)
    stability = 45
    initial = read('setup/main/02_provinces.txt')
    for pid in owned:
        for body in blocks(initial, str(pid)):
            built.update((pid, k) for k in re.findall(r'(\w+_building) = [1-9]', body))

    def advance(days):
        nonlocal gold, pi, manpower, civ, day, stability
        day += days
        gold += income * days / 365
        pi = min(500, pi + influence * days / 365)
        manpower = min(12, manpower + days / 365)
        civ += growth * days / 365
        stability = min(50, stability + days / 365)

    def targets(allow):
        direct = set(map(int, re.findall(r'\bowns = (\d+)', allow)))
        indirect = set(map(int, re.findall(r'owns_or_subject_owns = (\d+)', allow)))
        assert not any(owner[x] == subjects.get(tag) for x in indirect)
        assert (direct | indirect) <= owner.keys()
        return (direct - owned) | (indirect - owned - vassals), direct

    def structures(text, field):
        return {(int(pid), kind) for pid, body in re.findall(r'p:(\d+) = \{([^{}]*)\}', text)
                for kind in re.findall(field + r' = (\w+)', body)}

    def eligible(allow):
        return (not targets(allow)[0] and structures(allow, 'has_building') <= built
                and gold >= number(allow, 'treasury') and pi >= number(allow, 'political_influence')
                and manpower >= number(allow, 'manpower') and stability >= number(allow, 'stability')
                and civ >= number(allow, 'civilization_value'))

    # Even with ample resources, each root needs development beyond the start.
    for deps, _, allow, _ in tasks.values():
        if not deps:
            assert not eligible(allow) and number(allow, 'civilization_value') > civ
    while day < 36500 and 12 not in done:
        available = [i for i, (deps, *_) in tasks.items() if i not in done and deps <= done]
        assert available, done
        rng.shuffle(available)
        # Favor ready tasks. Some runs prioritize the Warden seat before
        # pursuing construction or the other military objectives.
        if clock is not None and seed % 2 and 5454 not in owned and 5454 in claims:
            advance(rng.randint(600, 2200))
            owned.add(5454)
            bonus = day < clock
        i = next((j for j in available if eligible(tasks[j][2])), available[0])
        deps, days, allow, fx = tasks[i]
        missing, direct = targets(allow)
        for pid in sorted(missing):
            if pid in owned or (pid in vassals and pid not in direct):
                continue
            enemy = owner[pid]
            holdings = {p for p, t in owner.items() if t == enemy}
            if pid in vassals:
                advance(max(0, 3650 - day) + rng.randint(730, 1825))
                assert pid in direct
            else:
                assert pid in claims, (tag, i, pid, 'no prior claim')
                allies = next((group - {enemy} for group in leagues if enemy in group), set())
                defenders = len(holdings) + sum(t in allies or t == subjects.get(enemy)
                                                for p, t in owner.items() if p not in owned | vassals)
                advance(rng.randint(240, 640) + defenders * rng.randint(20, 65))
                gold -= 25 + defenders * 2
                manpower = max(0, manpower - 2)
                stability -= rng.randint(0, 3)
                if pid not in direct and seed % 2:
                    vassals.update(holdings)
                    continue
            if 5454 in holdings and 5454 not in owned and clock is not None:
                bonus = day < clock
            owned.update(holdings)
            vassals.difference_update(holdings)
        for pid, kind in sorted(structures(allow, 'has_building') - built):
            spec = one(buildings, kind)
            assert pid in owned
            if 'has_city_status = yes' in spec:
                assert 'province_rank="city"' in one(prov, str(pid))
            cost = number(spec, 'cost')
            while gold < cost and day < 36500:
                advance(30)
            gold -= cost
            advance(number(spec, 'time'))
            built.add((pid, kind))
        while not eligible(allow) and day < 36500:
            advance(30)
        if day >= 36500:
            break
        advance(days)
        gold += number(fx, 'add_treasury')
        pi += number(fx, 'add_political_influence')
        manpower += number(fx, 'add_manpower')
        built.update(structures(fx, 'add_building_level'))
        for b in blocks(fx, f'p:{cap}'):
            civ += number(b, 'add_civilization_value')
        for area in re.findall(r'area:(\w+) =', fx):
            claims.update(land[area] & owner.keys() - owned)
        claims.update(map(int, re.findall(r'p:(\d+) = \{ if = .*?add_claim = root', fx)))
        if 'name = manuskim_clock' in fx and 5454 not in owned | vassals:
            clock = day + 3650
        done.add(i)
    assert day <= 36500 and done == set(tasks), (tag, seed, day, done)
    outward = set(re.findall(r'region:arame_island_(\w+)_region', tasks[12][3]))
    assert outward == {'north' if tag == 'SAA' else 'east', 'west'}
    return day / 365, bonus


def compare(folder, pattern):
    """File-level proxies. A file may include several trees or scripted gates."""
    counts = []
    finals = []
    for path in sorted(Path(folder).glob(pattern)):
        if path.stem in {'03_' + name for name in TREES}:
            continue
        text = re.sub('#.*', '', read(path))
        # Match final tasks at the enclosing brace level, including files
        # containing multiple trees. Indirect scripted costs are not counted.
        stack = []
        for match in re.finditer(r'([\w.:]+)\s*=\s*\{|[{}]', text):
            if match[0] != '}':
                stack.append((match[1], match.end(), {}))
            elif stack:
                key, start, children = stack.pop()
                body = text[start:match.start()]
                if 'allow' in children and 'on_completion' in children and re.search(r'\bfinal\s*=\s*yes', body):
                    finals.append(bool(re.search('treasury|political_influence', children['allow'])))
                if stack:
                    stack[-1][2][key] = body
        counts.append([len(re.findall(r'\b' + pattern, text)) for pattern in
                       (r'allow\s*=', r'requires\s*=', r'final\s*=\s*yes', r'trigger_event\s*=')])
    assert counts
    print('Final tasks checking gold or influence:', sum(finals), '/', len(finals))
    print(folder, len(counts), 'files. Median allow/requires/final/event calls:',
          *map(statistics.median, zip(*counts)))


if __name__ == '__main__':
    compare('common/missions', '03*.txt')
    if len(sys.argv) > 1:
        compare(sys.argv[1], '*.txt')
    for name, spec in TREES.items():
        tasks = check(name, *spec)
        results = [simulate(tasks, *spec[:3], seed) for seed in range(10)]
        years, bonuses = zip(*results)
        print(name, '10/10 within 100 years, no initial unlocks or unsettled targets.',
              'Model years %.1f-%.1f' % (min(years), max(years)))
        if name == 'manuskim':
            print('Oath met:', sum(bonuses), 'expired:', 10 - sum(bonuses))
            assert 0 < sum(bonuses) < 10
