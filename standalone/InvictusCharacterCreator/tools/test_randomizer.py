"""Exercise emitted randomizer selections; does not simulate portraits or the game engine."""
from pathlib import Path
import argparse
import random
import re

ap = argparse.ArgumentParser()
ap.add_argument('--omniluxia', type=Path)
ap.add_argument('--seeds', type=int, default=64)
a = ap.parse_args()
ROOT = Path(__file__).resolve().parent.parent


def parse(text):
    tokens = re.findall(r'"(?:\\.|[^"\\])*"|#[^\n]*|>=|<=|!=|[{}=<>]|[^\s{}=<>!]+', text)
    tokens = [t for t in tokens if not t.startswith('#')]
    pos = 0

    def block(nested=False):
        nonlocal pos
        nodes = []
        while pos < len(tokens) and tokens[pos] != '}':
            key, op = tokens[pos:pos+2]; pos += 2
            assert op in ('=', '>=', '<=', '>', '<', '!='), (key, op)
            if tokens[pos] == '{':
                pos += 1; value = block(True)
            else:
                value = tokens[pos].strip('"'); pos += 1
            nodes.append((key, op, value))
        if nested:
            assert tokens[pos] == '}'
            pos += 1
        return nodes
    return block()


def run_build(root, prefix, stem, fantasy):
    def load(folder, name):
        return (root / folder / name).read_text(encoding='utf-8-sig')
    randomizer = load('common/scripted_effects', stem + '_randomizer.txt')
    values = load('common/script_values', stem + '_values.txt')
    triggers = load('common/scripted_triggers', stem + '_triggers.txt')
    sync = load('common/scripted_effects', 'omni_char_creator_sync_generated.txt' if fantasy else 'icc_sync.txt')
    names = load('common/scripted_effects', 'omni_char_creator_names_generated.txt' if fantasy else 'icc_names.txt')
    # Only these emitted effects are executed in the selection interpreter.
    definitions = {k: v for k, op, v in parse(values + '\n' + triggers + '\n' + randomizer)}
    clear_start = sync.index(prefix + '_clear_all_trait_vars = {')
    clear_end = sync.index('\n}', clear_start) + 2
    definitions.update({k: v for k, op, v in parse(sync[clear_start:clear_end])})
    conflicts = {}
    def find_conflicts(nodes):
        for key, op, data in nodes:
            if not isinstance(data, list): continue
            if key == 'if':
                limit = next((v for k, _, v in data if k == 'limit'), [])
                forbidden = {v for k, _, sub in limit if k == 'NOT' and isinstance(sub, list)
                             for name, _, v in sub if name == 'has_variable'}
                for name, _, fields in data:
                    if name == 'set_variable':
                        fields = dict((k, v) for k, _, v in fields)
                        trait = fields['name']
                        if trait.startswith(prefix + '_t_'):
                            conflicts[trait] = forbidden - {trait}
            find_conflicts(data)
    find_conflicts(definitions[prefix + '_randomize_character'])
    state = {}; globals_ = set(); cache = {}; rng = random.Random()
    refreshed = []

    def number(token):
        if isinstance(token, (int, float)): return token
        if token.startswith('var:'): return state.get(token[4:], 0)
        if token in definitions: return value(token)
        return float(token)

    def condition(nodes):
        outcomes = []
        for key, op, data in nodes:
            if key in ('AND', 'OR', 'NOR', 'NOT'):
                checks = [condition([n]) for n in data]
                answer = all(checks) if key == 'AND' else any(checks)
                if key in ('NOT', 'NOR'): answer = not any(checks)
            elif key == 'has_variable': answer = data in state
            elif key == 'has_global_variable': answer = data in globals_
            elif key in ('always', 'is_ai'): answer = (key == 'always') == (data == 'yes')
            elif key in definitions and data in ('yes', 'no'):
                answer = condition(definitions[key]) == (data == 'yes')
            else:
                lhs, rhs = number(key), number(data)
                answer = {'=': lhs == rhs, '!=': lhs != rhs, '>': lhs > rhs,
                          '<': lhs < rhs, '>=': lhs >= rhs, '<=': lhs <= rhs}[op]
            outcomes.append(answer)
        return all(outcomes)

    def value(key):
        if key in cache: return cache[key]
        result = 0
        def apply(nodes):
            nonlocal result
            for name, _, data in nodes:
                if name == 'if':
                    if condition(next(v for k, _, v in data if k == 'limit')):
                        apply([n for n in data if n[0] != 'limit'])
                elif name == 'value': result = number(data)
                elif name == 'add': result += number(data)
                elif name == 'subtract': result -= number(data)
                elif name == 'min': result = max(result, number(data))
                elif name == 'max': result = min(result, number(data))
                elif name == 'divide': result /= number(data)
                else: raise AssertionError(('Unknown value command', name))
        apply(definitions[key]); cache[key] = result
        return result

    def execute(nodes):
        previous_if = None
        for key, _, data in nodes:
            if key == 'set_variable':
                fields = {k: v for k, _, v in data}
                state[fields['name']] = number(fields['value']); cache.clear()
            elif key == 'remove_variable': state.pop(data, None); cache.clear()
            elif key == 'if':
                previous_if = condition(next(v for k, _, v in data if k == 'limit'))
                if previous_if: execute([n for n in data if n[0] != 'limit'])
            elif key == 'else':
                if not previous_if: execute(data)
            elif key == 'random_list':
                choice = rng.choices(data, weights=[int(k) for k, _, v in data], k=1)[0]
                execute(choice[2])
            elif key == 'trigger_event': refreshed.append(dict((k, v) for k, _, v in data)['id'])
            elif re.fullmatch(prefix + r'_roll_rn_\d+_[mf]', key):
                if key not in definitions:
                    start = names.index(key + ' = {'); end = names.index('\n}', start) + 2
                    definitions.update({k: v for k, op, v in parse(names[start:end])})
                execute(definitions[key])
            elif key in definitions: execute(definitions[key])
            else: raise AssertionError(('Unknown effect', key))

    modes = [(None, None)] if not fantasy else [(b, g) for b in (None, 'strict', 'heroic', 'unlimited')
                                               for g in (None, 'off', 'separate', 'unlimited')]
    identities, stat_lines, trait_lines, homes, religions = set(), set(), set(), set(), set()
    for budget, gear in modes:
        globals_.clear()
        if budget: globals_.add('omni_rule_cc_budget_' + budget)
        if gear: globals_.add('omni_rule_cc_gear_' + gear)
        for seed in range(a.seeds):
            rng.seed(seed); state.clear(); cache.clear(); refreshed.clear()
            fixed = {prefix + '_' + k: v for k, v in dict(role=3, family_mode=2, old_ruler_mode=2,
                     ruler_done=1, courtier_mode=1, open=1, draft=12345).items()}
            state.update(fixed)
            state.update({prefix + '_t_cruel': 1, prefix + '_sons': 2, prefix + '_convert_realm': 1})
            execute(definitions[prefix + '_randomize_character'])
            assert all(state[k] == v for k, v in fixed.items())
            assert state[prefix + '_convert_realm'] == 0
            assert refreshed == [prefix + '_ev.1']
            assert state[prefix + '_name_idx'] >= 1
            assert 1 <= state[prefix + '_culture_idx'] <= (8 if fantasy else 1)
            assert 1 <= state[prefix + '_age_idx'] <= 8
            if state[prefix + '_age_idx'] == 1:
                assert state[prefix + '_sons'] == state[prefix + '_daughters'] == 0
            if fantasy:
                assert condition(definitions[prefix + '_budget_valid']), (budget, gear, seed)
                assert value(prefix + '_count_gear') <= value(prefix + '_gear_cap_max')
                if gear == 'off': assert not any(k.startswith(prefix + '_g_') for k in state)
                if budget == 'strict':
                    assert not any(k.startswith(prefix + '_t_blood_of_') for k in state)
                    assert prefix + '_t_archmage_trait' not in state
            else:
                assert value(prefix + '_points_remaining') >= 0
            for category, cap in [('personality', 3), ('military', 1), ('congenital', 2)]:
                assert value(prefix + '_count_' + category) <= cap
            for trait, forbidden in conflicts.items():
                if trait in state:
                    assert not forbidden.intersection(state), (trait, forbidden.intersection(state), seed)
            identities.add((state[prefix + ('_race' if fantasy else '_culture_choice')], state[prefix + '_female']))
            stat_lines.add(tuple(state[prefix + '_' + k] for k in ('martial', 'finesse', 'charisma', 'zeal')))
            trait_lines.add(tuple(sorted(k for k in state if k.startswith(prefix + '_t_'))))
            homes.add(tuple(state[prefix + '_' + k] for k in ('married', 'sons', 'daughters', 'wealthy', 'beloved')))
            religions.add(state[prefix + '_religion'])
    assert len(identities) > 10 and len(stat_lines) > 10 and len(trait_lines) > 10
    assert len(homes) > 5 and len(religions) > 5
    print(f'{root.resolve().name}: PASS - {len(modes) * a.seeds} rolls; valid budgets/caps, varied whole builds, placement preserved, one draft refresh.')


run_build(ROOT, 'ivcc', 'icc', False)
if a.omniluxia:
    run_build(a.omniluxia, 'omni_cc', 'omni_char_creator', True)
