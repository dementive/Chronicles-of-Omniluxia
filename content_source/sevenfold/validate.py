"""Static checks and small interpreted regressions. This is not the Imperator engine.

Run from the mod root: python content_source/sevenfold/validate.py
"""
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[2]
TOKEN = re.compile(r'\s+|#[^\n]*|"(?:\\.|[^"\\])*"|[{}]|>=|<=|!=|[=<>]|[^\s{}=<>!#"]+')


def parse(text):
    tokens = [m[0] for m in TOKEN.finditer(text.lstrip('\ufeff'))
              if not m[0].isspace() and not m[0].startswith('#')]
    i = 0

    def block(nested=False):
        nonlocal i
        out = []
        while i < len(tokens):
            key = tokens[i]
            i += 1
            if key == '}':
                assert nested, 'unexpected closing brace'
                return out
            if key == '{':
                out.append((None, '=', block(True)))  # Tagged literals, e.g. hsv { ... }.
                continue
            if i < len(tokens) and tokens[i] in ('=', '>=', '<=', '>', '<', '!='):
                op = tokens[i]
                i += 1
                value = tokens[i]
                i += 1
                value = block(True) if value == '{' else value.strip('"')
                out.append((key, op, value))
            else:
                out.append((None, '=', key))  # Lists such as on_actions.
        assert not nested, 'unclosed brace'
        return out

    return block()


def load(folder):
    return {k: v for p in (ROOT / folder).glob('omni_sevenfold*.txt')
            for k, op, v in parse(p.read_text(encoding='utf-8-sig')) if isinstance(v, list)}


TRIGGERS = load('common/scripted_triggers')
VALUES = load('common/script_values')
EFFECTS = load('common/scripted_effects')


class Model:
    """Execute the subset used by voting, appointment and yearly-delta script values.

    Fail on unsupported statements rather than silently assuming they succeed.
    """
    def __init__(self, countries, **globals_):
        self.countries = countries
        self.globals = globals_
        self.scopes = {}
        self.world_visits = 0
        self.events = []

    def ref(self, name, current, previous=None):
        if name == 'this':
            return current
        if name == 'prev':
            return previous
        if name.startswith('prev.'):
            return previous[name[5:]]
        if name == 'root':
            return self.scopes.get('root')
        if name.startswith('scope:'):
            key, _, field = name[6:].partition('.')
            target = self.scopes.get(key)
            return target.get(field) if field and target else target
        if name.startswith('global_var:'):
            return self.globals.get(name[11:])
        if name.startswith('var:'):
            return current.get(name[4:])
        try:
            return float(name)
        except ValueError:
            pass
        if isinstance(current, dict) and name in current:
            return current[name]
        if name in VALUES:
            return self.value(VALUES[name], current, previous)
        return name

    @staticmethod
    def compare(a, op, b):
        if op == '=':
            return a is b if isinstance(a, dict) or isinstance(b, dict) else a == b
        return {'>': lambda: a > b, '<': lambda: a < b,
                '>=': lambda: a >= b, '<=': lambda: a <= b, '!=': lambda: a != b}[op]()

    def condition(self, body, current, previous=None):
        return all(self.term(k, op, v, current, previous) for k, op, v in body)

    def term(self, k, op, v, c, p):
        if k == 'AND':
            return self.condition(v, c, p)
        if k in ('OR', 'NOT', 'NOR'):
            terms = [self.term(a, b, d, c, p) for a, b, d in v]
            return any(terms) if k == 'OR' else not any(terms)
        if k in ('any_country', 'any_neighbour_country', 'any_current_war', 'any_war_attacker', 'any_war_defender', 'any_war_participant'):
            conditions = [(a, b, d) for a, b, d in v if a != 'count']
            fields = {'any_neighbour_country': 'neighbors', 'any_current_war': 'wars_detail',
                      'any_war_attacker': 'attackers', 'any_war_defender': 'defenders', 'any_war_participant': 'participants'}
            pool = self.countries if k == 'any_country' else c.get(fields[k], [])
            if k == 'any_country': self.world_visits += len(pool)
            n = sum(self.condition(conditions, country, c) for country in pool)
            counts = [(a, b, d) for a, b, d in v if a == 'count']
            return all(self.compare(n, b, float(d)) for a, b, d in counts) if counts else n > 0
        if k == 'trigger_if':
            limit = next(d for a, b, d in v if a == 'limit')
            return not self.condition(limit, c, p) or self.condition([(a, b, d) for a, b, d in v if a != 'limit'], c, p)
        if k in TRIGGERS:
            return self.condition(TRIGGERS[k], c, p) == (v == 'yes')
        if k == 'opinion':
            target = self.ref(next(d for a, b, d in v if a == 'target'), c, p)
            _, cmp, threshold = next(x for x in v if x[0] == 'value')
            return self.compare(c.get('opinions', {}).get(target['name'], 0), cmp, float(threshold))
        if k == 'exists':
            return self.ref(v, c, p) is not None
        if k == 'has_global_variable':
            return v in self.globals
        if k in ('has_variable', 'has_country_modifier'):
            return v in c
        if isinstance(v, list):
            target = self.ref(k, c, p)
            assert isinstance(target, dict), (k, target)
            return self.condition(v, target, c)
        if k in ('alliance_with', 'war_with', 'is_guaranteed_by', 'in_diplomatic_range'):
            fields = {'alliance_with': 'allies', 'war_with': 'wars', 'is_guaranteed_by': 'guarantors', 'in_diplomatic_range': 'in_range'}
            return self.ref(v, c, p)['name'] in c.get(fields[k], [])
        assert k in c or k in VALUES or k.startswith(('var:', 'global_var:')) or k == 'this', k
        return self.compare(self.ref(k, c, p), op, self.ref(v, c, p))

    def value(self, body, c, p=None, total=0):
        branch_taken = False
        for k, op, v in body:
            if k in ('if', 'else_if', 'else'):
                limit = next((d for a, b, d in v if a == 'limit'), [])
                passed = self.condition(limit, c, p)
                execute = passed if k == 'if' else not branch_taken and passed
                if k == 'if':
                    branch_taken = False
                if execute:
                    total = self.value([(a, b, d) for a, b, d in v if a != 'limit'], c, p, total)
                    branch_taken = True
                continue
            if k == 'every_country':
                limit = next(d for a, b, d in v if a == 'limit')
                for country in self.countries:
                    self.world_visits += 1
                    if self.condition(limit, country, c):
                        total = self.value([(a, b, d) for a, b, d in v if a != 'limit'], country, c, total)
                continue
            operand = self.value(v, c, p) if isinstance(v, list) else self.ref(v, c, p)
            assert k in ('value', 'add', 'subtract', 'multiply', 'divide', 'min', 'max'), k
            if k == 'value': total = operand
            elif k == 'add': total += operand
            elif k == 'subtract': total -= operand
            elif k == 'multiply': total *= operand
            elif k == 'divide': total /= operand
            elif k == 'min': total = max(total, operand)
            elif k == 'max': total = min(total, operand)
        return total

    def effect(self, body, c, p=None):
        """Execute diplomacy's actual effect tree against mocked native relations, costs and offers."""
        branch_taken = False
        for k, op, v in body:
            if k in ('if', 'else_if', 'else'):
                limit = next((d for a, b, d in v if a == 'limit'), [])
                passed = self.condition(limit, c, p)
                execute = passed if k == 'if' else not branch_taken and passed
                if k == 'if': branch_taken = False
                if execute:
                    self.effect([(a, b, d) for a, b, d in v if a != 'limit'], c, p)
                    branch_taken = True
            elif k in EFFECTS:
                self.effect(EFFECTS[k], c, p)
            elif k == 'save_scope_as': self.scopes[v] = c
            elif k == 'set_variable':
                d = {a: value for a, b, value in v}
                c[d['name']] = self.ref(d['value'], c, p)
            elif k == 'remove_variable': c.pop(v, None)
            elif k == 'ordered_country':
                d = {a: value for a, b, value in v}
                self.world_visits += len(self.countries)
                selected = [x for x in self.countries if self.condition(d['limit'], x, c)]
                selected.sort(key=lambda x: self.ref(d['order_by'], x, c), reverse=True)
                for target in selected[:int(d['max'])]:
                    self.effect([(a, b, value) for a, b, value in v if a not in ('limit', 'order_by', 'max', 'check_range_bounds')], target, c)
            elif k in ('add_alliance', 'add_guarantee'):
                target = self.ref(v, c, p)
                if k == 'add_alliance':
                    c.setdefault('allies', []).append(target['name'])
                    target.setdefault('allies', []).append(c['name'])
                    target['num_active_relations'] += 1
                else: target.setdefault('guarantors', []).append(c['name'])
                c['num_active_relations'] += 1
            elif k == 'add_treasury': c['treasury'] += float(v)
            elif k in ('add_opinion', 'remove_opinion'):
                d = {a: value for a, b, value in v}
                target = self.ref(d['target'], c, p)
                opinion = d['modifier']
                modifiers = c.setdefault('opinion_modifiers', {}).setdefault(target['name'], {})
                mods = load('common/opinions')
                old = modifiers.pop(opinion, 0)
                delta = float(next(value for a, b, value in mods[opinion] if a == 'value')) if k == 'add_opinion' else 0
                modifiers[opinion] = delta
                c.setdefault('opinions', {})[target['name']] = c.get('opinions', {}).get(target['name'], 0) - old + delta
            elif k == 'add_country_modifier':
                d = {a: value for a, b, value in v}
                c[d['name']] = 1
            elif k == 'trigger_event': self.events.append((c['name'], next(d for a, b, d in v if a == 'id')))
            elif isinstance(v, list):
                target = self.ref(k, c, p)
                assert isinstance(target, dict), (k, target)
                self.effect(v, target, c)
            else: raise AssertionError((k, v))


def country(name, rank='prince', size=5, **extra):
    data = dict(name=name, government='sevenfold_' + rank, num_of_cities=size,
                has_land='yes', is_subject='no', tyranny=0, legitimacy=60,
                religion='helluvian', **{'culture.culture_group': 'werhenic'},
                is_ai='yes', war='no', num_active_relations=0, max_diplomatic_relations=5,
                treasury=200, manpower_percentage=0.75)
    data.update(extra)
    return data


def walk_terms(body):
    for key, op, value in body:
        yield key, op, value
        if isinstance(value, list):
            yield from walk_terms(value)


class Regressions(unittest.TestCase):
    def test_all_script_braces_and_event_localization(self):
        loc = set()
        for file in (ROOT / 'localization/english/Omniluxia').glob('omni_sevenfold*.yml'):
            assert file.read_bytes().startswith(b'\xef\xbb\xbf'), file
            for key in re.findall(r'^\s+([^\s:]+):\d+', file.read_text(encoding='utf-8-sig'), re.M):
                self.assertNotIn(key, loc, key)
                loc.add(key)
        for folder in ('common/scripted_effects', 'common/scripted_triggers', 'common/script_values',
                       'common/scripted_guis', 'common/customizable_localization', 'common/on_action', 'common/wargoals', 'common/governments', 'common/opinions', 'common/modifiers', 'events', 'decisions'):
            for file in (ROOT / folder).glob('omni_sevenfold*.txt'):
                raw = file.read_bytes()
                self.assertTrue(raw.startswith(b'\xef\xbb\xbf'), str(file))
                text = raw.decode('utf-8-sig')
                self.assertNotIn('\ufeff', text, str(file))
                self.assertFalse(text.startswith('\u00ef\u00bb\u00bf'), str(file))
                if folder == 'common/scripted_triggers':
                    for key, op, value in walk_terms(parse(text)):
                        self.assertFalse(key in VALUES and op != '=', (file, key, op))
                parse(text)
                if folder == 'events':
                    for key in re.findall(r'(?:title|desc|name|custom_tooltip)\s*=\s*"(omni_[^"]+)"', file.read_text(encoding='utf-8-sig')):
                        self.assertIn(key, loc, (file, key))
        parse((ROOT / 'gui/omni_sevenfold.gui').read_text(encoding='utf-8-sig'))

    def test_imperial_news_stays_in_luxterra(self):
        audience = TRIGGERS['omni_lux_news_audience_trigger']
        self.assertIn(('capital_scope', '=', [('is_in_luxterra', '=', 'yes')]), audience)
        for body in EFFECTS.values():
            for key, op, value in walk_terms(body):
                if key == 'every_country':
                    limit = next((v for k, o, v in value if k == 'limit'), [])
                    if ('is_ai', '=', 'no') in limit:
                        self.assertIn(('omni_lux_news_audience_trigger', '=', 'yes'), limit)
        events = load('events')
        for event in ('omni_lux_emp.12', 'omni_lux_emp.13'):
            trigger = next(v for k, o, v in events[event] if k == 'trigger')
            self.assertIn(('omni_lux_news_audience_trigger', '=', 'yes'), trigger)
            self.assertIn(('omni_lux_is_member_trigger', '=', 'yes'), trigger)

    def test_all_visible_imperial_events_reject_unrelated_overseas_country(self):
        unrelated = country('mycelar', 'outside', capital_scope={'is_in_luxterra': 'no'})
        emperor = country('emperor', 'emperor')
        aggressor = country('actual_conqueror', 'outside')
        model = Model([unrelated, emperor, aggressor])
        model.scopes.update(unlawful_aggressor=aggressor, demanding_emperor=emperor)
        visible = 0
        for name, body in load('events').items():
            if ('hidden', '=', 'yes') in body:
                continue
            visible += 1
            trigger = next((v for k, o, v in body if k == 'trigger'), None)
            self.assertIsNotNone(trigger, name)
            if name != 'omni_lux_emp.2':
                self.assertIn(('omni_lux_news_audience_trigger', '=', 'yes'), trigger, name)
            self.assertFalse(model.condition(trigger, unrelated), name)
        self.assertEqual(visible, 80)
        demand = next(v for k, o, v in load('events')['omni_lux_emp.2'] if k == 'trigger')
        self.assertTrue(model.condition(demand, aggressor))
        del model.scopes['demanding_emperor']
        self.assertFalse(model.condition(demand, unrelated))

    def test_imperial_news_geography(self):
        model = Model([])
        for location, expected in [('yes', True), ('no', False)]:
            realm = country('realm', capital_scope={'is_in_luxterra': location})
            self.assertEqual(model.condition(TRIGGERS['omni_lux_news_audience_trigger'], realm), expected)

    def test_hatred_threshold_and_self(self):
        voter, candidate = country('voter', 'elector'), country('candidate')
        m = Model([voter, candidate]); m.scopes['voter'] = voter
        for opinion, allowed in [(-200, False), (-100, False), (-99, True)]:
            voter['opinions'] = {'candidate': opinion}
            self.assertEqual(m.condition(TRIGGERS['omni_lux_acceptable_candidate_trigger'], candidate), allowed)
        self.assertTrue(m.condition(TRIGGERS['omni_lux_acceptable_candidate_trigger'], voter))
        candidate['is_subject'] = 'yes'
        self.assertFalse(m.condition(TRIGGERS['omni_lux_acceptable_candidate_trigger'], candidate))

    def test_size_cap_fear_and_campaign_score(self):
        voter, emperor = country('v', 'elector'), country('e', 'emperor', 15)
        m = Model([voter, emperor]); m.scopes['voter'] = voter
        def score(): return m.value(VALUES['omni_lux_elector_score_value'], emperor)
        base = score()
        emperor['num_of_cities'] = 30
        self.assertEqual(score(), base)
        emperor['num_of_cities'] = 31
        self.assertEqual(score(), base - 30)
        emperor['num_of_cities'] = 61
        self.assertEqual(score(), base - 60)
        voter['omni_lux_campaign_backing'] = emperor
        m.globals['omni_lux_campaign_active'] = 1
        self.assertEqual(score(), base + 10)
        del m.globals['omni_lux_campaign_active']
        m.globals['omni_lux_campaign_counting'] = 1
        self.assertEqual(score(), base + 10)
        del m.globals['omni_lux_campaign_counting']
        self.assertEqual(score(), base - 60)

    def test_one_vote_always_beats_territory(self):
        big, small, voter = country('big', 'emperor', 5000), country('small', size=1), country('v', 'elector')
        voter['omni_lux_vote'] = small
        m = Model([big, small, voter])
        self.assertGreater(m.value(VALUES['omni_lux_candidate_election_score'], small),
                           m.value(VALUES['omni_lux_candidate_election_score'], big))

    def test_empty_seat_penalty_zero_through_seven(self):
        for seats in range(8):
            m = Model([country(str(i), 'elector') for i in range(seats)])
            self.assertEqual(m.value(VALUES['omni_lux_elector_seat_delta_value'], {}), seats - 7)

    def test_appointment_fallback_and_new_admission(self):
        prince, city = country('p'), country('new', 'free_city', 1)
        m = Model([prince, city])
        trigger = TRIGGERS['omni_lux_elector_appointment_trigger']
        self.assertTrue(m.condition(trigger, prince))
        self.assertFalse(m.condition(trigger, city))
        prince['is_subject'] = 'yes'
        self.assertTrue(m.condition(trigger, city))
        city['is_subject'] = 'yes'
        self.assertFalse(m.condition(trigger, city))

    def test_hereditary_three_versus_four_opponents(self):
        # Evaluate the actual hereditary branch's limit, including death-only and eligibility gates.
        election = EFFECTS['omni_lux_run_election_effect']
        inner = next(v for k, op, v in election if k == 'if')
        branch = next(v for k, op, v in inner if k == 'if' and
                      'omni_lux_hereditary' in str(v))
        limit = next(v for k, op, v in branch if k == 'limit')
        emperor = country('emperor', 'emperor')
        voters = [country(str(i), 'elector') for i in range(7)]
        m = Model([emperor] + voters, omni_lux_emperor=emperor, omni_lux_hereditary=1, omni_lux_death_succession=1)
        m.scopes['old_emperor'] = emperor
        for i, voter in enumerate(voters): voter['omni_lux_vote'] = emperor if i >= 3 else voter
        self.assertTrue(m.condition(limit, emperor))
        del voters[0]['omni_lux_vote']  # An abstention remains one of the three opponents.
        self.assertTrue(m.condition(limit, emperor))
        voters[3]['omni_lux_vote'] = voters[3]
        self.assertFalse(m.condition(limit, emperor))

        voters[3]['omni_lux_vote'] = emperor
        del m.globals['omni_lux_death_succession']
        self.assertFalse(m.condition(limit, emperor))
        m.globals['omni_lux_death_succession'] = 1
        emperor['is_subject'] = 'yes'
        self.assertFalse(m.condition(limit, emperor))

    def test_stale_campaign_and_hated_offer(self):
        voter, candidate = country('voter', 'elector'), country('candidate')
        heir = {'name': 'heir'}
        m = Model([voter, candidate], omni_lux_campaign_active=heir)
        m.scopes.update(campaign_heir=heir, campaign_candidate=candidate)
        trigger = TRIGGERS['omni_lux_campaign_offer_valid_trigger']
        self.assertTrue(m.condition(trigger, voter))
        voter['opinions'] = {'candidate': -100}
        self.assertFalse(m.condition(trigger, voter))
        voter['opinions'] = {}
        m.globals['omni_lux_campaign_active'] = {'name': 'later heir'}
        self.assertFalse(m.condition(trigger, voter))

    def test_war_needs_both_result_callbacks(self):
        event = load('events')['omni_lux_war.1']
        immediate = next(v for k, op, v in event if k == 'immediate')
        branch = next(v for k, op, v in immediate if k == 'if')
        limit = next(v for k, op, v in branch if k == 'limit')
        emperor, loser = country('emperor', 'emperor'), country('loser')
        loser['omni_lux_crown_war'] = emperor
        loser['omni_lux_crown_war_lost'] = 1
        m = Model([emperor, loser], omni_lux_emperor=emperor)
        self.assertFalse(m.condition(limit, loser))

        loser['omni_lux_crown_war_won'] = 1
        self.assertTrue(m.condition(limit, loser))
        loser['wars'] = ['emperor']
        self.assertFalse(m.condition(limit, loser))


    def test_stewardship_non_emperors_and_players_do_no_work(self):
        for rank, ai in [('prince', 'yes'), ('elector', 'yes'), ('emperor', 'no')]:
            c = country('test', rank, is_ai=ai)
            m = Model([c], omni_lux_emperor=c)
            m.effect(EFFECTS['omni_lux_ai_stewardship_effect'], c)
            self.assertEqual(m.world_visits, 0)
            self.assertNotIn('omni_lux_stewardship_cd', c)

    def test_annual_diplomacy_bounded_and_not_repeatable(self):
        emperor = country('e', 'emperor', 30)
        elector = country('v', 'elector', in_range=['e'], opinions={'e': 30})
        city = country('c', 'free_city', 1, in_range=['e'])
        emperor['opinions'] = {'v': 30}
        # Mock 2,000 nonmembers to exercise iteration bounds, not to benchmark the native engine.
        outsiders = [country('o' + str(i), 'outside', 50) for i in range(2000)]
        m = Model([emperor, elector, city] + outsiders, omni_lux_emperor=emperor)
        m.effect(EFFECTS['omni_lux_ai_stewardship_effect'], emperor)
        self.assertEqual(city['guarantors'], ['e'])
        self.assertEqual(elector['allies'], ['e'])
        self.assertEqual(emperor['num_active_relations'], 2)
        self.assertEqual(emperor['treasury'], 145)
        self.assertEqual(city['treasury'], 230)
        self.assertLessEqual(m.world_visits, 8 * len(m.countries))
        previous_visits = m.world_visits
        m.effect(EFFECTS['omni_lux_ai_stewardship_effect'], emperor)
        self.assertEqual(m.world_visits, previous_visits)
        self.assertEqual(emperor['treasury'], 145)

    def test_alliance_player_offer_can_be_accepted_after_cooldown_set(self):
        emperor = country('e', 'emperor', 30, opinions={'v': 30})
        elector = country('v', 'elector', is_ai='no', in_range=['e'], opinions={'e': 30})
        m = Model([emperor, elector], omni_lux_emperor=emperor)
        m.effect(EFFECTS['omni_lux_ai_stewardship_effect'], emperor)
        self.assertIn(('v', 'omni_lux_stewardship.1'), m.events)
        self.assertNotIn('allies', elector)
        self.assertIn('omni_lux_alliance_offer_cd', elector)
        self.assertTrue(m.condition(TRIGGERS['omni_lux_electoral_ally_eligible_trigger'], elector))
        self.assertFalse(m.condition(TRIGGERS['omni_lux_electoral_ally_target_trigger'], elector))
        elector['num_active_relations'] = elector['max_diplomatic_relations']
        self.assertFalse(m.condition(TRIGGERS['omni_lux_electoral_ally_eligible_trigger'], elector))

    def test_protection_targets_and_diplomatic_capacity(self):
        emperor, city = country('e', 'emperor', 30), country('c', 'free_city', 1, in_range=['e'])
        m = Model([emperor, city], omni_lux_emperor=emperor)
        m.scopes['steward'] = emperor
        trigger = TRIGGERS['omni_lux_guarantee_target_trigger']
        self.assertTrue(m.condition(trigger, city))
        city['opinions'] = {'e': -200}  # Protecting the estates is a duty, not a religious/opinion reward.
        self.assertTrue(m.condition(trigger, city))
        emperor['num_active_relations'] = 5
        self.assertFalse(m.condition(trigger, city))
        emperor['num_active_relations'] = 0
        city['num_of_cities'] = 6
        self.assertFalse(m.condition(trigger, city))
        city['num_of_cities'] = 1; city['is_subject'] = 'yes'
        self.assertFalse(m.condition(trigger, city))

    def test_protection_priority_favors_exposed_free_cities(self):
        emperor = country('e', 'emperor', 30)
        city, prince, outsider = country('c', 'free_city', 1), country('p', 'prince', 2), country('o', 'outside', 30)
        city['neighbors'] = [outsider]
        m = Model([emperor, city, prince, outsider], omni_lux_emperor=emperor)
        self.assertGreater(m.value(VALUES['omni_lux_estate_protection_priority'], city),
                           m.value(VALUES['omni_lux_estate_protection_priority'], prince))

    def test_internal_external_and_stale_defense_calls(self):
        emperor, defender, attacker = country('e', 'emperor'), country('d', 'prince', 3), country('a', 'elector', 20)
        war = dict(is_civil_war='no', defenders=[defender], attackers=[attacker], participants=[defender, attacker])
        m = Model([emperor, defender, attacker], omni_lux_emperor=emperor)
        m.scopes.update(imperial_defender=defender, omni_lux_defense_war=war)
        trigger = TRIGGERS['omni_lux_can_answer_defense_trigger']
        self.assertTrue(m.condition(trigger, emperor))
        defender['num_of_cities'] = 6
        self.assertFalse(m.condition(trigger, emperor))
        attacker['government'] = 'feudal_monarchy'
        self.assertTrue(m.condition(trigger, emperor))
        war['participants'].append(emperor)
        self.assertFalse(m.condition(trigger, emperor))
        war['participants'].remove(emperor); war['is_civil_war'] = 'yes'
        self.assertFalse(m.condition(trigger, emperor))

    def test_war_answer_deduplicates_allied_defenders(self):
        hook = load('common/on_action')['omni_lux_defense_check_monthly']
        effect = next(v for k, op, v in hook if k == 'effect')
        selection = next(v for k, op, v in effect if k == 'random_current_war')
        limit = next(v for k, op, v in selection if k == 'limit')
        emperor, defender, attacker = country('e', 'emperor'), country('d'), country('a', 'outside')
        war = dict(is_civil_war='no', defenders=[defender], attackers=[attacker], participants=[defender, attacker])
        m = Model([emperor, defender, attacker], omni_lux_emperor=emperor)
        m.scopes['imperial_defender'] = defender
        self.assertTrue(m.condition(limit, war))
        war['omni_lux_defense_answered'] = emperor
        self.assertFalse(m.condition(limit, war))
        war['omni_lux_defense_answered'] = country('former_emperor', 'prince')
        self.assertTrue(m.condition(limit, war))

    def test_agenda_loss_and_ruler_tokens(self):
        ruler = {'name': 'ruler'}
        emperor, estate = country('e', 'emperor', current_ruler=ruler), country('p')
        emperor.update(omni_lux_reign_agenda=1, omni_lux_agenda_ruler=ruler, omni_lux_agenda_member_baseline=2)
        m = Model([emperor, estate], omni_lux_emperor=emperor)
        trigger = TRIGGERS['omni_lux_agenda_success_trigger']
        self.assertTrue(m.condition(trigger, emperor))
        emperor['omni_lux_agenda_member_lost'] = 1
        m.countries.append(country('new admission'))
        self.assertFalse(m.condition(trigger, emperor))
        del emperor['omni_lux_agenda_member_lost']
        emperor['omni_lux_reign_agenda'] = 2
        self.assertTrue(m.condition(trigger, emperor))
        emperor['current_ruler'] = {'name': 'successor'}
        self.assertFalse(m.condition(trigger, emperor))

    def test_stewardship_performance_structure(self):
        hooks = load('common/on_action')
        gate = hooks['omni_lux_stewardship_yearly']
        limit = next(v for k, op, v in gate if k == 'trigger')
        self.assertIn(('government', '=', 'sevenfold_emperor'), limit)
        on_action_text = (ROOT / 'common/on_action/omni_sevenfold_stewardship.txt').read_text()
        self.assertNotRegex(on_action_text, r'(daily|weekly|monthly)_country_pulse')
        effect_text = (ROOT / 'common/scripted_effects/omni_sevenfold_stewardship.txt').read_text()
        self.assertNotRegex(effect_text, r'\bwhile\s*=')
        def visit(body):
            for k, op, v in body:
                if k == 'ordered_country': self.assertIn(('max', '=', '1'), v)
                if isinstance(v, list): visit(v)
        visit(EFFECTS['omni_lux_ai_stewardship_effect'])

    def test_existing_alliances_and_guarantees_respect_policy_caps(self):
        emperor = country('e', 'emperor', 30, max_diplomatic_relations=20, num_active_relations=5)
        electors = [country('v' + str(i), 'elector', in_range=['e'], opinions={'e': 30}) for i in range(3)]
        estates = [country('p' + str(i), 'prince', 1, in_range=['e']) for i in range(4)]
        emperor['allies'] = [x['name'] for x in electors[:2]]
        emperor['opinions'] = {x['name']: 30 for x in electors}
        for x in electors[:2]: x['allies'] = ['e']
        for x in estates[:3]: x['guarantors'] = ['e']
        m = Model([emperor] + electors + estates, omni_lux_emperor=emperor)
        m.effect(EFFECTS['omni_lux_ai_stewardship_effect'], emperor)
        self.assertEqual(m.value(VALUES['omni_lux_electoral_ally_count'], emperor), 2)
        self.assertEqual(m.value(VALUES['omni_lux_estate_guarantee_count'], emperor), 3)
        self.assertNotIn('guarantors', estates[3])
        self.assertNotIn('allies', electors[2])

    def test_no_free_subsidies_when_treasury_is_empty(self):
        emperor = country('e', 'emperor', 30, treasury=0)
        estate = country('p', 'prince', 1, in_range=['e'])
        m = Model([emperor, estate], omni_lux_emperor=emperor)
        m.effect(EFFECTS['omni_lux_ai_stewardship_effect'], emperor)
        self.assertEqual(estate['guarantors'], ['e'])
        self.assertEqual(emperor['treasury'], 0)
        self.assertEqual(estate['treasury'], 200)
        self.assertNotIn('omni_lux_estate_safeguards_mod', estate)



if __name__ == '__main__':
    unittest.main(verbosity=2)
