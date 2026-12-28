"""Read-only checks for the eight New World / southern island event trees.

Run from the mod root: python tools/audit_new_world_mission_events.py
Checks script structure, task/event wiring, localization, actor preparation,
hidden character setup, distinct outcomes, and extra-silver affordability.
This is a static audit; it does not replace an in-game save/load smoke test.
"""
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
TREES = {
    'chivix': 'chivix', 'mui': 'kyosh_teshikshyo', 'temraja': 'temraja',
    'zsskarath': 'zsskarath', 'ulvenar': 'ulvenar',
    'southwatch': 'southwatch', 'manuskim': 'manuskim', 'kadjkar': 'kadjkar',
    'mycelorthal': 'mycelorthal',
}
TOKEN = re.compile(r'#[^\n]*|"(?:\\.|[^"\\])*"|>=|<=|!=|[{}=]|[^\s{}=#"<>!]+|[<>!]')

@dataclass
class Node:
    key: str
    value: str = ''
    children: list = field(default_factory=list)
    block: bool = False

    def get(self, key):
        return next((x for x in self.children if x.key == key), None)

    def all(self, key):
        return [x for x in self.children if x.key == key]

    def walk(self):
        yield self
        for child in self.children:
            yield from child.walk()

def parse(text):
    tokens=[m.group() for m in TOKEN.finditer(text) if not m.group().startswith('#')]
    i=0
    def body(nested=False):
        nonlocal i
        out=[]
        while i < len(tokens):
            key=tokens[i];i+=1
            if key=='}':
                if not nested: raise ValueError('Unexpected closing brace')
                return out
            if key=='{': raise ValueError('Unexpected opening brace')
            if i < len(tokens) and tokens[i] in ('=','>=','<=','>','<','!='):
                i+=1
                if i==len(tokens): raise ValueError('Missing assignment value')
                value=tokens[i];i+=1
                if value=='{':out.append(Node(key,children=body(True),block=True))
                else:out.append(Node(key,value.strip('"')))
            else:out.append(Node('',key.strip('"')))
        if nested:raise ValueError('Unclosed block')
        return out
    return Node('root',children=body(),block=True)

def read(path):
    return (ROOT/path).read_text(encoding='utf-8-sig')

def refs(node, key):
    return [x.value for x in node.walk() if x.key==key and not x.block]

def outcome(node, option_root=False):
    # The task preview is common to the choices and is already applied.
    children=[c for c in node.children if not (option_root and c.key in ('name','trigger','show_as_tooltip','ai_chance'))]
    return (node.key,node.value,tuple(outcome(c) for c in children))

def main():
    errors=[]
    def check(ok,msg):
        if not ok:errors.append(msg)
    localization={}
    for path in (ROOT/'localization/english').rglob('*.yml'):
        for m in re.finditer(r'^\s*([\w.\-]+):\d*\s*"(.*)"\s*$',path.read_text(encoding='utf-8-sig'),re.M):
            localization.setdefault(m[1],[]).append(m[2])
    effect_path='common/scripted_effects/omni_new_world_mission_cast.txt'
    effects=parse(read(effect_path))
    definitions={n.key:n for n in effects.children if n.block}
    helper_text=read(effect_path)
    check('omni_nw_prepare_mission_actor_effect' not in helper_text,'Runtime actor macros must be expanded before export')
    check('$' not in helper_text,'Unexpanded actor template parameter')
    check(len(definitions)==35,'Expected all 35 persistent mission actors')
    for name, actor in definitions.items():
        check(len(actor.children)==1 and actor.children[0].key=='hidden_effect',name+': actor creation must be wholly hidden')
        keys=[node.key for node in actor.walk()]
        for guard in ('is_alive','is_adult','is_ruler','prisoner','employer','has_variable','clear_saved_scope'):
            check(guard in keys,name+': actor revalidation missing '+guard)
        check(keys.count('create_character')==2,name+': expected first actor and successor creation paths')
        check(len(refs(actor,'save_scope_as'))==3,name+': missing identity reuse or successor scope')
    event_defs={}
    for path in (ROOT/'events').rglob('*.txt'):
        for event in re.findall(r'^([\w]+\.\d+)\s*=\s*\{',path.read_text(encoding='utf-8-sig'),re.M):
            event_defs.setdefault(event,[]).append(path)
    totals=Counter()
    for tree,mission_name in TREES.items():
        ep=f'events/mission_events/me_{tree}.txt'
        mp=f'common/missions/03_{mission_name}.txt'
        events=parse(read(ep))
        mission=parse(read(mp))
        event_nodes=[n for n in events.children if n.block]
        task_nodes=[n for root in mission.children for n in root.children if '_task_' in n.key and n.block]
        for task in task_nodes:
            completion=task.get('on_completion')
            calls=[]
            if completion:
                for trigger in (n for n in completion.walk() if n.key=='trigger_event'):
                    calls.append(trigger.get('id').value if trigger.block and trigger.get('id') else trigger.value)
            check(bool(calls),f'{task.key}: no completion event')
            for event in calls:check(len(event_defs.get(event,[]))==1,f'{task.key}: missing/duplicate {event}')
        tree_counts=Counter()
        for event in event_nodes:
            prefix=event.key+': '
            check(len(event_defs.get(event.key,[]))==1,prefix+'duplicate event definition')
            check(event.get('type') is not None and event.get('type').value=='country_event',prefix+'expected visible country event')
            check(event.get('hidden') is None,prefix+'event is hidden')
            immediate=event.get('immediate')
            check(immediate is not None,prefix+'no actor preparation')
            prepared=set()
            if immediate:
                check(all(n.key=='hidden_effect' for n in immediate.children),prefix+'actor setup is visible in tooltip')
                for n in immediate.walk():
                    if n.key.startswith('omni_nw_') and n.key.endswith('_effect'):
                        definition=definitions.get(n.key)
                        check(definition is not None,prefix+'undefined '+n.key)
                        if definition:
                            check(definition.get('hidden_effect') is not None,prefix+'actor setup must be hidden')
                            prepared.update(refs(definition,'save_scope_as'))
            for portrait in ('left_portrait','right_portrait'):
                node=event.get(portrait)
                if node and node.value.startswith('scope:'):
                    check(node.value[6:] in prepared,prefix+'unprepared portrait '+node.value)
                if node:check(not node.value.startswith('c:'),prefix+'portrait depends on a possibly conquered country')
            check(event.get('right_portrait') is not None,prefix+'missing scene participant')
            # Descriptions can consist of a base scene plus conditional callbacks.
            desc=event.get('desc')
            keys=refs(event,'title')+([desc.value] if desc and not desc.block else refs(desc,'desc') if desc else [])
            options=event.all('option')
            check(len(options)>=2,prefix+'fewer than two decisions')
            check(any(o.get('trigger') is None for o in options),prefix+'no unconditional fallback choice')
            signatures=[]
            for option in options:
                name=option.get('name');label=name.value if name else '<unnamed>'
                check(name is not None,prefix+'unnamed option')
                if name:keys.append(name.value)
                signatures.append(outcome(option, option_root=True))
                actual=Node('option',children=[x for x in option.children if x.key not in ('show_as_tooltip','trigger')],block=True)
                costs=[-int(x) for x in refs(actual,'add_treasury') if re.fullmatch(r'-\d+',x)]
                if costs:
                    condition=option.get('trigger')
                    funds=refs(condition,'treasury') if condition else []
                    check(any(x.isdigit() and int(x)>=sum(costs) for x in funds),prefix+label+' lacks affordability check')
                for tip in option.all('show_as_tooltip'):
                    check(not any(x.key=='create_character' or x.key in definitions for x in tip.walk()),prefix+'character setup in reward preview')
            check(len(set(signatures))==len(signatures),prefix+'choices have identical outcomes')
            keys += refs(event,'custom_tooltip')
            for key in keys:
                check(len(localization.get(key,[]))==1,prefix+'missing/duplicate localization '+key)
                if key in localization:
                    for scope in re.findall(r"SCOPE\.sChar\('([^']+)'\)",localization[key][0]):
                        check(scope in prepared,prefix+'unprepared prose participant '+scope)
                    check(not re.search(r"\{(?:captain|elder|steward|envoy|artisan)\}",localization[key][0]),prefix+'unexpanded prose template')
            for trigger in (n for n in event.walk() if n.key=='trigger_event'):
                target=trigger.get('id').value if trigger.block and trigger.get('id') else trigger.value
                check(len(event_defs.get(target,[]))==1,prefix+'broken follow-up '+target)
            tree_counts.update(events=1,choices=len(options))
        tree_counts['tasks']=len(task_nodes)
        totals.update(tree_counts)
        print(f'{mission_name}: {tree_counts["tasks"]} tasks, {tree_counts["events"]} events, {tree_counts["choices"]} choices')
    for message in errors:print('ERROR '+message)
    print(f'TOTAL: {totals["tasks"]} tasks, {totals["events"]} events, {totals["choices"]} choices; {len(errors)} errors')
    return bool(errors)

if __name__=='__main__':raise SystemExit(main())
