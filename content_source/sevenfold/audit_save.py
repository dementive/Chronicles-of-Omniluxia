"""Read-only census of starting Crown members in a plain-text Imperator save.

Usage: python content_source/sevenfold/audit_save.py "path/to/autosave.rome"
Former-capital ownership is evidence of conquest, not proof of who annexed a realm.
"""
from collections import Counter
from pathlib import Path
import re
import sys

root = Path(__file__).resolve().parents[2]
setup = (root / 'setup/main/02_countries.txt').read_text(encoding='utf-8-sig')
starting_tags = {
    m[1] for m in re.finditer(r'^\t\t(\w+)\s*=\s*\{(.*?)^\t\t\}', setup, re.M | re.S)
    if 'government = sevenfold_' in m[2]
}
save = Path(sys.argv[1]).read_text(encoding='utf-8-sig')
country_start = save.index('\ncountry={')
province_start = save.index('\nprovinces={')
countries = {
    m[1]: m[2]
    for m in re.finditer(r'^\t\t(\d+)=\{\n(.*?)^\t\t\}', save[country_start:province_start], re.M | re.S)
    if re.search(r'^\t\t\ttag=', m[2], re.M)
}


def field(body, name):
    match = re.search(r'^\t\t\t' + re.escape(name) + r'=(.*)', body, re.M)
    return match[1].strip('"') if match else '?'


owners = Counter()
province_owners = {}
for match in re.finditer(r'^\t(\d+)=\{\n(.*?)^\t\}', save[province_start:], re.M | re.S):
    owner = re.search(r'^\t\towner=(\d+)', match[2], re.M)
    if owner:
        owners[owner[1]] += 1
        province_owners[match[1]] = owner[1]

print(re.search(r'^date=(.*)', save, re.M)[0])
print('tag,territories,government,former_capital_current_owner')
living = Counter()
landless = 0
for cid, body in countries.items():
    tag = field(body, 'tag')
    government = field(body, 'government_key')
    if owners[cid] and government.startswith('sevenfold_'):
        living[government] += 1
    if tag not in starting_tags:
        continue
    capital_owner = province_owners.get(field(body, 'capital'))
    capital_tag = field(countries.get(capital_owner, ''), 'tag')
    print(f'{tag},{owners[cid]},{government},{capital_tag}')
    landless += owners[cid] == 0
print('Living Crown members:', dict(living))
print('Landless starting members:', landless, 'of', len(starting_tags))
