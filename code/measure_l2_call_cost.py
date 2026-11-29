#!/usr/bin/env python3
"""measure_l2_call_cost.py — real token usage + latency per canonical L2 call.

Prompt template, TYPE_RULES, clean_props are copied VERBATIM from
run_glm5turbo_l2.py (build_prompt). The module is NOT imported — it has no
__main__ guard and would re-run the full 2,639-call experiment.

Sample: stratified by entity type (2 pairs per type) from dataset_v3_cleaned.json.
API params identical to the checkpoint runs: model glm-5-turbo, temperature 0.1,
max_tokens 4096.

Output: results/l2_call_cost_gt2.json
"""
import json, os, re, time, urllib.request, urllib.error

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
RES = os.path.join(BASE, 'results')

_env = {}
with open(os.environ.get('ENV_FILE', '/root/.hermes/.env')) as f:
    for line in f:
        if '=' in line:
            k, v = line.strip().split('=', 1)
            _env[k] = v
API_KEY = _env.get('GLM_API_KEY', '')
API_URL = _env.get('GLM_BASE_URL', 'https://api.z.ai').rstrip('/') + '/chat/completions'
MODEL = 'glm-5-turbo'

ds = json.load(open(os.path.join(BASE, 'data', 'dataset_v3_cleaned.json')))
fragments = json.load(open(os.path.join(BASE, 'data', 'entity_fragments.json')))['fragments']

USELESS_VALUES = {'', 'None', '__EMPTY__', 'N/A', 'null', '[]'}

def clean_props(props):
    cleaned = {}
    for k, v in props.items():
        s = str(v).strip().strip('"')
        if s in USELESS_VALUES:
            continue
        cleaned[k] = s
    return cleaned

TYPE_RULES = {
    "equipment": """Judging rules for EQUIPMENT (ships, aircraft, vehicles, weapons, radar):
- Hull number / designation (e.g. CVN-78, DDG-51) is the strongest identifier. Same designation = same equipment.
- Same ship/aircraft with different name spellings = same (e.g. "USS Gerald Ford" vs "USS Gerald R. Ford").
- Different hull numbers = different equipment, even if same class.
- Same name but different type (e.g. a ship vs an aircraft both called "Enterprise") = different.""",

    "person": """Judging rules for PERSON:
- Same full name + same rank/role + same organization = same person.
- Same name + different nationality or different era (decades apart) = likely different.
- Name variations (e.g. "Pete Hegseth" vs "Pete Brian Hegseth") = same if context matches.
- Generic titles (e.g. "Secretary of Defense") without name = different placeholder entities.""",

    "organization": """Judging rules for ORGANIZATION (military units, companies, government agencies):
- Same unit designation/number (e.g. "VFA-27", "Carrier Air Wing 8") = same organization.
- Same name + same region/industry = same.
- Parent and subsidiary (e.g. "BAE Systems" vs "BAE Systems Naval Ships") = different entities.
- Different level of the same hierarchy (e.g. "US Navy" vs "7th Fleet") = different.""",

    "location": """Judging rules for LOCATION (ports, bases, cities, regions):
- Same coordinates = same location.
- Same name + same region/country = likely same.
- Same name but different country (e.g. "Springfield, VA" vs "Springfield, IL") = different.
- A facility within a city (e.g. "Norfolk Naval Base" vs "Norfolk") = different if distinct.""",

    "event": """Judging rules for EVENT (exercises, operations, summits, incidents):
- Same name + same time period + same location = same event.
- Same name but different year or different participants = different event instance.
- Recurring events (e.g. "RIMPAC 2024" vs "RIMPAC 2026") = different.
- Generic names (e.g. "naval exercise") need strong contextual evidence to match.""",
}

DEFAULT_RULES = """Judging rules:
- Compare all available attributes systematically.
- Same name alone is not sufficient — need corroborating evidence.
- When in doubt, lean towards DIFFERENT (false merge is worse than false split)."""

def build_prompt(pd):
    etype = pd.get('type', '')
    rules = TYPE_RULES.get(etype, DEFAULT_RULES)
    cp_a = clean_props(pd.get('props_a', {}))
    cp_b = clean_props(pd.get('props_b', {}))

    def fmt_fragments(frags, name):
        if not frags:
            return f"  (No source text available for this entity)"
        lines = []
        for i, f in enumerate(frags[:2]):
            lines.append(f"  [{i+1}] {f}")
        return "\n".join(lines)

    props_str_a = json.dumps(cp_a, ensure_ascii=False, indent=2)
    props_str_b = json.dumps(cp_b, ensure_ascii=False, indent=2)

    return f"""You are an expert entity resolution system for a military/naval intelligence knowledge graph.
Determine if two entities are the SAME real-world entity or DIFFERENT entities.

Entity type: {etype}

{rules}

Entity A (name="{pd['name_a']}"):
Attributes:
{props_str_a}
Source text fragments (where this entity appeared in original articles):
{fmt_fragments(pd.get('frags_a', []), pd['name_a'])}

Entity B (name="{pd['name_b']}"):
Attributes:
{props_str_b}
Source text fragments (where this entity appeared in original articles):
{fmt_fragments(pd.get('frags_b', []), pd['name_b'])}

Based on the attributes AND the source text evidence above, are these the SAME entity or DIFFERENT entities?

Answer with exactly one word: "SAME" or "DIFFERENT" """

def call(prompt):
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.1,
        "max_tokens": 4096,
    }).encode()
    req = urllib.request.Request(API_URL, data=body)
    req.add_header("Authorization", f"Bearer {API_KEY}")
    req.add_header("Content-Type", "application/json")
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read())
    lat = time.time() - t0
    content = data['choices'][0]['message']['content'].strip()
    content = re.sub(r'<think>.*?</think>', '', content, flags=re.DOTALL).strip()
    usage = data.get('usage', {})
    return {
        'latency_s': round(lat, 2),
        'prompt_tokens': usage.get('prompt_tokens'),
        'completion_tokens': usage.get('completion_tokens'),
        'verdict': content[:20],
        'chars': len(prompt),
    }

# stratified sample: 2 pairs per type
import random
random.seed(42)
by_type = {}
for r in ds['same_type_pairs']:
    by_type.setdefault(r['type_a'], []).append(r)
sample = []
for t, rows in sorted(by_type.items()):
    sample.extend(random.sample(rows, 2))

records = []
for r in sample:
    pd = {
        'pair_id': r['pair_id'],
        'name_a': r.get('name_a', ''), 'name_b': r.get('name_b', ''),
        'type': r.get('type_a', ''),
        'props_a': r.get('props_a', {}), 'props_b': r.get('props_b', {}),
        'frags_a': fragments.get(r.get('vid_a', ''), []),
        'frags_b': fragments.get(r.get('vid_b', ''), []),
    }
    try:
        rec = call(build_prompt(pd))
        rec.update({'pair_id': r['pair_id'], 'type': r['type_a']})
        records.append(rec)
        print(f"{r['type_a']:13s} {r['pair_id'][:20]:20s} lat={rec['latency_s']:6.2f}s in={rec['prompt_tokens']} out={rec['completion_tokens']} verdict={rec['verdict']}")
    except Exception as e:
        print('ERR', r['pair_id'], repr(e)[:200])
    time.sleep(2)

out = {
    'model': MODEL, 'endpoint': API_URL.replace(API_KEY, '***'),
    'n_calls': len(records),
    'params': {'temperature': 0.1, 'max_tokens': 4096},
    'records': records,
}
if records:
    import statistics as st
    out['avg_prompt_tokens'] = round(st.mean(r['prompt_tokens'] for r in records), 1)
    out['avg_completion_tokens'] = round(st.mean(r['completion_tokens'] for r in records), 1)
    out['avg_latency_s'] = round(st.mean(r['latency_s'] for r in records), 2)
    out['avg_prompt_chars'] = round(st.mean(r['chars'] for r in records), 0)
json.dump(out, open(os.path.join(RES, 'l2_call_cost_gt2.json'), 'w'), indent=1)
print('saved ->', os.path.join(RES, 'l2_call_cost_gt2.json'))
print('avg in/out tokens:', out.get('avg_prompt_tokens'), out.get('avg_completion_tokens'))
