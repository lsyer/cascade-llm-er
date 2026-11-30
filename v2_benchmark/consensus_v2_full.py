#!/usr/bin/env python3
"""consensus_v2_full.py — full v2 consensus gold standard run (做法二, N=3,000).

Sample (seed 42):
  - 3,000 new pairs: same-type tight-universe, BOTH entities with fragments,
    NO v1-entity endpoint, stratified ~proportional by type with floors
    person 250 / equipment 350 (others min 150).
  - 709 anchors: all v1 pairs with both endpoints in the v2 graph
    (expert labels known; fragment status recorded, not filtered).

Judges: glm-5.3 (thinking, max_tokens 16000, temp 0.1, <=3 concurrent) and
qwen3.8-flash-next (thinking off, max_tokens 512, <=2 concurrent), canonical
annotation prompt with fragments. Incremental checkpoints, resume-safe.

Outputs: glm53_ckpt.json, qwen38_ckpt.json, consensus_v2_full.json
"""
import json, os, re, sys, time
import urllib.request
import concurrent.futures as cf
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
RELEASE = os.path.normpath(os.path.join(HERE, '..', 'release'))

_env = {}
with open(os.environ.get('ENV_FILE', '/root/.hermes/.env')) as f:
    for line in f:
        if '=' in line:
            k, v = line.strip().split('=', 1)
            _env[k] = v
GLM_KEY = _env['GLM_API_KEY']
GLM_URL = _env.get('GLM_BASE_URL', '').rstrip('/') + '/chat/completions'
QWEN_KEY = _env.get('QWEN_KEY', '')
QWEN_URL = 'http://www.netforger.com:8009/v1/chat/completions'

# ── data ──
FRAGS = json.load(open(os.path.join(HERE, 'fragments_v2.json')))
ds = json.load(open(os.path.join(RELEASE, 'data', 'dataset_v3_cleaned.json')))
gt = json.load(open(os.path.join(RELEASE, 'data', 'minec_ground_truth_v2.json')))
gtl = {r['pair_id']: r['final_label'] for r in gt['records']}
ents2 = json.load(open(os.path.join(HERE, 'entities_v2.json')))
tight = json.load(open(os.path.join(HERE, 'candidates_v2_tight.json')))
v1_vids = set()
for p in ds['same_type_pairs']:
    v1_vids.add(p['vid_a']); v1_vids.add(p['vid_b'])

import random
random.seed(42)

# new-pair pool
newpool = [c for c in tight if c['same_type']
           and FRAGS.get(c['vid_a']) and FRAGS.get(c['vid_b'])
           and c['vid_a'] not in v1_vids and c['vid_b'] not in v1_vids]
by_type = {}
for c in newpool:
    by_type.setdefault(c['type_a'], []).append(c)
for v in by_type.values():
    random.shuffle(v)

N_NEW = 3000
FLOORS = {'person': 250, 'equipment': 350}
quota = {}
for t, pool in by_type.items():
    quota[t] = FLOORS.get(t, min(150, len(pool)))
remaining = N_NEW - sum(quota.values())
prop = {t: len(pool) / len(newpool) for t, pool in by_type.items()}
# distribute remaining proportionally, clamped by pool size
while remaining > 0:
    give = {t: min(remaining, int(round(remaining * prop[t])), len(pool) - quota[t])
            for t in quota}
    step = sum(give.values())
    if step == 0:
        # proportional rounding stuck; give to largest capacity
        t = max(quota, key=lambda t: len(by_type[t]) - quota[t])
        quota[t] += min(remaining, len(by_type[t]) - quota[t])
        remaining = N_NEW - sum(quota.values())
        if remaining == 0 or all(len(by_type[t]) - quota[t] <= 0 for t in quota):
            break
        continue
    for t, g in give.items():
        quota[t] += g
    remaining -= step
sample_new = []
for t, n in quota.items():
    sample_new.extend(by_type[t][:n])
print('new-pair quotas:', {t: min(n, len(by_type[t])) for t, n in quota.items()},
      'total', len(sample_new), 'pool', len(newpool), flush=True)

anchors = [p for p in ds['same_type_pairs']
           if p['vid_a'] in ents2 and p['vid_b'] in ents2
           and gtl.get(p['pair_id']) in ('same', 'different')]
print('anchors:', len(anchors), flush=True)

tasks = []
for p in anchors:
    tasks.append({'role': 'anchor', 'pair_id': 'a_' + p['pair_id'], 'etype': p['type_a'],
                  'vid_a': p['vid_a'], 'vid_b': p['vid_b'],
                  'name_a': p['name_a'], 'name_b': p['name_b'], 'expert': gtl[p['pair_id']]})
for c in sample_new:
    tasks.append({'role': 'new', 'pair_id': c['pair_id'], 'etype': c['type_a'],
                  'vid_a': c['vid_a'], 'vid_b': c['vid_b'],
                  'name_a': c['name_a'], 'name_b': c['name_b'], 'expert': None})
print('total tasks:', len(tasks), flush=True)

# ── canonical prompt (verbatim from pilot) ──
TYPE_JUDGING_RULES = {
    "person": (
        "1. Timeline: Do their service periods overlap?\n"
        "2. Location: Are they associated with the same locations?\n"
        "3. Organization: Do they belong to the same military unit or organization?\n"
        "4. Social circle: Do they share connections to the same people?\n"
        "Key: Same name + different organization + different role → likely DIFFERENT."
    ),
    "equipment": (
        "1. Model/Designation: Same hull number or designation = same equipment.\n"
        "   Different hull number = ALWAYS different, regardless of name similarity.\n"
        "2. Deployment: Same home port or operating area?\n"
        "3. Parent unit: Same squadron, fleet, or command?\n"
        "4. Technical specs: Same class, variant, or model series?\n"
        "Key: Designation is the strongest identifier; KC-46 ≈ KC-46A but EA-18 ≠ EA-18G."
    ),
    "location": (
        "1. Coordinates: Same or very close geographic coordinates?\n"
        "2. Administrative hierarchy: Is one a sub-area or parent of the other?\n"
        "3. Containment: Could they be different names for the same place?\n"
        "4. Alias mapping: Are the names known synonyms?\n"
        "Key: Arabian Gulf = Persian Gulf, Formosa Strait = Taiwan Strait."
    ),
    "event": (
        "1. Time period: Same dates or overlapping timeframe?\n"
        "2. Location: Same region or geographic area?\n"
        "3. Participants: Same military units, ships, or personnel involved?\n"
        "4. Event type: Same category (operation, exercise, incident)?\n"
        "Key: Generic event names may refer to DIFFERENT occurrences.\n"
        "Different dates/locations/participants = ALWAYS different events."
    ),
    "organization": (
        "1. Organizational entity: Same institution or unit?\n"
        "2. Hierarchy level: Same level in command structure?\n"
        "3. Location: Same registered address or operating region?\n"
        "4. Business scope: Same industry or functional area?\n"
        "Key: Abbreviations may refer to different organizations.\n"
        "VFA-27 ≠ VA-27; check parent organization and mission."
    ),
}
NOISE_FIELDS = {"confidence", "created_at", "updated_at", "aliases", "vid", "id",
                "source_pk", "name_key", "tag_name", "pair_id"}

def clean_attrs(props):
    if not props:
        return {}
    cleaned = {}
    for k, v in props.items():
        if k in NOISE_FIELDS:
            continue
        s = str(v).strip() if v else ""
        if s and s not in ("None", "__EMPTY__", "__NULL__", "{}", "[]"):
            cleaned[k] = v
    return cleaned

def build_prompt(etype, ea, eb, frags_a, frags_b):
    rules = TYPE_JUDGING_RULES.get(etype, "Judging rules:\n- Compare all available attributes systematically.")
    def fmt_frags(frags):
        if not frags:
            return "(none)"
        return "\n".join("  [%d] %s" % (i + 1, f) for i, f in enumerate(frags[:2]))
    return f"""You are an expert intelligence analyst performing entity resolution.
Determine whether the two entities below refer to the SAME real-world
entity or DIFFERENT entities.

Entity Type: {etype}

Entity A:
{json.dumps(clean_attrs(ea.get('props', {})), ensure_ascii=False, indent=2)}

Entity B:
{json.dumps(clean_attrs(eb.get('props', {})), ensure_ascii=False, indent=2)}

Source text for Entity A:
{fmt_frags(frags_a)}

Source text for Entity B:
{fmt_frags(frags_b)}

Judging procedure for {etype}:
{rules}

Based on ALL available evidence, output EXACTLY one word:
  "same" — if they are the same real-world entity
  "different" — if they are different entities
  "unknown" — if there is genuinely insufficient information to decide"""

def verdict_of(raw):
    s = re.sub(r'<think>.*?</think>', '', str(raw), flags=re.DOTALL).strip().lower()
    m = re.findall(r'\b(same|different|unknown)\b', s)
    if len(set(m)) == 1:
        return m[0]
    if m:
        return m[-1]
    return 'unresolved'

def post(url, key, body, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode())
    req.add_header('Authorization', f'Bearer {key}')
    req.add_header('Content-Type', 'application/json')
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())

def call_glm(prompt):
    body = {'model': 'glm-5.3', 'messages': [{'role': 'user', 'content': prompt}],
            'temperature': 0.1, 'max_tokens': 16000}
    for attempt in range(4):
        try:
            t0 = time.time()
            d = post(GLM_URL, GLM_KEY, body, 300)
            raw = d['choices'][0]['message'].get('content') or ''
            u = d.get('usage', {})
            return {'verdict': verdict_of(raw), 'latency': round(time.time() - t0, 1),
                    'raw': raw[:200],
                    'pt': u.get('prompt_tokens'), 'ct': u.get('completion_tokens')}
        except Exception as e:
            if attempt == 3:
                return {'verdict': 'ERROR', 'latency': 0, 'raw': str(e)[:200],
                        'pt': None, 'ct': None}
            time.sleep(5 * (attempt + 1))

def call_qwen(prompt):
    body = {'model': 'qwen3.8-flash-next', 'messages': [{'role': 'user', 'content': prompt}],
            'temperature': 0.1, 'max_tokens': 512,
            'chat_template_kwargs': {'enable_thinking': False}}
    for attempt in range(4):
        try:
            t0 = time.time()
            d = post(QWEN_URL, QWEN_KEY, body, 180)
            raw = d['choices'][0]['message']['content'] or ''
            u = d.get('usage', {})
            return {'verdict': verdict_of(raw), 'latency': round(time.time() - t0, 1),
                    'raw': raw[:200],
                    'pt': u.get('prompt_tokens'), 'ct': u.get('completion_tokens')}
        except Exception as e:
            if attempt == 3:
                return {'verdict': 'ERROR', 'latency': 0, 'raw': str(e)[:200],
                        'pt': None, 'ct': None}
            time.sleep(5 * (attempt + 1))

# ── run with incremental checkpoints ──
def run_judge(name, fn, workers, ckpt_path):
    ckpt = {}
    if os.path.exists(ckpt_path):
        ckpt = json.load(open(ckpt_path))
    todo = [t for t in tasks if t['pair_id'] not in ckpt]
    print('[%s] %d todo (%d done)' % (name, len(todo), len(ckpt)), flush=True)
    done = 0
    t_start = time.time()
    with cf.ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(fn, t['prompt']): t for t in todo}
        for fut in cf.as_completed(futs):
            t = futs[fut]
            r = fut.result()
            ckpt[t['pair_id']] = r
            done += 1
            if done % 20 == 0:
                json.dump(ckpt, open(ckpt_path, 'w'))
                rate = done / (time.time() - t_start)
                eta = (len(todo) - done) / max(rate, 1e-9) / 60
                print('[%s] %d/%d %.1f/min ETA %.0fmin' %
                      (name, done, len(todo), rate * 60, eta), flush=True)
    json.dump(ckpt, open(ckpt_path, 'w'))
    return ckpt

for t in tasks:
    ea, eb = ents2[t['vid_a']], ents2[t['vid_b']]
    t['prompt'] = build_prompt(t['etype'], ea, eb,
                               FRAGS.get(t['vid_a']), FRAGS.get(t['vid_b']))

# ── both judges in parallel (GLM<=3, Qwen<=2: independent per-family limits) ──
import threading
ckpts = {}

def _runner(name, fn, workers, ckpt_path):
    ckpts[name] = run_judge(name, fn, workers, ckpt_path)

th_g = threading.Thread(target=_runner, args=('glm-5.3', call_glm, 3,
                                               os.path.join(HERE, 'glm53_ckpt.json')))
th_q = threading.Thread(target=_runner, args=('qwen3.8', call_qwen, 2,
                                               os.path.join(HERE, 'qwen38_ckpt.json')))
th_g.start(); th_q.start(); th_g.join(); th_q.join()
glm_ckpt = ckpts['glm-5.3']
qwen_ckpt = ckpts['qwen3.8']

# ── combine + stats ──
records = []
for t in tasks:
    g = glm_ckpt.get(t['pair_id'], {})
    q = qwen_ckpt.get(t['pair_id'], {})
    records.append({'role': t['role'], 'pair_id': t['pair_id'], 'etype': t['etype'],
                    'vid_a': t['vid_a'], 'vid_b': t['vid_b'],
                    'name_a': t['name_a'], 'name_b': t['name_b'],
                    'expert': t['expert'], 'glm53': g.get('verdict'),
                    'qwen38': q.get('verdict')})

anch = [r for r in records if r['role'] == 'anchor']
news = [r for r in records if r['role'] == 'new']
def acc(rs, k):
    ok = [r for r in rs if r[k] in ('same', 'different') and r['expert'] in ('same', 'different')]
    if not ok:
        return None
    return round(100 * sum(1 for r in ok if r[k] == r['expert']) / len(ok), 1)
cons_a = [r for r in anch if r['glm53'] == r['qwen38'] and r['glm53'] in ('same', 'different')]
stats = {
    'n_anchor': len(anch), 'n_new': len(news),
    'glm_errors': sum(1 for r in records if r['glm53'] in ('ERROR', 'unresolved')),
    'qwen_errors': sum(1 for r in records if r['qwen38'] in ('ERROR', 'unresolved')),
    'glm_unknown': sum(1 for r in records if r['glm53'] == 'unknown'),
    'qwen_unknown': sum(1 for r in records if r['qwen38'] == 'unknown'),
    'anchor_glm_acc': acc(anch, 'glm53'), 'anchor_qwen_acc': acc(anch, 'qwen38'),
    'anchor_consensus_acc': round(100 * sum(1 for r in cons_a if r['glm53'] == r['expert']) / len(cons_a), 1) if cons_a else None,
    'n_anchor_consensus': len(cons_a),
    'agree_new': round(100 * sum(1 for r in news if r['glm53'] == r['qwen38']) / max(1, len(news)), 1),
    'disagree_new': sum(1 for r in news if r['glm53'] != r['qwen38']),
    'new_gold_same': sum(1 for r in news if r['glm53'] == r['qwen38'] == 'same'),
    'new_gold_diff': sum(1 for r in news if r['glm53'] == r['qwen38'] == 'different'),
}
json.dump({'records': records, 'stats': stats,
           'quota': {t: min(n, len(by_type[t])) for t, n in quota.items()},
           'config': {'glm_model': 'glm-5.3', 'qwen_model': 'qwen3.8-flash-next',
                      'seed': 42, 'N_new': N_NEW, 'date': time.strftime('%Y-%m-%d')}},
          open(os.path.join(HERE, 'consensus_v2_full.json'), 'w'), indent=1)
print(json.dumps(stats, indent=1), flush=True)
