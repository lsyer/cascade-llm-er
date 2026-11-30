#!/usr/bin/env python3
"""glm_nothink_run.py — GLM-5.3 thinking-DISABLED on the full 3,701 pairs.

Per Shao: run after the thinking-mode main run completes. Auto-waits for
glm53_ckpt.json to reach 3,701, then re-judges every pair with
thinking: {'type': 'disabled'} (max_tokens 4096). Prompt byte-identical to
consensus_v2_full.py (copied, not imported — no __main__ guard there).

Output: glm53_nothink_ckpt.json, glm_nothink_report.json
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

FRAGS = json.load(open(os.path.join(HERE, 'fragments_v2.json')))
ds = json.load(open(os.path.join(RELEASE, 'data', 'dataset_v3_cleaned.json')))
gt = json.load(open(os.path.join(RELEASE, 'data', 'minec_ground_truth_v2.json')))
gtl = {r['pair_id']: r['final_label'] for r in gt['records']}
ents2 = json.load(open(os.path.join(HERE, 'entities_v2.json')))
tight = json.load(open(os.path.join(HERE, 'candidates_v2_tight.json')))
v1_vids = set()
for p in ds['same_type_pairs']:
    v1_vids.add(p['vid_a']); v1_vids.add(p['vid_b'])

# wait for the thinking-mode main run to complete
MAIN_CKPT = os.path.join(HERE, 'glm53_ckpt.json')
while True:
    n = len(json.load(open(MAIN_CKPT))) if os.path.exists(MAIN_CKPT) else 0
    if n >= 3701:
        print('main GLM (thinking) complete (%d), starting no-think run' % n, flush=True)
        break
    print('waiting for main GLM run (%d/3701)...' % n, flush=True)
    time.sleep(120)

# rebuild the exact same task list (same order, same seed) as consensus_v2_full.py
import random
random.seed(42)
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
while remaining > 0:
    give = {t: min(remaining, int(round(remaining * prop[t])), len(pool) - quota[t])
            for t in quota}
    step = sum(give.values())
    if step == 0:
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

anchors = [p for p in ds['same_type_pairs']
           if p['vid_a'] in ents2 and p['vid_b'] in ents2
           and gtl.get(p['pair_id']) in ('same', 'different')]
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

_THINK_RE = re.compile('<' + 'think' + '>.*?</' + 'think' + '>', re.DOTALL)

def verdict_of(raw):
    s = _THINK_RE.sub('', str(raw)).strip().lower()
    m = re.findall(r'\b(same|different|unknown)\b', s)
    if len(set(m)) == 1:
        return m[0]
    if m:
        return m[-1]
    return 'unresolved'

def call_glm_nothink(prompt):
    body = {'model': 'glm-5.3', 'messages': [{'role': 'user', 'content': prompt}],
            'temperature': 0.1, 'max_tokens': 4096,
            'thinking': {'type': 'disabled'}}
    for attempt in range(4):
        try:
            t0 = time.time()
            req = urllib.request.Request(GLM_URL, data=json.dumps(body).encode())
            req.add_header('Authorization', f'Bearer {GLM_KEY}')
            req.add_header('Content-Type', 'application/json')
            with urllib.request.urlopen(req, timeout=120) as r:
                d = json.loads(r.read())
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

for t in tasks:
    ea, eb = ents2[t['vid_a']], ents2[t['vid_b']]
    t['prompt'] = build_prompt(t['etype'], ea, eb,
                               FRAGS.get(t['vid_a']), FRAGS.get(t['vid_b']))

CKPT = os.path.join(HERE, 'glm53_nothink_ckpt.json')
ckpt = {}
if os.path.exists(CKPT):
    ckpt = json.load(open(CKPT))
todo = [t for t in tasks if t['pair_id'] not in ckpt]
print('no-think todo:', len(todo), flush=True)
t_start = time.time()
with cf.ThreadPoolExecutor(3) as ex:
    futs = {ex.submit(call_glm_nothink, t['prompt']): t for t in todo}
    done = 0
    for fut in cf.as_completed(futs):
        t = futs[fut]
        ckpt[t['pair_id']] = fut.result()
        done += 1
        if done % 50 == 0:
            json.dump(ckpt, open(CKPT, 'w'))
            rate = done / (time.time() - t_start)
            print('[no-think] %d/%d %.0f/min ETA %.0fmin' %
                  (done, len(todo), rate * 60, (len(todo) - done) / max(rate, 1e-9) / 60), flush=True)
json.dump(ckpt, open(CKPT, 'w'))

# ── compare vs thinking-mode run ──
think = json.load(open(MAIN_CKPT))
rows = []
for t in tasks:
    rows.append({'role': t['role'], 'pair_id': t['pair_id'], 'etype': t['etype'],
                 'expert': t['expert'],
                 'think': think.get(t['pair_id'], {}).get('verdict'),
                 'nothink': ckpt.get(t['pair_id'], {}).get('verdict')})
anch = [r for r in rows if r['role'] == 'anchor']
def acc(rs, key):
    ok = [r for r in rs if r[key] in ('same', 'different')]
    if not ok:
        return None, 0
    return round(100 * sum(1 for r in ok if r[key] == r['expert']) / len(ok), 1), len(ok)
acc_t, n_t = acc(anch, 'think')
acc_n, n_n = acc(anch, 'nothink')
flips = [r for r in rows if r['think'] != r['nothink']]
lat = sorted(v['latency'] for v in ckpt.values() if v['latency'])
ct = [v['ct'] for v in ckpt.values() if v['ct']]
report = {
    'n': len(rows), 'anchor_acc_think': acc_t, 'anchor_acc_nothink': acc_n,
    'n_think_resolved': n_t, 'n_nothink_resolved': n_n,
    'flips_total': len(flips),
    'anchor_flip_gain': sum(1 for r in flips if r['role'] == 'anchor' and r['nothink'] == r['expert'] and r['think'] != r['expert']),
    'anchor_flip_loss': sum(1 for r in flips if r['role'] == 'anchor' and r['think'] == r['expert'] and r['nothink'] != r['expert']),
    'agree_think_nothink': round(100 * sum(1 for r in rows if r['think'] == r['nothink']) / len(rows), 1),
    'latency_p50': lat[len(lat)//2] if lat else None,
    'avg_completion_tokens': round(sum(ct) / len(ct), 1) if ct else None,
    'verdict_dist_nothink': dict(Counter(r['nothink'] for r in rows)),
}
json.dump({'report': report, 'rows': rows},
          open(os.path.join(HERE, 'glm_nothink_report.json'), 'w'), indent=1)
print(json.dumps(report, indent=1), flush=True)
