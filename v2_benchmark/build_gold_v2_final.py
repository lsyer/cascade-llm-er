#!/usr/bin/env python3
"""build_gold_v2_final.py — finalize the v2 gold standard with Shao's 243 adjudications.

Merge rules (protocol, 2026-11-30):
  New pairs (3,000 judged): 2,823 consensus gold + 177 queue.
    - A-section verdicts (same/different) -> gold label.
    - 16 'unknown' verdicts -> label 'unknown' (kept, excluded from eval denominator,
      same convention as v1: 2,639 -> 2,591 valid).
  Anchors (701): v1 expert label stands unless adjudicated.
    - B40 (v1 vs consensus conflict) + C26 (single-judge challenge) -> Shao's verdict.
    - 604 v1==consensus agree -> v1 label.
    - 31 no-consensus, single judge agrees with v1 -> v1 label.
Outputs: gold_v2_final.json (gold list + anchors + drift stats).
"""
import json, os, time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
RELEASE = os.path.normpath(os.path.join(HERE, '..', 'release'))

gold0 = json.load(open(os.path.join(HERE, 'consensus_v2_gold.json')))
v243 = json.load(open(os.path.join(HERE, 'adjudication_243_verdicts.json')))
v56 = json.load(open(os.path.join(HERE, 'adjudication_56_verdicts.json')))
tri = json.load(open(os.path.join(HERE, 'anchor_triple_check.json')))
ds = json.load(open(os.path.join(RELEASE, 'data', 'dataset_v3_cleaned.json')))
vmap = {p['pair_id']: p for p in ds['same_type_pairs']}

# ── A: queue verdicts by (vid_a, vid_b) ──
A = {}
for num, e in v243['A'].items():
    p = e['pair']
    A[(p['vid_a'], p['vid_b'])] = e['verdict']
assert len(A) == 177

queue = gold0['queue']
matched = 0
for r in queue:
    key = (r['vid_a'], r['vid_b'])
    if key in A:
        r['gold'] = A[key]
        matched += 1
assert matched == 177, matched

# gold list = consensus gold + adjudicated queue
gold = [dict(r) for r in gold0['gold']]
gold += [dict(r) for r in queue]
assert len(gold) == 3000, len(gold)

# ── anchors: B40 + C26 verdicts by vid pair ──
BC = {}
for src in (v243['B'], v56['B'], v56['C']):
    for num, e in src.items():
        p = e['pair']
        BC[(p['vid_a'], p['vid_b'])] = e['verdict']
assert len(BC) == 66, len(BC)

anchors = []
for r in tri['rows']:
    m = vmap[r['base']]
    key = (m['vid_a'], m['vid_b'])
    v1 = r['v1_label']
    verdict = BC.get(key, v1)          # adjudicated override, else v1 label stands
    source = 'adjudicated' if key in BC else (
        'consensus_agree' if r.get('consensus') in ('same', 'different') and r['consensus'] == v1
        else 'single_agree' if r.get('consensus') is None else 'consensus_conflict_unadjudicated')
    anchors.append({
        'pair_id': r['pair_id'], 'base': r['base'], 'etype': r['etype'],
        'vid_a': m['vid_a'], 'vid_b': m['vid_b'],
        'name_a': r['name_a'], 'name_b': r['name_b'],
        'v1_label': v1, 'v2_label': verdict, 'label_source': source,
        'consensus': r.get('consensus'), 'glm': r.get('glm'), 'qwen': r.get('qwen'),
    })
assert sum(1 for a in anchors if a['label_source'] == 'consensus_conflict_unadjudicated') == 0

# ── stats ──
drift = [a for a in anchors if a['label_source'] == 'adjudicated' and a['v2_label'] != a['v1_label']]
drift_confirmed = [a for a in anchors if a['label_source'] == 'adjudicated']
same_to_diff = [a for a in drift if a['v1_label'] == 'same']
diff_to_same = [a for a in drift if a['v1_label'] == 'different']

lbl = Counter(r['gold'] for r in gold)
albl = Counter(a['v2_label'] for a in anchors)
stats = {
    'date': time.strftime('%Y-%m-%d'),
    'protocol': 'consensus(glm-5.3 nothink + qwen3.8 nothink) + 243 adjudications (A177/B40/C26)',
    'n_new_pairs': len(gold),
    'new_label_dist': dict(lbl),
    'n_anchors': len(anchors),
    'anchor_label_dist': dict(albl),
    'anchor_label_source': dict(Counter(a['label_source'] for a in anchors)),
    'v1_v2_drift': {
        'n_adjudicated': len(drift_confirmed),
        'n_label_changed': len(drift),
        'same_to_different': len(same_to_diff),
        'different_to_same': len(diff_to_same),
        'pct_changed': round(100 * len(drift) / len(anchors), 1),
    },
    'total_labeled': len(gold) - lbl.get('unknown', 0) + len(anchors),
    'total_pairs': len(gold) + len(anchors),
}
out = {'stats': stats, 'gold': gold, 'anchors': anchors}
json.dump(out, open(os.path.join(HERE, 'gold_v2_final.json'), 'w'), indent=1)
print(json.dumps(stats, indent=1, ensure_ascii=False))
