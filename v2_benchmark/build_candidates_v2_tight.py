#!/usr/bin/env python3
"""build_candidates_v2_tight.py — the v2 BENCHMARK universe.

Design (Shao's direction: borrow production evolution; tight-set philosophy kept):
v1 protocol semantics + the deployed normalization fixes, alias-precise form:
  1. canon exact   : _canonical(name_a) == _canonical(name_b)        (cat-1 fix)
  2. alias         : _canonical(alias of a) == _canonical(name of b)  (deployed alias
                     awareness, exact form only — no alias token inflation)
  3. fuzzy         : same tag, window 50, v1 containment rule OR
                     Jaccard on _norm_tokens(name) >= 0.5              (v1 threshold,
                     punctuation-insensitive tokenization)
NOT included (production dedup heuristics, not benchmark material):
  family-wide alias-token Jaccard (>0.3 with alias-inflated union) — that universe
  (805,897 pairs) is kept separately for blocking-recall probes.

Output: candidates_v2_tight.json
"""
import json, os, time
from collections import defaultdict, Counter
from itertools import combinations

HERE = os.path.dirname(os.path.abspath(__file__))

import re
_NON_ALNUM = re.compile(r"[^0-9a-z\u4e00-\u9fff]+")
def _canonical(s):
    if not s:
        return ""
    return _NON_ALNUM.sub("", str(s).lower())
def _norm_tokens(s):
    if not s:
        return set()
    return {t for t in _NON_ALNUM.sub(" ", str(s).lower()).split() if t}

entities = json.load(open(os.path.join(HERE, 'entities_v2.json')))
print('entities:', len(entities))

def aliases_of(ent):
    a = ent['props'].get('aliases', '') or ''
    return [x for x in a.split('||') if x]

# 1. canon-name groups
canon_index = defaultdict(list)
canon_name = {}
for vid, ent in entities.items():
    c = _canonical(ent['name'])
    canon_name[vid] = c
    if c:
        canon_index[c].append(vid)
exact_pairs = set()
for c, vids in canon_index.items():
    if len(vids) >= 2:
        for va, vb in combinations(sorted(vids), 2):
            exact_pairs.add((va, vb))

# 2. alias-canon-exact cross (alias of one == canonical name of the other)
alias_pairs = set()
name_canon_set = set(canon_index.keys())
alias_index = defaultdict(list)   # canonical alias -> [vids of owners]
for vid, ent in entities.items():
    for a in aliases_of(ent):
        ca = _canonical(a)
        if ca and ca != canon_name[vid]:
            alias_index[ca].append(vid)
for ca, owners in alias_index.items():
    if ca in canon_index:
        for va in owners:
            for vb in canon_index[ca]:
                if va == vb:
                    continue
                pair = (va, vb) if va < vb else (vb, va)
                if pair not in exact_pairs and pair not in alias_pairs:
                    # require: the alias actually equals the OTHER side's name canon
                    if canon_name[vb] == ca or canon_name[va] == ca:
                        alias_pairs.add(pair)

print('canon exact pairs:', len(exact_pairs))
print('alias-canon-exact pairs:', len(alias_pairs))

# 3. fuzzy: same tag, window 50, containment OR norm-token jaccard >= 0.5
def v1_is_containment(a, b):
    a = a.lower().strip()
    b = b.lower().strip()
    if not a or not b:
        return False
    return a in b or b in a

tag_entities = defaultdict(list)
for vid, ent in entities.items():
    tag_entities[ent['tag']].append(vid)

fuzzy_pairs = set()
t0 = time.time()
for tag, vids in tag_entities.items():
    vids.sort(key=lambda v: entities[v]['name'].lower())
    for i in range(len(vids)):
        va = vids[i]
        na = entities[va]['name']
        ta = _norm_tokens(na)
        for j in range(i + 1, min(i + 50, len(vids))):
            vb = vids[j]
            nb = entities[vb]['name']
            pair = (va, vb) if va < vb else (vb, va)
            if pair in exact_pairs or pair in alias_pairs:
                continue
            if v1_is_containment(na, nb):
                fuzzy_pairs.add(pair)
                continue
            tb = _norm_tokens(nb)
            if ta and tb and len(ta & tb) / len(ta | tb) >= 0.5:
                fuzzy_pairs.add(pair)
print('fuzzy pairs:', len(fuzzy_pairs), '(%.0fs)' % (time.time() - t0))

all_pairs = exact_pairs | alias_pairs | fuzzy_pairs
pairs = []
for va, vb in sorted(all_pairs):
    ta, tb = entities[va]['tag'], entities[vb]['tag']
    if (va, vb) in exact_pairs:
        mt = 'exact'
    elif (va, vb) in alias_pairs:
        mt = 'alias'
    else:
        mt = 'fuzzy'
    pairs.append({
        'pair_id': 'v2t_%d' % len(pairs),
        'vid_a': va, 'vid_b': vb,
        'name_a': entities[va]['name'], 'name_b': entities[vb]['name'],
        'type_a': ta, 'type_b': tb,
        'same_type': ta == tb,
        'match_type': mt,
        'props_a': entities[va]['props'], 'props_b': entities[vb]['props'],
    })

same_type = [p for p in pairs if p['same_type']]
print('total:', len(pairs), 'same-type:', len(same_type))
print('by match_type (same-type):', dict(Counter(p['match_type'] for p in same_type)))
print('by type (same-type):', dict(Counter(p['type_a'] for p in same_type)))

json.dump(pairs, open(os.path.join(HERE, 'candidates_v2_tight.json'), 'w'), ensure_ascii=False)
print('saved ->', os.path.join(HERE, 'candidates_v2_tight.json'))

# gain decomposition vs v1-mirror on same corpus
v1m = json.load(open(os.path.join(HERE, 'candidates_v2.json')))
v1m_keys = {(p['vid_a'], p['vid_b']) for p in v1m if p['same_type']}
tight_keys = {(p['vid_a'], p['vid_b']) for p in same_type}
print('\nv1-mirror same-type: %d   tight same-type: %d' % (len(v1m_keys), len(tight_keys)))
print('overlap:', len(v1m_keys & tight_keys))
print('tight-only gains (normalization+alias):', len(tight_keys - v1m_keys))
print('mirror-only:', len(v1m_keys - tight_keys))
