#!/usr/bin/env python3
"""blocking_completeness_unique.py — unique-pair addendum for pair completeness.

The published 65.4% used entry-level gt_same_blocked (1,398 entries, including
duplicate-pair entries) over a unique-pair missed estimate (closure 459 +
alias ~280, entity-pair based). Under the unique protocol the discovered count
is the canonical-entry GT-same count; the missed estimate is unchanged
(missing pairs are by construction absent from the candidate set, so
duplicates cannot appear there).

Adds 'unique_protocol' to results/blocking_pair_completeness.json.
"""
import json, os
from collections import defaultdict
import numpy as np

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
RES = os.path.join(BASE, 'results')

scored = json.load(open(os.path.join(RES, 'scored_pairs.json')))
y = np.array([p['label'] for p in scored])
groups = defaultdict(list)
for i, p in enumerate(scored):
    groups[frozenset((p['vid_a'], p['vid_b']))].append(i)
canon = np.zeros(len(y), bool)
for g in groups.values():
    canon[g[0]] = True

d = json.load(open(os.path.join(RES, 'blocking_pair_completeness.json')))
missed = d['combined_missed_estimate']
disc_e = d['gt_same_blocked']
disc_u = int(y[canon].sum())
assert disc_e == int(y.sum()) == 1398

def comp(disc, m):
    return round(disc / (disc + m) * 100, 1)

d['unique_protocol'] = {
    'gt_same_blocked_unique': disc_u,
    'n_unique_pairs': int(canon.sum()),
    'pair_completeness_pct': {'point': comp(disc_u, missed['point']),
                              'lo': comp(disc_u, missed['hi']),
                              'hi': comp(disc_u, missed['lo'])},
    'note': 'discovered count deduplicated; missed estimate unchanged (entity-pair based)',
}
json.dump(d, open(os.path.join(RES, 'blocking_pair_completeness.json'), 'w'), indent=1)
print('entry: discovered %d, completeness %.1f [%.1f, %.1f]'
      % (disc_e, d['pair_completeness_pct']['point'], d['pair_completeness_pct']['lo'], d['pair_completeness_pct']['hi']))
print('unique: discovered %d, completeness %.1f [%.1f, %.1f]'
      % (disc_u, d['unique_protocol']['pair_completeness_pct']['point'],
         d['unique_protocol']['pair_completeness_pct']['lo'],
         d['unique_protocol']['pair_completeness_pct']['hi']))
