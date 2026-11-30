#!/usr/bin/env python3
"""build_fragments_v2.py — source-text fragments for the v2 benchmark entities.

v1 pipeline (16_extract_fragments.py) used Nebula trace edges -> source_pk ->
article. Those edges are gone in tanshu_final (mentions count=0), so the
entity->article link is rebuilt from articles.extraction_result: every entity
name the extractor produced per article. Window/selection logic is copied
verbatim from v1 (WINDOW=300, all occurrences up to 50, longest-first, top 2,
max 20 articles per entity), plus an aliases fallback when the exact name
never appears.

Output: fragments_v2.json  {vid: [fragment, ...]}
"""
import json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
WINDOW = 300
TOP_N = 2
MAX_ARTICLES_PER_ENTITY = 20
MAX_FRAGS = 50

# Step 0: dump articles (id, content, extraction_result) from PG (CSV, unambiguous)
dump_csv = os.path.join(HERE, 'articles_content.csv')
dump_ext = os.path.join(HERE, 'articles_ext.csv')
if not os.path.exists(dump_csv):
    print('dumping articles from PG...', flush=True)
    for path, cols in [(dump_csv, 'id, title, content'),
                       (dump_ext, 'id, extraction_result::text')]:
        sql = ("\\copy (SELECT %s FROM articles WHERE entities_extracted=true) "
               "TO '/tmp/d.csv' WITH (FORMAT csv)") % cols
        subprocess.run(['docker', 'exec', 'usn-db', 'psql', '-U', 'usn',
                        '-d', 'usn_monitor', '-c', sql], check=True, timeout=600)
        subprocess.run(['docker', 'cp', 'usn-db:/tmp/d.csv', path],
                       check=True, timeout=120)
    print('dump done', flush=True)

import csv
articles = {}
with open(dump_csv, newline='', encoding='utf-8', errors='replace') as f:
    for row in csv.reader(f):
        if len(row) == 3 and row[0].isdigit():
            articles[int(row[0])] = {'id': int(row[0]), 'title': row[1],
                                     'content': row[2]}
with open(dump_ext, newline='', encoding='utf-8', errors='replace') as f:
    for row in csv.reader(f):
        if len(row) == 2 and row[0].isdigit():
            try:
                ext = json.loads(row[1])
            except Exception:
                ext = {}
            if int(row[0]) in articles:
                articles[int(row[0])]['extraction_result'] = ext
articles = list(articles.values())
print('articles:', len(articles), flush=True)

# Step 1: name -> article ids (from extraction_result)
TYPE_KEYS = ['persons', 'organizations', 'locations', 'equipment', 'events',
             'activities', 'participant_groups', 'identifiers']
name_index = {}
for a in articles:
    ext = a.get('extraction_result') or {}
    names = set()
    for k in TYPE_KEYS:
        for item in (ext.get(k) or []):
            n = (item.get('name') or '').strip() if isinstance(item, dict) else ''
            if n:
                names.add(n)
    for n in names:
        name_index.setdefault(n.lower(), []).append(a['id'])
print('distinct names in extractions:', len(name_index), flush=True)

entities = json.load(open(os.path.join(HERE, 'entities_v2.json')))
print('entities:', len(entities), flush=True)

def windows_for(content, name):
    frags = []
    if not content or not name:
        return frags
    lc, ln = content.lower(), name.lower()
    start = 0
    while len(frags) < MAX_FRAGS:
        pos = lc.find(ln, start)
        if pos == -1:
            break
        fs = max(0, pos - WINDOW)
        fe = min(len(content), pos + len(name) + WINDOW)
        frag = content[fs:fe].strip()
        if fs > 0:
            frag = '...' + frag
        if fe < len(content):
            frag = frag + '...'
        frags.append(frag)
        start = pos + len(name)
    return frags

t0 = time.time()
fragments_map = {}
miss_name, miss_all, hit_alias = 0, 0, 0
art_by_id = {a['id']: a for a in articles}
for i, (vid, ent) in enumerate(entities.items()):
    name = ent['name']
    arts = name_index.get(name.lower(), [])[:MAX_ARTICLES_PER_ENTITY]
    via_alias = False
    if not arts:
        al = (ent['props'].get('aliases') or '').split('||')
        for alias in [x for x in al if x.strip()]:
            arts = name_index.get(alias.strip().lower(), [])[:MAX_ARTICLES_PER_ENTITY]
            if arts:
                name = alias.strip()
                via_alias = True
                break
    if via_alias:
        hit_alias += 1
    if not name_index.get(ent['name'].lower()):
        miss_name += 1
    frags = []
    for aid in arts:
        a = art_by_id.get(aid)
        if a is None:
            continue
        frags.extend(windows_for(a.get('content'), name))
    # fallback: extraction-anchored entity whose constructed name never appears
    # verbatim in article text (typical for events) -> title + lead window
    if not frags and arts:
        for aid in arts:
            a = art_by_id.get(aid)
            if a is None or not (a.get('content') or a.get('title')):
                continue
            lead = (a.get('content') or '')[:WINDOW].strip()
            frags.append('[article: %s] %s' % (a.get('title') or '', lead))
    frags = [f for f in frags if f.strip()]
    frags.sort(key=len, reverse=True)
    fragments_map[vid] = frags[:TOP_N]
    if not frags:
        miss_all += 1
    if (i + 1) % 10000 == 0:
        print('  %d/%d %.0fs' % (i + 1, len(entities), time.time() - t0), flush=True)

art_by_id = None
json.dump(fragments_map, open(os.path.join(HERE, 'fragments_v2.json'), 'w'),
          ensure_ascii=False)
n = len(fragments_map)
withf = sum(1 for v in fragments_map.values() if v)
print('=== stats ===')
print('entities: %d, with fragments: %d (%.1f%%), no fragments: %d' %
      (n, withf, 100.0 * withf / n, n - withf))
print('name not in extraction index: %d, resolved via alias: %d' %
      (miss_name, hit_alias))
