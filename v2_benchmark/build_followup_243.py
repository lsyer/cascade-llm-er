#!/usr/bin/env python3
"""build_followup_243.py — 少裁决后的跟进三件套。

输入: /root/243.txt (A#1-177 + B#1-10 = 187条裁决)
输出:
  1. adjudication_243_verdicts.json — 编号→pair_id→裁决(金标定稿用)
  2. adjudication_56.html — 缺失56对(B#11-40 + C节26)补充裁决包
  3. recheck_28.html — 少点名的28条分歧/冲突条目复判包(全文时间线证据)
"""
import json, os, re, csv

HERE = os.path.dirname(os.path.abspath(__file__))
RELEASE = os.path.normpath(os.path.join(HERE, '..', 'release'))

gold = json.load(open(os.path.join(HERE, 'consensus_v2_gold.json')))
queue = gold['queue']
tri = json.load(open(os.path.join(HERE, 'anchor_triple_check.json')))
FRAGS = json.load(open(os.path.join(HERE, 'fragments_v2.json')))
ents2 = json.load(open(os.path.join(HERE, 'entities_v2.json')))
ds = json.load(open(os.path.join(RELEASE, 'data', 'dataset_v3_cleaned.json')))
vmap = {p['pair_id']: p for p in ds['same_type_pairs']}

# ── 重建A/B/C与243包同序 → 编号映射 ──
A = [r for r in queue if r['etype'] is not None]
B = [r for r in tri['rows'] if r['consensus'] and r['consensus'] != r['v1_label']]
C = []
for r in tri['rows']:
    if r['consensus']:
        continue
    q_ok = r['qwen'] in ('same', 'different')
    g_ok = r['glm'] in ('same', 'different')
    which = None
    if q_ok and r['qwen'] != r['v1_label']:
        which, vj = 'qwen单票', r['qwen']
    elif g_ok and r['glm'] != r['v1_label'] and not q_ok:
        which, vj = 'glm单票', r['glm']
    if which:
        C.append(r)
print('rebuilt: A=%d B=%d C=%d' % (len(A), len(B), len(C)))

def pair_of(section, no):
    if section == 'A':
        r = A[no - 1]
        return {'vid_a': r['vid_a'], 'vid_b': r['vid_b'], 'name_a': r['name_a'],
                'name_b': r['name_b'], 'etype': r['etype'],
                'glm': r.get('glm_nothink'), 'qwen': r.get('qwen38'),
                'key': ('queue', r['pair_id'] if 'pair_id' in r else r['vid_a'] + '|' + r['vid_b'])}
    if section == 'B':
        r = B[no - 1]
        p = vmap[r['base']]
        return {'vid_a': p['vid_a'], 'vid_b': p['vid_b'], 'name_a': r['name_a'],
                'name_b': r['name_b'], 'etype': r.get('etype') or p.get('etype'),
                'glm': r.get('glm'), 'qwen': r.get('qwen'), 'v1': r['v1_label'],
                'consensus': r['consensus'],
                'key': ('anchor', r['base'])}
    r = C[no - 1]
    p = vmap[r['base']]
    return {'vid_a': p['vid_a'], 'vid_b': p['vid_b'], 'name_a': r['name_a'],
            'name_b': r['name_b'], 'etype': r.get('etype') or p.get('etype'),
            'glm': r.get('glm'), 'qwen': r.get('qwen'), 'v1': r['v1_label'],
            'key': ('anchor', r['base'])}

# ── 解析243.txt ──
txt = open('/root/243.txt', encoding='utf-8').read()
verdicts = []
for m in re.finditer(r'^\|\s*(?:B)?#?(\d+)\s*\|\s*(same|different|unknown)\s*\|\s*([^|]+)\|', txt, re.M):
    no, verdict, conf = int(m.group(1)), m.group(2), m.group(3).strip()
    verdicts.append((no, verdict, conf))
print('parsed verdict rows:', len(verdicts))
# A节在前(1-177), B节表头带B#, 但正则吞了B前缀 → 前177行=A, 其后=B
A_rows = [v for v in verdicts if v[0] <= 177][:177]
B_rows = verdicts[177:] if len(verdicts) > 177 else []
# B#编号可能从1重新计数, 若最后10行编号1-10则为B节
if B_rows and B_rows[0][0] == 1:
    B_rows = [(i + 1, v, c) for i, (_, v, c) in enumerate(B_rows)]
print('A verdicts:', len(A_rows), '| B verdicts:', len(B_rows))

out = {'A': {}, 'B': {}}
for no, verdict, conf in A_rows:
    p = pair_of('A', no)
    out['A'][str(no)] = {'verdict': verdict, 'conf': conf, 'pair': p}
for no, verdict, conf in B_rows:
    p = pair_of('B', no)
    out['B'][str(no)] = {'verdict': verdict, 'conf': conf, 'pair': p}
json.dump(out, open(os.path.join(HERE, 'adjudication_243_verdicts.json'), 'w'),
          indent=1, ensure_ascii=False)
print('verdicts saved. A=%d B=%d' % (len(out['A']), len(out['B'])))

# ── HTML helper(同243包) ──
NOISE = {'confidence', 'created_at', 'updated_at', 'aliases', 'vid', 'id',
         'source_pk', 'name_key', 'tag_name', 'pair_id'}
def clean_attrs(props):
    out = {}
    for k, v in (props or {}).items():
        if k in NOISE:
            continue
        s = str(v).strip() if v else ''
        if s and s not in ('None', '__EMPTY__', '__NULL__', '{}', '[]'):
            out[k] = s
    return out
def esc(s):
    return str(s or '').replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
def ent_block(vid, name):
    e = ents2.get(vid, {})
    props = clean_attrs(e.get('props', {}))
    propline = '; '.join('%s=%s' % (k, v) for k, v in sorted(props.items())[:6])
    frags = FRAGS.get(vid) or []
    fh = ''.join('<div class="frag">%s</div>' % esc(f[:400]) for f in frags[:2]) or '<div class="frag">(no source text)</div>'
    return '<div class="ent"><b>%s</b> <span class="t">[%s]</span><div class="p">%s</div>%s</div>' % (
        esc(name), esc(e.get('tag', '')), esc(propline), fh)
def pair_html(idx, name_a, name_b, vid_a, vid_b, hdr):
    return ('<div class="pair"><div class="hdr">#%d %s vs %s &nbsp;&nbsp; %s</div>'
            '<table><tr><td>%s</td><td>%s</td></tr></table></div>' % (
                idx, esc(name_a), esc(name_b), hdr,
                ent_block(vid_a, name_a), ent_block(vid_b, name_b)))
CSS = '''<style>
body{font-family:sans-serif;max-width:1100px;margin:20px auto;padding:0 10px;}
h2{border-bottom:2px solid #456;margin-top:30px;padding-bottom:4px;}
.pair{border:1px solid #ccc;margin:14px 0;padding:10px;border-radius:6px;}
.hdr{font-size:15px;margin-bottom:8px;}
.ent{width:48%;vertical-align:top;padding:6px;background:#f7f7f7;border-radius:4px;font-size:12px;}
.frag{margin-top:4px;color:#333;background:#fff;border-left:3px solid #4a7;padding:3px 6px;}
.p{color:#666;margin-top:3px;}
.t{color:#888;font-size:11px;}
table{width:100%;border-spacing:6px;}
.note{color:#555;background:#f0f4ff;padding:8px;border-radius:4px;font-size:13px;}
.sen{margin-top:3px;background:#fffde8;border-left:3px solid #b80;padding:3px 6px;font-size:12px;}
</style>'''

# ── 1. 缺失56对(B#11-40 + C#1-26) ──
B_html = []
for i in range(10, len(B)):
    r = B[i]
    p = vmap[r['base']]
    v = 'v1标签: <b>%s</b> → 新共识: <b>%s</b> (GLM=%s/Qwen=%s)' % (
        r['v1_label'], r['consensus'], r['glm'], r['qwen'])
    B_html.append(pair_html(i + 1, r['name_a'], r['name_b'], p['vid_a'], p['vid_b'], v))
C_html = []
EV_CN = {'both': '两代都有源文', 'upgraded': 'v1无源文→v2有', 'downgraded': 'v1有→v2缺', 'neither': '两代都无源文'}
for r in C:
    p = vmap[r['base']]
    q_ok = r['qwen'] in ('same', 'different')
    g_ok = r['glm'] in ('same', 'different')
    if q_ok and r['qwen'] != r['v1_label']:
        which, vj = 'qwen单票', r['qwen']
    else:
        which, vj = 'glm单票', r['glm']
    v = 'v1标签: <b>%s</b> → %s新判: <b>%s</b> (GLM=%s) | 证据: %s' % (
        r['v1_label'], which, vj, r['glm'], EV_CN.get(r.get('ev'), '?'))
    C_html.append(pair_html(len(C_html) + 1, r['name_a'], r['name_b'], p['vid_a'], p['vid_b'], v))

html = f'''<!DOCTYPE html><html><head><meta charset="utf-8"><title>裁决包·补遗56对</title>{CSS}</head><body>
<h1>裁决包·补遗（共{len(B_html)+len(C_html)}对）</h1>
<p class="note">承接243对包——你已裁A节177+B节前10；本包为剩余部分。裁决口径沿用：same/different/unknown+置信。</p>
<h2>B节 · 锚点漂移挑战（续 B#11–B#{len(B_html)+10}，{len(B_html)}对）</h2>
{''.join(B_html)}
<h2>C节 · 锚点单票挑战（{len(C_html)}对）</h2>
<p class="note">GLM错误/unknown时单judge vs v1；含证据状态标注。</p>
{''.join(C_html)}
</body></html>'''
open(os.path.join(HERE, 'adjudication_56.html'), 'w').write(html)
print('adjudication_56.html:', len(B_html) + len(C_html), 'pairs')

# ── 2. 复判28条(少点名分歧/冲突) + 全文时间线证据 ──
FLAGGED = [3, 10, 25, 35, 38, 81, 5, 36, 52, 56, 59, 72,
           89, 92, 93, 94, 96, 97, 98, 100, 101, 102, 105, 126, 127, 128, 132, 154]
# 文章语料
content = {}
with open(os.path.join(HERE, 'articles_content.csv'), newline='', encoding='utf-8') as f:
    for row in csv.reader(f):
        if len(row) >= 3:
            content[row[0]] = row[2]

def sentences_around(name, limit=2):
    import re as _re
    hits = []
    if not name:
        return hits
    key = name if len(name) < 28 else name[:24]
    # 大小写不敏感 + 词边界(修: 'US Strikes on Iran' vs 正文'US strikes on Iran')
    rx = _re.compile(_re.escape(key), _re.I)
    for aid, body in content.items():
        m = rx.search(body)
        if not m and ' ' in key:
            toks = [t for t in key.split() if len(t) > 3][:3]
            if toks and all(_re.compile(_re.escape(t), _re.I).search(body) for t in toks):
                m = _re.compile(_re.escape(toks[0]), _re.I).search(body)
        if m:
            idx = m.start()
            seg = body[max(0, idx - 300):idx + 320].replace('\n', ' ')
            hits.append((aid, seg))
            if len(hits) >= limit:
                break
    return hits

rc_html = []
for no in FLAGGED:
    vd = out['A'].get(str(no))
    if not vd:
        continue
    p = vd['pair']
    v = ('你的终裁: <b style="color:#256029">%s</b> (%s) | judge: GLM=%s / Qwen=%s' % (
        vd['verdict'], vd['conf'], p.get('glm'), p.get('qwen')))
    block = pair_html(no, p['name_a'], p['name_b'], p['vid_a'], p['vid_b'], v)
    # 附全文上下文
    ctx = '<div class="ent" style="width:100%;margin-top:6px">'
    for nm, label in ((p['name_a'], 'A'), (p['name_b'], 'B')):
        for aid, seg in sentences_around(nm):
            ctx += f'<div class="sen"><b>[{label}]</b> art#{aid}: {esc(seg)}</div>'
    if 'sen' not in ctx:
        ctx += '<div class="sen">(全语料未见该名——两代都无源文条目)</div>'
    ctx += '</div>'
    rc_html.append(block.replace('</table></div>', '</table>' + ctx + '</div>'))

html = f'''<!DOCTYPE html><html><head><meta charset="utf-8"><title>复判包·28条分歧条目</title>{CSS}</head><body>
<h1>复判包（{len(rc_html)}条·你在243.txt中点名的分歧/冲突条目）</h1>
<p class="note">每条附：你的终裁+judge意见+全文时间线上下文（黄底块，取自文章原文）。
重点核验：同名持续事件轮次、事件阶段vs整体、属性/坐标抽取错位。可改判或维持。</p>
{''.join(rc_html)}
</body></html>'''
open(os.path.join(HERE, 'recheck_28.html'), 'w').write(html)
print('recheck_28.html:', len(rc_html), 'items')
