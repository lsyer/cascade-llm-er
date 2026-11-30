#!/usr/bin/env python3
"""build_adjudication_243.py — the single consolidated adjudication file.

Section A: 177 new-pair queue (consensus gold pipeline).
Section B: 40 anchor drift challenges (consensus vs v1 label).
Section C: 26 single-judge challenges (GLM error/abstain, one judge vs v1).
Total: 243 pairs.
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
RELEASE = os.path.normpath(os.path.join(HERE, '..', 'release'))

gold = json.load(open(os.path.join(HERE, 'consensus_v2_gold.json')))
queue = gold['queue']
tri = json.load(open(os.path.join(HERE, 'anchor_triple_check.json')))
FRAGS = json.load(open(os.path.join(HERE, 'fragments_v2.json')))
ents2 = json.load(open(os.path.join(HERE, 'entities_v2.json')))
ds = json.load(open(os.path.join(RELEASE, 'data', 'dataset_v3_cleaned.json')))
vmap = {p['pair_id']: p for p in ds['same_type_pairs']}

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

A = []
for i, r in enumerate([r for r in queue if r['etype'] is not None]):
    v = ('GLM: <b>%s</b> | Qwen: <b>%s</b>' % (r['glm_nothink'], r['qwen38'])
         if r['glm_nothink'] != r['qwen38'] and r['glm_nothink'] in ('same', 'different')
         and r['qwen38'] in ('same', 'different')
         else 'GLM: %s | Qwen: <b>%s</b>' % (r['glm_nothink'], r['qwen38']))
    ref = ' | GLM-think(ref): %s' % r['glm_think_ref'] if r['glm_think_ref'] else ''
    A.append(pair_html(i + 1, r['name_a'], r['name_b'], r['vid_a'], r['vid_b'], v + ref))

B = []
for i, r in enumerate([r for r in tri['rows'] if r['consensus'] and r['consensus'] != r['v1_label']]):
    p = vmap[r['base']]
    v = 'v1标签: <b>%s</b> → 新共识: <b>%s</b> (GLM=%s/Qwen=%s, think-ref=%s)' % (
        r['v1_label'], r['consensus'], r['glm'], r['qwen'], r['glm_think'])
    B.append(pair_html(i + 1, r['name_a'], r['name_b'], p['vid_a'], p['vid_b'], v))

EV_CN = {'both': '两代都有源文', 'upgraded': 'v1无源文→v2有', 'downgraded': 'v1有→v2缺', 'neither': '两代都无源文'}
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
    if not which:
        continue
    p = vmap[r['base']]
    v = 'v1标签: <b>%s</b> → %s新判: <b>%s</b> (GLM=%s, think-ref=%s) | 证据: %s' % (
        r['v1_label'], which, vj, r['glm'], r['glm_think'], EV_CN.get(r.get('ev'), '?'))
    C.append(pair_html(len(C) + 1, r['name_a'], r['name_b'], p['vid_a'], p['vid_b'], v))

html = '''<!DOCTYPE html><html><head><meta charset="utf-8"><title>MINEC-v2 裁决包（243对）</title>
<style>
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
</style></head><body>
<h1>MINEC-v2 裁决包（共243对）</h1>
<p class="note">裁决请给：same / different / unknown（可注明置信）。金标侧judge=GLM-5.3与Qwen3.8均关thinking
（锚点精度91.3%/90.7%），GLM-think列仅参考（86.0%）。建议按节分批（30对/批）。</p>

<h2>A节 · 新对裁决队列（__NA__对）</h2>
<p class="note">3,000新v2对中双judge分歧或单侧无效的对。这些对裁决后并入共识金标。</p>
__SECTION_A__

<h2>B节 · 锚点漂移挑战（__NB__对）</h2>
<p class="note">v1对（双端在v2图存活）中，全新双judge共识与v1专家标签冲突的样本：
27对 v1=same→共识different，13对 v1=different→共识same。裁决后决定v1标签采纳策略。</p>
__SECTION_B__

<h2>C节 · 锚点单票挑战（__NC__对）</h2>
<p class="note">GLM侧恰好错误/unknown（无法形成共识）而单judge判与v1标签冲突的对。
证据列标注该对源文证据状态（v1标注时 vs 现在），供判断是否当年证据不足。</p>
__SECTION_C__
</body></html>'''
html = (html.replace('__NA__', str(len(A))).replace('__NB__', str(len(B))).replace('__NC__', str(len(C)))
        .replace('__SECTION_A__', '\n'.join(A))
        .replace('__SECTION_B__', '\n'.join(B))
        .replace('__SECTION_C__', '\n'.join(C)))

path = os.path.join(HERE, 'adjudication_243.html')
open(path, 'w').write(html)
print('written:', path, len(html), 'chars;', len(A), '+', len(B), '+', len(C), 'pairs')
