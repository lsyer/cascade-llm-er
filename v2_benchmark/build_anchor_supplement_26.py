#!/usr/bin/env python3
"""build_anchor_supplement_26.py — supplement to the 217-pack.

26 anchor pairs where GLM errored/abstained (no consensus possible) and the
single qwen (or GLM-only) verdict disagrees with the v1 label. The 40
consensus-challenge pairs are already in adjudication_217.html section B.
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
RELEASE = os.path.normpath(os.path.join(HERE, '..', 'release'))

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

sel = []
for r in tri['rows']:
    if r['consensus']:
        continue
    q_ok = r['qwen'] in ('same', 'different')
    g_ok = r['glm'] in ('same', 'different')
    if q_ok and r['qwen'] != r['v1_label']:
        sel.append((r, 'qwen单票'))
    elif g_ok and r['glm'] != r['v1_label'] and not q_ok:
        sel.append((r, 'glm单票'))
print('supplement pairs:', len(sel))

EV_CN = {'both': '两代都有源文', 'upgraded': 'v1无源文→v2有', 'downgraded': 'v1有→v2缺', 'neither': '两代都无源文'}
blocks = []
for i, (r, which) in enumerate(sel):
    p = vmap[r['base']]
    hdr = ('v1标签: <b>%s</b> → %s新判: <b>%s</b> (GLM=%s, think-ref=%s) | 证据: %s' % (
        r['v1_label'], which, r['qwen'] if which == 'qwen单票' else r['glm'],
        r['glm'], r['glm_think'], EV_CN.get(r.get('ev'), '?')))
    blocks.append('<div class="pair"><div class="hdr">#%d %s vs %s &nbsp;&nbsp; %s</div>'
                  '<table><tr><td>%s</td><td>%s</td></tr></table></div>' % (
                      i + 1, esc(r['name_a']), esc(r['name_b']), hdr,
                      ent_block(p['vid_a'], r['name_a']), ent_block(p['vid_b'], r['name_b'])))

html = '''<!DOCTYPE html><html><head><meta charset="utf-8"><title>锚点补充复审（26对）</title>
<style>
body{font-family:sans-serif;max-width:1100px;margin:20px auto;padding:0 10px;}
.pair{border:1px solid #ccc;margin:14px 0;padding:10px;border-radius:6px;}
.hdr{font-size:15px;margin-bottom:8px;}
.ent{width:48%;vertical-align:top;padding:6px;background:#f7f7f7;border-radius:4px;font-size:12px;}
.frag{margin-top:4px;color:#333;background:#fff;border-left:3px solid #a74;padding:3px 6px;}
.p{color:#666;margin-top:3px;}
.t{color:#888;font-size:11px;}
table{width:100%;border-spacing:6px;}
.note{color:#555;background:#f0f4ff;padding:8px;border-radius:4px;font-size:13px;}
</style></head><body>
<h1>锚点补充复审（26对）</h1>
<p class="note">701锚点中，GLM侧恰好错误/unknown（无法形成共识）而单judge判与v1标签冲突的对。
与adjudication_217.html B节的40对合计=66对锚点复审全集。证据列标注了该对的源文证据状态
（v1标注时有无源文 vs 现在有无源文），供判断v1标签是否当年证据不足。</p>
__BLOCKS__
</body></html>'''
html = html.replace('__BLOCKS__', '\n'.join(blocks))
path = os.path.join(HERE, 'anchor_supplement_26.html')
open(path, 'w').write(html)
print('written:', path, len(html), 'chars')
