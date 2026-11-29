#!/usr/bin/env python3
"""build_cost_efficiency_table.py — cost/latency/efficiency table for the cascade.

Inputs (all measured unless marked estimate):
  - glm-5-turbo per-call tokens + latency: results/l2_call_cost_gt2.json
    (10 stratified calls, canonical prompt, temp 0.1, max_tokens 4096)
  - Ditto 5-fold training wall-clock: deprecated/results/ditto_train.log
    (7966+7654+7810+7315+8250 = 38,995 s CPU)
  - Operating points: judge-matrix values (GT v2)
  - Pricing: Z.AI list price per 1M tokens, input $1.20 / output $4.00
    (public tracker, Nov 2026; OpenRouter alt $0.96/$3.20 recorded for sensitivity)

Estimates (flagged in output): Ditto per-pair inference ~0.1 s CPU (BERT-base,
no saved checkpoints to re-measure); L1 feature+LR inference negligible.

Output: results/cost_efficiency_gt2.json
"""
import json, os, statistics as st

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
RES = os.path.join(BASE, 'results')

meas = json.load(open(os.path.join(RES, 'l2_call_cost_gt2.json')))
lat = [r['latency_s'] for r in meas['records']]
avg_in = meas['avg_prompt_tokens']
avg_out = meas['avg_completion_tokens']

PRICE = {'input_usd_per_mtok': 1.20, 'output_usd_per_mtok': 4.00,
         'alt_openrouter': {'input_usd_per_mtok': 0.96, 'output_usd_per_mtok': 3.20},
         'source': 'Z.AI list price for GLM-5-Turbo via public price tracker, accessed 2026-11-29; '
                   'relative savings are price-invariant'}
cpc = avg_in / 1e6 * PRICE['input_usd_per_mtok'] + avg_out / 1e6 * PRICE['output_usd_per_mtok']
cpc_alt = avg_in / 1e6 * PRICE['alt_openrouter']['input_usd_per_mtok'] + avg_out / 1e6 * PRICE['alt_openrouter']['output_usd_per_mtok']

GLM_CONC = 3          # operating concurrency constraint (Shao, 2026-11-29)
N = 10000             # per 10k candidate pairs

DITTO_TRAIN_S = 7966 + 7654 + 7810 + 7315 + 8250   # from ditto_train.log
DITTO_INFER_S_PER_PAIR = 0.1                        # ESTIMATE: BERT-base CPU forward

med_lat = st.median(lat)

def row(name, judge, budget_pct, acc_pct, note='', self_hosted=False):
    calls = N * budget_pct / 100.0
    if self_hosted:
        usd = 0.0
        usd_alt = 0.0
        wc = None   # vLLM throughput not measured; separate endpoint
    else:
        usd = calls * cpc
        usd_alt = calls * cpc_alt
        wc = round(calls * med_lat / GLM_CONC / 3600, 2) if calls else 0.0
    r = {
        'method': name, 'llm_judge': judge,
        'budget_pct': budget_pct, 'strict_acc_pct': acc_pct,
        'llm_calls_per_10k': int(round(calls)),
        'usd_per_10k': round(usd, 2),
        'usd_per_10k_openrouter_price': round(usd_alt, 2),
        'llm_wallclock_h_at_conc3': wc,
        'self_hosted': self_hosted,
    }
    if note:
        r['note'] = note
    return r

rows = [
    row('Pure L2 (GLM-5-Turbo)', 'glm-5-turbo', 100.0, 91.59, 'ceiling reference'),
    row('Pure L2 (self-hosted Qwen3.8)', 'qwen3.8-flash-next', 100.0, 95.21,
        'zero marginal API cost; self-hosted hardware amortization', self_hosted=True),
    row('LR router + GLM (deployed 0.85/0.05)', 'glm-5-turbo', 71.0, 91.2,
        'L1 feature+LR inference negligible (CPU)'),
    row('LR router + Qwen', 'qwen3.8-flash-next', 71.0, 94.6,
        'zero marginal API cost; L1 negligible', self_hosted=True),
    row('Ditto router + GLM', 'glm-5-turbo', 25.2, 91.39,
        'one-time training 38,995 s (10.8 h) CPU, amortized; '
        'Ditto inference ~0.1 s/pair ESTIMATE -> ~17 min per 10k single-core'),
    row('Ditto router + Qwen', 'qwen3.8-flash-next', 25.2, 93.09,
        'same Ditto overhead; zero marginal API cost', self_hosted=True),
]

out = {
    'basis': {
        'n_pairs': N,
        'measured_avg_input_tokens': avg_in,
        'measured_avg_output_tokens': avg_out,
        'measured_latency_s': {'median': med_lat, 'mean': round(st.mean(lat), 2),
                               'min': min(lat), 'max': max(lat), 'n_calls': len(lat)},
        'llm_concurrency': GLM_CONC,
        'cost_per_call_usd': round(cpc, 6),
        'cost_per_call_usd_openrouter': round(cpc_alt, 6),
        'ditto_train_total_s': DITTO_TRAIN_S,
        'ditto_infer_s_per_pair_estimate': DITTO_INFER_S_PER_PAIR,
        'price': PRICE,
    },
    'rows': rows,
    'caveats': [
        'wall-clock uses measured median latency / 3 concurrency; '
        'production observation at 6 concurrency was ~75 pairs/min for the same model',
        'Ditto per-pair inference is an estimate (no saved checkpoints); training time is measured',
        'token counts from a 10-call stratified sample (2 per entity type)',
        'Qwen3.8 self-hosted rows report zero marginal API cost; hardware amortization not quantified',
    ],
}
json.dump(out, open(os.path.join(RES, 'cost_efficiency_gt2.json'), 'w'), indent=1)

print('per-call: in %.1f / out %..1f tokens, $%.6f (alt $%.6f)' % (avg_in, avg_out, cpc, cpc_alt) if False else
      'per-call: in %.1f / out %.1f tokens, $%.6f (alt $%.6f)' % (avg_in, avg_out, cpc, cpc_alt))
print('latency median %.2f s, mean %.2f s (n=%d)' % (med_lat, st.mean(lat), len(lat)))
print()
print('%-38s %6s %7s %12s %8s' % ('method', 'budget', 'acc%', 'USD/10k', 'wc_h@3'))
for r in rows:
    wc = r['llm_wallclock_h_at_conc3']
    wc_s = ('%8.2f' % wc) if wc is not None else '   n/a*'
    print('%-38s %5.1f%% %7.2f %12.2f %s' % (r['method'], r['budget_pct'],
          r['strict_acc_pct'], r['usd_per_10k'], wc_s))
print('* self-hosted vLLM: separate endpoint, throughput not measured here')
print('saved ->', os.path.join(RES, 'cost_efficiency_gt2.json'))
