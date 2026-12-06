"""Collect topk_main.py result JSONs into one comparison table (markdown + CSV).

Usage: python scripts/summarize_results.py ./results/ [--k 20] [--split test]
"""
import argparse
import csv
import glob
import json
import os

METRICS = ['Recall', 'NDCG', 'APLT', 'DeltaExp', 'ItemCoverage', 'LongTailCoverage',
           'Gini', 'Entropy', 'DeltaRecall', 'DeltaNDCG']

p = argparse.ArgumentParser()
p.add_argument('results_dir')
p.add_argument('--k', type=int, default=20)
p.add_argument('--split', default='test')
a = p.parse_args()

rows = []
for f in sorted(glob.glob(os.path.join(a.results_dir, '*.json'))):
    r = json.load(open(f))
    args, res = r['args'], r[a.split]
    model = 'SoftTopK (lam={}, K={}, eps={})'.format(
        args['lambda_topk'], args['topk_k'], args['topk_epsilon']) if args['use_topk'] else 'Vanilla'
    row = {'dataset': args['dataset'], 'model': model, 'seed': args['seed'], 'best_epoch': r['best_epoch']}
    for m in METRICS:
        key = '{}@{}'.format(m, a.k)
        row[m] = res.get(key, float('nan'))
    rows.append(row)

rows.sort(key=lambda r: (r['dataset'], r['model'] != 'Vanilla', r['model'], r['seed']))
cols = ['dataset', 'model', 'seed', 'best_epoch'] + METRICS
print('| ' + ' | '.join(c if c in cols[:4] else c + '@' + str(a.k) for c in cols) + ' |')
print('|' + '---|' * len(cols))
for r in rows:
    print('| ' + ' | '.join(str(r[c]) if c in cols[:4] else '{:.4f}'.format(r[c]) for c in cols) + ' |')

out = os.path.join(a.results_dir, 'summary_{}_at{}.csv'.format(a.split, a.k))
with open(out, 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)
print('\nsaved', out)
