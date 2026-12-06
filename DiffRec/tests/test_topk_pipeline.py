"""
Integration checks for topk_main.py on a small synthetic dataset (CPU, ~2 min):
  F1 deterministic evaluation with sampling_steps > 0 (re-evaluation == selection; reruns identical)
  F2 DeltaExp uses the actual short-head ratio
  F3 A2G group files are loaded, validated and used
  plus: lambda=0 reproduces vanilla.

Usage (from the repository root or anywhere):
    python DiffRec/tests/test_topk_pipeline.py [path-to-DiffRec-folder] [--keep]
All outputs go to a temporary directory (deleted unless --keep). Exit code 1 on any FAIL.
Does not modify any repository file.
"""
import glob
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

_args = [a for a in sys.argv[1:] if not a.startswith('-')]
KEEP = '--keep' in sys.argv
DIFFREC = os.path.abspath(_args[0]) if _args else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SP = tempfile.mkdtemp(prefix='topk_pipeline_test_')


def make_synthetic(d, seed=0, n_users=300, n_items=400):
    """Popularity-skewed implicit feedback, random 7:1:2 split, random binary user groups."""
    os.makedirs(d, exist_ok=True)
    rng = np.random.default_rng(seed)
    pop = 1 / np.arange(1, n_items + 1) ** 0.8
    pop /= pop.sum()
    rows = []
    for u in range(n_users):
        items = rng.choice(n_items, size=rng.integers(15, 40), replace=False, p=pop)
        rows += [(u, i) for i in items]
    rows = np.array(rows)
    rng.shuffle(rows)
    n = len(rows)
    a, b = int(.7 * n), int(.8 * n)
    np.save(os.path.join(d, 'train_list.npy'), rows[:a])
    np.save(os.path.join(d, 'valid_list.npy'), rows[a:b])
    np.save(os.path.join(d, 'test_list.npy'), rows[b:])
    np.save(os.path.join(d, 'user_groups.npy'), (rng.random(n_users) < 0.3).astype(int))


make_synthetic(os.path.join(SP, 'synth'))
# evaluate_utils imports bottleneck (unused); provide an empty stub only if it is not installed
os.makedirs(os.path.join(SP, 'stub'), exist_ok=True)
if importlib.util.find_spec('bottleneck') is None:
    open(os.path.join(SP, 'stub', 'bottleneck.py'), 'w').close()
    sys.path.insert(0, os.path.join(SP, 'stub'))
sys.path.insert(0, DIFFREC)
import calculate_fairness as cf  # noqa: E402
import data_utils  # noqa: E402

SYN = os.path.join(SP, 'synth') + '/'
RESULTS = []


def report(name, ok, detail=''):
    st = 'PASS' if ok else 'FAIL'
    RESULTS.append(st)
    print(f'[{st}] {name} -- {detail}')


def run(tag, *extra):
    out = os.path.join(SP, 'it_' + tag)
    cmd = [sys.executable, 'topk_main.py', '--data_path', SYN, '--dataset', 'synth', '--dims', '[200]',
           '--steps', '5', '--noise_scale', '0.01', '--noise_min', '0.001', '--noise_max', '0.01',
           '--sampling_steps', '3', '--lr', '0.001', '--batch_size', '100', '--epochs', '10',
           '--eval_every', '5', '--num_workers', '0', '--save_path', out + '/models/',
           '--results_dir', out + '/results/', '--log_name', tag, *extra]
    env = dict(os.environ, PYTHONPATH=os.path.join(SP, 'stub'))
    p = subprocess.run(cmd, cwd=DIFFREC, capture_output=True, text=True, env=env)
    if p.returncode != 0:
        print(p.stdout[-2000:], p.stderr[-3000:])
    js = glob.glob(out + '/results/*.json')
    r = None
    if js:
        with open(js[0]) as fh:
            r = json.load(fh)
    pred = np.load(glob.glob(out + '/results/*_top100.npy')[0]) if js else None
    return p, r, pred


train, _, _, n_user, n_item = data_utils.data_load(SYN + 'train_list.npy', SYN + 'valid_list.npy', SYN + 'test_list.npy')
counts = cf.item_counts_from_train(train)

# ---------------- F1: deterministic evaluation -------------------------------------
p1, r1, pred1 = run('detA')
p2, r2, pred2 = run('detB')
best = [h for h in r1['history'] if h['epoch'] == r1['best_epoch']][0]
report('F1a run succeeds with sampling_steps=3', p1.returncode == 0 and r1 is not None)
report('F1b re-evaluated best checkpoint == in-loop selection (valid Recall)',
       r1['valid']['Recall@20'] == best['valid_recall'][1] and 'WARNING' not in p1.stdout,
       f"final valid R@20={r1['valid']['Recall@20']}, in-loop={best['valid_recall'][1]}")
report('F1c re-evaluated test == in-loop test at best epoch',
       [r1['test'][f'Recall@{k}'] for k in (10, 20, 50, 100)] == best['test_recall'],
       f"final={[r1['test'][f'Recall@{k}'] for k in (10, 20, 50, 100)]}, in-loop={best['test_recall']}")
same = all(r1['test'][k] == r2['test'][k] for k in r1['test']) and np.array_equal(pred1, pred2)
report('F1d two identical runs give identical metrics and top-100 lists', same)

# ---------------- F2: DeltaExp with actual ratio -------------------------------------
groups = cf.make_item_groups(counts, 0.2)
actual = float((groups == 1).mean())
exp_actual = cf.compute_delta_exposure(pred1, groups, actual, 20)
exp_nominal = cf.compute_delta_exposure(pred1, groups, 0.2, 20)
report('F2 DeltaExp@20 in results uses actual short-head ratio',
       abs(r1['test']['DeltaExp@20'] - exp_actual) < 1e-12,
       f'actual ratio={actual:.4f}: json={r1["test"]["DeltaExp@20"]:.6f}, '
       f'recomputed(actual)={exp_actual:.6f}, nominal-0.2 would give {exp_nominal:.6f}')

# ---------------- F3: group files ------------------------------------------------------
gdir = os.path.join(SP, 'a2g_groups'); os.makedirs(gdir, exist_ok=True)
rng = np.random.default_rng(0)
ig = np.full(n_item, 2); ig[rng.choice(n_item, n_item // 4, replace=False)] = 1   # deliberately != derived
pb = rng.integers(1, 4, n_item)
np.save(gdir + '/item_groups.npy', ig); np.save(gdir + '/popularity_bins_mass.npy', pb)
p3, r3, pred3 = run('files', '--item_groups_path', gdir + '/item_groups.npy',
                    '--pop_bins_path', gdir + '/popularity_bins_mass.npy', '--use_topk', '--lambda_topk', '0.5')
report('F3a run with A2G group files succeeds and logs "loaded"',
       p3.returncode == 0 and 'item groups: loaded' in p3.stdout and 'pop bins: loaded' in p3.stdout,
       [l for l in p3.stdout.splitlines() if l.startswith('item groups')][0] if p3.returncode == 0 else '')
ok = all(abs(r3['test'][f'APLT@{k}'] - cf.compute_aplt(pred3, ig, k)) < 1e-12 for k in (10, 20, 50, 100)) and \
     abs(r3['test']['DeltaExp@20'] - cf.compute_delta_exposure(pred3, ig, float((ig == 1).mean()), 20)) < 1e-12
report('F3b metrics computed with the loaded item groups (APLT, DeltaExp)', ok,
       f"APLT@20 json={r3['test']['APLT@20']:.4f} vs derived-groups value {cf.compute_aplt(pred3, groups, 20):.4f}")
np.save(gdir + '/bad_len.npy', ig[:-1]); np.save(gdir + '/bad_lab.npy', np.where(ig == 2, 3, ig))
for f, msg in [('bad_len.npy', 'entries'), ('bad_lab.npy', 'labels')]:
    try:
        cf.load_groups(gdir + '/' + f, n_item, {1, 2}, 'item_groups'); report(f'F3c invalid file {f} rejected', False)
    except ValueError as e:
        report(f'F3c invalid file {f} rejected', msg in str(e), str(e))

# ---------------- lambda = 0 == vanilla (with sampling_steps > 0) ----------------------
p4, r4, pred4 = run('lam0', '--use_topk', '--lambda_topk', '0')
report('lambda=0 reproduces vanilla (sampling_steps=3)',
       np.array_equal(pred1, pred4) and all(r1['test'][k] == r4['test'][k] for k in r1['test']))

print(f'\nSummary: {RESULTS.count("PASS")} PASS, {RESULTS.count("FAIL")} FAIL')
if KEEP:
    print('outputs kept in', SP)
else:
    for _ in range(5):   # Windows may briefly lock fresh files (e.g. antivirus scans)
        shutil.rmtree(SP, ignore_errors=True)
        if not os.path.exists(SP):
            break
        time.sleep(1)
    if os.path.exists(SP):
        print('note: could not fully remove temporary directory', SP)
sys.exit(1 if 'FAIL' in RESULTS else 0)
