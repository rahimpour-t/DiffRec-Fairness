"""
Fairness / exposure metrics for top-K recommendation lists.

Provider side (item popularity), following A2G-DiffRec's calculate_fairness.py
(https://github.com/hcai-mms/A2G-DiffRec, itself adapted from FairDiffRec) so
numbers are comparable with that code base:
    APLT@k, DeltaExposure@k, ItemCoverage@k, LongtailCoverage@k, Gini@k, Entropy@k
Consumer side (user groups, e.g. gender), following Malitesta et al.,
"How Fair is Your Diffusion Recommender Model?", RecSys 2025:
    DeltaRecall@k, DeltaNDCG@k = |mean(group A) - mean(group B)|

Item groups:  1 = short-head, 2 = long-tail
Pop bins:     1 = head, 2 = mid, 3 = tail (by interaction mass, as in A2G-DiffRec)
"""

import numpy as np


# ---------------------------------------------------------------- item groups
def item_counts_from_train(train_csr):
    return np.asarray(train_csr.sum(axis=0)).ravel()


def load_groups(path, n_items, allowed, name='groups'):
    """
    Load a per-item group file (e.g. A2G-DiffRec's fairness/item_groups.npy with
    {1, 2} or fairness/popularity_bins_mass.npy with {1, 2, 3}) and validate it.
    """
    groups = np.asarray(np.load(path, allow_pickle=False)).astype(int).ravel()
    if len(groups) != n_items:
        raise ValueError(f'{name} ({path}) has {len(groups)} entries, expected n_items={n_items}')
    bad = set(np.unique(groups).tolist()) - set(allowed)
    if bad:
        raise ValueError(f'{name} ({path}) contains labels {sorted(bad)}, allowed {sorted(allowed)}')
    return groups


def make_item_groups(item_counts, short_head_ratio=0.2):
    """Top `short_head_ratio` of items (by train count) -> 1, rest -> 2.
    Ties in item counts are broken by item id (stable sort); A2G-DiffRec's own
    preprocessing may order ties differently, so for comparisons with A2G-based
    baselines load its item_groups.npy via load_groups instead."""
    n_items = len(item_counts)
    order = np.argsort(-item_counts, kind='stable')
    groups = np.full(n_items, 2, dtype=int)
    groups[order[:int(n_items * short_head_ratio)]] = 1
    return groups


def make_popularity_bins(item_counts, ratio=0.2):
    """
    Mass-based bins following the description of A2G-DiffRec's create_popularity_bins:
    head = most popular items covering `ratio` of all interactions,
    tail = least popular items covering at least the same mass, mid = rest.
    The exact boundary / tie handling of A2G's implementation is not verified;
    for comparisons with A2G-based baselines load its popularity_bins_mass.npy.
    """
    order = np.argsort(-item_counts, kind='stable')
    sorted_counts = item_counts[order].astype(np.float64)
    total = sorted_counts.sum()
    bins = np.full(len(item_counts), 2, dtype=int)

    cum = np.cumsum(sorted_counts)
    n_head = int(np.searchsorted(cum, ratio * total) + 1)
    head_mass = cum[n_head - 1]
    bins[order[:n_head]] = 1

    cum_tail = np.cumsum(sorted_counts[::-1])
    n_tail = int(np.searchsorted(cum_tail, head_mass) + 1)
    n_tail = min(n_tail, len(item_counts) - n_head)
    bins[order[::-1][:n_tail]] = 3
    return bins


# ------------------------------------------------------------- provider side
def _exposure_weights(k):
    w = 1.0 / np.log2(np.arange(1, k + 1) + 1)
    return w / w.sum()


def compute_delta_exposure(pred, item_groups, short_head_ratio, k):
    """|exp(short-head) - exp(long-tail) / (1/ratio - 1)|, position-discounted."""
    topk = pred[:, :k]
    w = _exposure_weights(k)[None, :]
    g = item_groups[topk]
    sh = (w * (g == 1)).sum(axis=1).mean()
    lt = (w * (g == 2)).sum(axis=1).mean()
    return float(abs(sh / 1.0 - lt / (1.0 / short_head_ratio - 1.0)))


def compute_aplt(pred, item_groups, k):
    """Share of all top-k slots occupied by long-tail items."""
    return float((item_groups[pred[:, :k]] == 2).mean())


def compute_item_coverage(pred, n_items, k):
    return float(np.unique(pred[:, :k]).size) / float(n_items)


def compute_longtail_coverage(pred, item_groups, k):
    lt_items = np.flatnonzero(item_groups == 2)
    if lt_items.size == 0:
        return 0.0
    return float(np.intersect1d(np.unique(pred[:, :k]), lt_items).size) / float(lt_items.size)


def _rec_distribution(pred, n_items, k):
    counts = np.bincount(pred[:, :k].reshape(-1), minlength=n_items).astype(np.float64)
    return counts / counts.sum() if counts.sum() > 0 else counts


def compute_gini(pred, n_items, k):
    p = np.sort(_rec_distribution(pred, n_items, k))
    N = p.size
    if N <= 1:
        return 0.0
    idx = np.arange(1, N + 1, dtype=np.float64)
    return float(np.sum((2 * idx - N - 1) * p) / (N - 1))


def compute_entropy(pred, n_items, k, base=2.0):
    p = _rec_distribution(pred, n_items, k)
    p = p[p > 0]
    return float(-(p * np.log(p) / np.log(base)).sum()) if p.size else 0.0


def compute_provider_metrics(pred, item_groups, topN, short_head_ratio=None):
    """pred: int array [n_users, >= max(topN)] of ranked item ids."""
    n_items = len(item_groups)
    if short_head_ratio is None:
        short_head_ratio = float((item_groups == 1).sum()) / n_items
    res = {}
    for k in topN:
        res[f'APLT@{k}'] = compute_aplt(pred, item_groups, k)
        res[f'DeltaExp@{k}'] = compute_delta_exposure(pred, item_groups, short_head_ratio, k)
        res[f'ItemCoverage@{k}'] = compute_item_coverage(pred, n_items, k)
        res[f'LongTailCoverage@{k}'] = compute_longtail_coverage(pred, item_groups, k)
        res[f'Gini@{k}'] = compute_gini(pred, n_items, k)
        res[f'Entropy@{k}'] = compute_entropy(pred, n_items, k)
    return res


# ------------------------------------------------------------- consumer side
def per_user_recall_ndcg(target_items, pred, k):
    """Per-user Recall@k / NDCG@k (same definitions as evaluate_utils); NaN if no targets."""
    n = len(target_items)
    recall = np.full(n, np.nan)
    ndcg = np.full(n, np.nan)
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    for u in range(n):
        gt = target_items[u]
        if len(gt) == 0:
            continue
        hits = np.isin(pred[u, :k], gt)
        recall[u] = hits.sum() / len(gt)
        idcg = disc[:min(len(gt), k)].sum()
        ndcg[u] = (hits * disc).sum() / idcg
    return recall, ndcg


def compute_consumer_metrics(target_items, pred, user_groups, topN):
    """
    user_groups: int array [n_users]; the two groups are the two distinct values
    (e.g. 0 = male, 1 = female). Users with negative labels are ignored.
    """
    labels = [g for g in np.unique(user_groups) if g >= 0]
    assert len(labels) == 2, f"expected 2 user groups, got {labels}"
    a, b = (user_groups == labels[0]), (user_groups == labels[1])
    res = {}
    for k in topN:
        rec, ndcg = per_user_recall_ndcg(target_items, pred, k)
        for name, v in (('Recall', rec), ('NDCG', ndcg)):
            ma, mb = np.nanmean(v[a]), np.nanmean(v[b])
            res[f'{name}@{k}_g{labels[0]}'] = float(ma)
            res[f'{name}@{k}_g{labels[1]}'] = float(mb)
            res[f'Delta{name}@{k}'] = float(abs(ma - mb))
    return res
