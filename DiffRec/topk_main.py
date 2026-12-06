"""
Train / evaluate DiffRec with an optional differentiable Top-K fairness regulariser.

  vanilla DiffRec   : python topk_main.py ...                       (no --use_topk)
  SoftTopK-DiffRec  : python topk_main.py ... --use_topk --lambda_topk 0.2

Training, model selection (validation Recall@20) and inference follow the
original main.py; main.py itself is left untouched as the vanilla reference.
On top, this script reports provider-side (APLT, DeltaExp, coverage, Gini,
entropy) and, if --user_groups_path is given, consumer-side (DeltaRecall,
DeltaNDCG) fairness for the best checkpoint and writes everything to JSON.
"""

import argparse
import functools
import json
import os
import random
import time

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

import models.gaussian_diffusion as gd
from models.DNN import DNN
from models.topk_diffusion import TopKFairDiffusion
import evaluate_utils
import data_utils
import calculate_fairness as cf


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('true', '1', 'yes', 'y'):
        return True
    if v.lower() in ('false', '0', 'no', 'n'):
        return False
    raise argparse.ArgumentTypeError(f'boolean expected, got {v}')


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', type=str, default='ml-1m_clean')
    p.add_argument('--data_path', type=str, default='./datasets/ml-1m_clean/')
    p.add_argument('--lr', type=float, default=0.0001)
    p.add_argument('--weight_decay', type=float, default=0.0)
    p.add_argument('--batch_size', type=int, default=400)
    p.add_argument('--epochs', type=int, default=1000)
    p.add_argument('--patience', type=int, default=20, help='early stop after N epochs w/o improvement')
    p.add_argument('--eval_every', type=int, default=5)
    p.add_argument('--topN', type=str, default='[10, 20, 50, 100]')
    p.add_argument('--tst_w_val', action='store_true')
    p.add_argument('--cuda', action='store_true')
    p.add_argument('--gpu', type=str, default='0')
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--save_path', type=str, default='./saved_models/')
    p.add_argument('--results_dir', type=str, default='./results/')
    p.add_argument('--log_name', type=str, default='log')

    # model (as main.py)
    p.add_argument('--time_type', type=str, default='cat')
    p.add_argument('--dims', type=str, default='[1000]')
    p.add_argument('--norm', type=str2bool, default=False)
    p.add_argument('--emb_size', type=int, default=10)

    # diffusion (as main.py)
    p.add_argument('--mean_type', type=str, default='x0')
    p.add_argument('--steps', type=int, default=100)
    p.add_argument('--noise_schedule', type=str, default='linear-var')
    p.add_argument('--noise_scale', type=float, default=0.1)
    p.add_argument('--noise_min', type=float, default=0.0001)
    p.add_argument('--noise_max', type=float, default=0.02)
    p.add_argument('--sampling_noise', type=str2bool, default=False)
    p.add_argument('--sampling_steps', type=int, default=0)
    p.add_argument('--reweight', type=str2bool, default=True)

    # fairness groups
    p.add_argument('--short_head_ratio', type=float, default=0.2,
                   help='top share of items (by train count) treated as short-head')
    p.add_argument('--pop_mass_ratio', type=float, default=0.2,
                   help='interaction mass of the head / tail popularity bins (A2G-DiffRec)')
    p.add_argument('--item_groups_path', type=str, default='',
                   help='optional .npy (1=short-head, 2=long-tail); default: derived from train')
    p.add_argument('--pop_bins_path', type=str, default='',
                   help='optional .npy (1=head, 2=mid, 3=tail); default: derived from train')
    p.add_argument('--user_groups_path', type=str, default='',
                   help='optional .npy with one int label per user (e.g. 0=M, 1=F; -1=unknown)')

    # differentiable top-K regulariser
    p.add_argument('--use_topk', action='store_true', help='enable soft top-K fairness loss')
    p.add_argument('--lambda_topk', type=float, default=0.2)
    p.add_argument('--topk_k', type=int, default=50)
    p.add_argument('--topk_epsilon', type=float, default=0.01,
                   help='Sinkhorn entropic regularisation; 0.01 = supported default (0.001 is stress-test only)')
    p.add_argument('--topk_max_iter', type=int, default=5000, help='cap on Sinkhorn iterations')
    p.add_argument('--topk_tol', type=float, default=1e-5,
                   help='stop Sinkhorn when the relative row-marginal error is below this')
    p.add_argument('--pop_Q_head', type=float, default=0.2)
    p.add_argument('--pop_Q_tail', type=float, default=0.2)
    p.add_argument('--topk_mask_history', type=str2bool, default=True)
    p.add_argument('--topk_lambda_relative', type=str2bool, default=True,
                   help='scale lambda by the (detached) mean DiffRec loss')
    return p.parse_args()


def worker_init_fn(worker_id, seed):
    np.random.seed(seed + worker_id)


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def run_name(args):
    base = '{}_lr{}_wd{}_bs{}_dims{}_emb{}_{}_steps{}_scale{}_min{}_max{}_sample{}_reweight{}_seed{}'.format(
        args.dataset, args.lr, args.weight_decay, args.batch_size, args.dims, args.emb_size,
        args.mean_type, args.steps, args.noise_scale, args.noise_min, args.noise_max,
        args.sampling_steps, args.reweight, args.seed)
    if args.use_topk:
        base += '_softtopk_lam{}{}_k{}_eps{}_Qh{}_Qt{}'.format(
            args.lambda_topk, 'rel' if args.topk_lambda_relative else 'abs', args.topk_k, args.topk_epsilon, args.pop_Q_head, args.pop_Q_tail)
    else:
        base += '_vanilla'
    return base + '_' + args.log_name


def main():
    args = get_args()
    print('args:', args)
    set_seed(args.seed)

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    device = torch.device('cuda:0' if args.cuda else 'cpu')
    topN = eval(args.topN)
    print('Starting time:', time.strftime('%Y-%m-%d %H:%M:%S', time.localtime()))

    # ---------------------------------------------------------------- data
    train_data, valid_y_data, test_y_data, n_user, n_item = data_utils.data_load(
        args.data_path + 'train_list.npy', args.data_path + 'valid_list.npy',
        args.data_path + 'test_list.npy')
    train_dataset = data_utils.DataDiffusion(torch.FloatTensor(train_data.toarray()))
    g = torch.Generator()
    g.manual_seed(args.seed)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, pin_memory=True, shuffle=True,
                              num_workers=args.num_workers, generator=g,
                              worker_init_fn=functools.partial(worker_init_fn, seed=args.seed))
    test_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=False)
    if args.tst_w_val:
        tv_dataset = data_utils.DataDiffusion(
            torch.FloatTensor(train_data.toarray()) + torch.FloatTensor(valid_y_data.toarray()))
        test_twv_loader = DataLoader(tv_dataset, batch_size=args.batch_size, shuffle=False)
    mask_tv = train_data + valid_y_data

    item_counts = cf.item_counts_from_train(train_data)
    # Item groups: prefer the files produced by A2G-DiffRec's preprocessing
    # (fairness/item_groups.npy, fairness/popularity_bins_mass.npy) so that groups match the
    # A2G-based baselines exactly; otherwise derive them from train (tie order may differ).
    item_groups = cf.load_groups(args.item_groups_path, n_item, {1, 2}, 'item_groups') \
        if args.item_groups_path else cf.make_item_groups(item_counts, args.short_head_ratio)
    pop_bins = cf.load_groups(args.pop_bins_path, n_item, {1, 2, 3}, 'pop_bins') \
        if args.pop_bins_path else cf.make_popularity_bins(item_counts, args.pop_mass_ratio)
    user_groups = np.load(args.user_groups_path) if args.user_groups_path else None
    if user_groups is not None:
        assert len(user_groups) == n_user, f'user_groups has {len(user_groups)} entries, expected {n_user}'
    print('item groups: {} (short-head {} / {}, actual ratio {:.4f}); pop bins: {} (head/mid/tail {})'.format(
        'loaded ' + args.item_groups_path if args.item_groups_path else 'derived from train',
        int((item_groups == 1).sum()), n_item, float((item_groups == 1).mean()),
        'loaded ' + args.pop_bins_path if args.pop_bins_path else 'derived from train',
        np.bincount(pop_bins, minlength=4)[1:].tolist()))
    print('data ready.')

    # ------------------------------------------------------------ diffusion
    mean_type = {'x0': gd.ModelMeanType.START_X, 'eps': gd.ModelMeanType.EPSILON}[args.mean_type]
    diff_args = (mean_type, args.noise_schedule, args.noise_scale, args.noise_min,
                 args.noise_max, args.steps, device)
    if args.use_topk:
        diffusion = TopKFairDiffusion(
            *diff_args, pop_bins=pop_bins, topk_k=args.topk_k, topk_epsilon=args.topk_epsilon,
            topk_max_iter=args.topk_max_iter, topk_tol=args.topk_tol, lambda_topk=args.lambda_topk,
            pop_Q_head=args.pop_Q_head, pop_Q_tail=args.pop_Q_tail,
            mask_history=args.topk_mask_history,
            lambda_relative=args.topk_lambda_relative).to(device)
    else:
        diffusion = gd.GaussianDiffusion(*diff_args).to(device)

    out_dims = eval(args.dims) + [n_item]
    in_dims = out_dims[::-1]
    model = DNN(in_dims, out_dims, args.emb_size, time_type=args.time_type, norm=args.norm).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    print('Number of all parameters:', sum(p.nelement() for p in model.parameters()))

    # ----------------------------------------------------------- evaluation
    rng_devices = [device.index or 0] if device.type == 'cuda' else []

    def predict(data_loader, mask_his):
        # p_sample draws noise when sampling_steps > 0: evaluate under a fixed seed in a
        # forked RNG so (i) the same checkpoint always gives the same predictions and
        # (ii) evaluation does not perturb the training RNG stream.
        model.eval()
        preds = []
        with torch.no_grad(), torch.random.fork_rng(devices=rng_devices):
            torch.manual_seed(args.seed)
            if device.type == 'cuda':
                torch.cuda.manual_seed(args.seed)
            for batch_idx, batch in enumerate(data_loader):
                start = batch_idx * args.batch_size
                his_data = mask_his[start:start + len(batch)]
                batch = batch.to(device)
                prediction = diffusion.p_sample(model, batch, args.sampling_steps, args.sampling_noise)
                prediction[his_data.nonzero()] = -np.inf
                _, indices = torch.topk(prediction, topN[-1])
                preds.append(indices.cpu().numpy())
        return np.concatenate(preds, axis=0)

    def targets(data_te):
        return [data_te[i, :].nonzero()[1].tolist() for i in range(data_te.shape[0])]

    valid_targets, test_targets = targets(valid_y_data), targets(test_y_data)

    def evaluate(split):
        if split == 'valid':
            pred = predict(test_loader, train_data)
            tgt = valid_targets
        else:
            pred = predict(test_twv_loader if args.tst_w_val else test_loader, mask_tv)
            tgt = test_targets
        return pred, tgt, evaluate_utils.computeTopNAccuracy(tgt, pred.tolist(), topN)

    def fairness(pred, tgt):
        # short_head_ratio=None -> actual share of group-1 items (as A2G-DiffRec), not the nominal ratio
        res = cf.compute_provider_metrics(pred, item_groups, topN, short_head_ratio=None)
        if user_groups is not None:
            res.update(cf.compute_consumer_metrics(tgt, pred, user_groups, topN))
        return res

    # -------------------------------------------------------------- training
    name = run_name(args)
    os.makedirs(args.save_path, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)
    ckpt_path = os.path.join(args.save_path, name + '.pth')

    best_recall, best_epoch = -100, 0
    best_valid, best_test = None, None
    history = []
    print('Start training...')
    for epoch in range(1, args.epochs + 1):
        if epoch - best_epoch >= args.patience:
            print('-' * 18 + '\nExiting from training early')
            break
        model.train()
        start_time = time.time()
        total_loss, total_pop, n_batches = 0.0, 0.0, 0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            losses = diffusion.training_losses(model, batch, args.reweight)
            loss = losses['loss'].mean()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            total_pop += float(losses.get('loss_pop', 0.0))
            n_batches += 1

        msg = 'Epoch {:03d} train loss {:.4f}'.format(epoch, total_loss)
        if 'soft_head' in losses:
            msg += ' | L_pop(avg) {:.4f} soft head/tail {:.3f}/{:.3f}'.format(
                total_pop / n_batches, float(losses['soft_head']), float(losses['soft_tail']))
        print(msg + ' | ' + time.strftime('%H:%M:%S', time.gmtime(time.time() - start_time)))

        if epoch % args.eval_every == 0:
            _, _, valid_res = evaluate('valid')
            _, _, test_res = evaluate('test')
            evaluate_utils.print_results(None, valid_res, test_res)
            history.append({'epoch': epoch, 'train_loss': total_loss,
                            'valid_recall': valid_res[1], 'test_recall': test_res[1]})
            if valid_res[1][1] > best_recall:  # Recall@20 as selection (as main.py)
                best_recall, best_epoch = valid_res[1][1], epoch
                best_valid, best_test = valid_res, test_res
                torch.save(model.state_dict(), ckpt_path)
        print('---' * 18)

    # ----------------------------------------------- final eval on best model
    print('=' * 54)
    print('End. Best Epoch {:03d}'.format(best_epoch))
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    v_pred, v_tgt, best_valid = evaluate('valid')
    t_pred, t_tgt, best_test = evaluate('test')
    # evaluation is seeded, so the reloaded best checkpoint must reproduce the selection metric
    if abs(best_valid[1][1] - best_recall) > 1e-12:
        print('WARNING: re-evaluated valid Recall@20 {} != selected {}'.format(best_valid[1][1], best_recall))
    evaluate_utils.print_results(None, best_valid, best_test)
    valid_fair, test_fair = fairness(v_pred, v_tgt), fairness(t_pred, t_tgt)
    for k in topN:
        print('[Test fairness @{}] '.format(k) + ' '.join(
            '{}={:.4f}'.format(m.split('@')[0], v) for m, v in test_fair.items()
            if m.endswith('@{}'.format(k))))

    def acc_dict(r):
        return {f'{m}@{k}': r[i][j] for i, m in enumerate(['Precision', 'Recall', 'NDCG', 'MRR'])
                for j, k in enumerate(topN)}

    out = {'args': vars(args), 'best_epoch': best_epoch, 'checkpoint': ckpt_path,
           'valid': {**acc_dict(best_valid), **valid_fair},
           'test': {**acc_dict(best_test), **test_fair}, 'history': history}
    res_path = os.path.join(args.results_dir, name + '.json')
    with open(res_path, 'w') as f:
        json.dump(out, f, indent=2)
    np.save(os.path.join(args.results_dir, name + '_test_top{}.npy'.format(topN[-1])), t_pred)
    print('results saved to', res_path)
    print('End time:', time.strftime('%Y-%m-%d %H:%M:%S', time.localtime()))


if __name__ == '__main__':
    main()
