"""
DiffRec + differentiable Top-K exposure regulariser.

TopKFairDiffusion extends the vanilla GaussianDiffusion without modifying it:
the vanilla training loss (incl. reweighting and importance sampling of
timesteps) is computed by the parent class; we only capture the denoiser output,
recover the predicted x_0, and add

    L = L_DiffRec + lambda_topk * L_pop^soft                       (absolute)
    L = L_DiffRec + lambda_topk * sg[mean L_DiffRec] * L_pop^soft  (relative, default)

The relative form (sg = stop-gradient) makes lambda_topk independent of the
scale of the (SNR-reweighted) DiffRec loss, which differs by orders of
magnitude across datasets / noise schedules.

L_pop^soft is the popularity regulariser of A2G-DiffRec (Li et al., SIGIR 2026,
Eq. 5-6): head over-exposure + tail under-exposure + entropy imbalance of the
head/mid/tail distribution of the top-K list. In A2G-DiffRec the top-K list is
obtained with a hard torch.topk, so L_pop carries no gradient to the denoiser.
Here the hard top-K is replaced by the Sinkhorn/OT soft top-K operator
(Xie et al., 2020), making the exposure distribution of the top-K list
differentiable w.r.t. the predicted scores.
"""

import torch as th
import torch.nn.functional as F

from models.gaussian_diffusion import GaussianDiffusion, ModelMeanType
from models.soft_topk import SoftTopK


class TopKFairDiffusion(GaussianDiffusion):
    def __init__(self, *args, pop_bins=None, topk_k=50, topk_epsilon=0.01,
                 topk_max_iter=5000, topk_tol=1e-5, lambda_topk=0.2, pop_Q_head=0.2, pop_Q_tail=0.2,
                 mask_history=True, lambda_relative=True, **kwargs):
        super().__init__(*args, **kwargs)
        assert pop_bins is not None, "pop_bins (1=head, 2=mid, 3=tail) required"
        assert 0 <= pop_Q_head and 0 <= pop_Q_tail and pop_Q_head + pop_Q_tail <= 1
        pop_bins = th.as_tensor(pop_bins, dtype=th.long, device=self.device)
        # [I, 3] one-hot bin membership
        self.bin_onehot = F.one_hot(pop_bins - 1, num_classes=3).float()
        self.soft_topk = SoftTopK(topk_k, topk_epsilon, topk_max_iter, topk_tol)
        self.topk_k = topk_k
        self.lambda_topk = lambda_topk
        self.global_Q = th.tensor([pop_Q_head, 1.0 - pop_Q_head - pop_Q_tail, pop_Q_tail],
                                  device=self.device)
        self.mask_history = mask_history
        self.lambda_relative = lambda_relative

    # ------------------------------------------------------------------ loss
    def training_losses(self, model, x_start, reweight=False):
        cache = {}

        def capturing_model(x, t):
            out = model(x, t)
            cache['x_t'], cache['t'], cache['out'] = x, t, out
            return out

        terms = super().training_losses(capturing_model, x_start, reweight)

        if self.lambda_topk > 0:
            if self.mean_type == ModelMeanType.START_X:
                pred_x0 = cache['out']
            else:
                pred_x0 = self._predict_xstart_from_eps(cache['x_t'], cache['t'], cache['out'])
            loss_pop, stats = self.soft_pop_loss(pred_x0, x_start)
            terms['loss_base'] = terms['loss'].detach()
            scale = terms['loss_base'].mean() if self.lambda_relative else 1.0
            terms['loss'] = terms['loss'] + self.lambda_topk * scale * loss_pop
            terms['loss_pop'] = loss_pop.detach()
            terms.update(stats)
        return terms

    def soft_pop_loss(self, scores, x_start, eps=1e-8):
        """Differentiable version of A2G-DiffRec's L_pop on the soft top-K list."""
        scores = scores.float()
        if self.mask_history:
            # rank only unseen items, as at inference time
            scores = scores.masked_fill(x_start > 0, float('-inf'))

        A = self.soft_topk(scores)                          # [B, I], rows sum to K
        rec_dist = (A @ self.bin_onehot) / self.topk_k      # [B, 3] soft head/mid/tail share
        rec_dist = (rec_dist + eps) / (rec_dist + eps).sum(1, keepdim=True)

        # target distribution T = gamma * H_bar + (1 - gamma) * Q,  gamma = 1 - H_bar^head
        hist = x_start.float() @ self.bin_onehot + eps      # [B, 3]
        H_mean = (hist / hist.sum(1, keepdim=True)).mean(0)
        gamma = (1.0 - H_mean[0]).clamp(0.0, 1.0)
        T = gamma * H_mean + (1.0 - gamma) * self.global_Q
        T = T / T.sum()

        L_head = F.relu(rec_dist[:, 0] - T[0]).mean()
        L_tail = F.relu(T[2] - rec_dist[:, 2]).mean()
        r_mean = rec_dist.mean(0)
        H_rec = -(r_mean * (r_mean + eps).log()).sum()
        H_T = -(T * (T + eps).log()).sum()
        L_ent = F.relu(H_T - H_rec)

        loss = L_head + L_tail + L_ent
        stats = {'soft_head': r_mean[0].detach(), 'soft_tail': r_mean[2].detach()}
        return loss, stats
