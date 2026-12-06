#!/bin/bash
# Vanilla vs. SoftTopK-DiffRec, same pipeline (topk_main.py), same seeds.
# Usage (from DiffRec/):  bash scripts/run_topk.sh <ml1m|ftky> [seed] [gpu]
#
# Hyper-parameters of the diffusion backbone are those of the vanilla baselines
# in experiments/*.md. Note: the FTKY baseline was produced with sampling_steps=-1,
# which A2G-DiffRec clamps to `steps`; the equivalent here is --sampling_steps 100.
set -e
DATA=${1:-ml1m}
SEED=${2:-1}
GPU=${3:-0}
mkdir -p logs

if [ "$DATA" = "ml1m" ]; then
  COMMON="--cuda --gpu $GPU --seed $SEED --dataset ml-1m_clean --data_path ./datasets/ml-1m_clean/ \
    --lr 0.001 --weight_decay 0 --batch_size 400 --dims [200,600] --emb_size 10 --mean_type x0 \
    --steps 40 --noise_scale 0.005 --noise_min 0.005 --noise_max 0.01 --sampling_steps 0 --reweight True"
elif [ "$DATA" = "ftky" ]; then
  # FTKY_DIR: the A2G-DiffRec-preprocessed split (train/valid/test_list.npy) with its
  #   fairness/item_groups.npy and fairness/popularity_bins_mass.npy, so item groups match
  #   the A2G-based vanilla baseline exactly.
  # user_groups.npy: one label per user id (0 = male, 1 = female)
  FTKY_DIR=${FTKY_DIR:-./datasets/ftky/}
  for f in train_list.npy fairness/item_groups.npy fairness/popularity_bins_mass.npy user_groups.npy; do
    [ -f "${FTKY_DIR}${f}" ] || { echo "missing ${FTKY_DIR}${f}"; exit 1; }
  done
  COMMON="--cuda --gpu $GPU --seed $SEED --dataset ftky --data_path ${FTKY_DIR} \
    --lr 0.0001 --weight_decay 0 --batch_size 400 --dims [1000] --emb_size 10 --mean_type x0 \
    --steps 100 --noise_scale 0.1 --noise_min 0.0001 --noise_max 0.02 --sampling_steps 100 --reweight True \
    --item_groups_path ${FTKY_DIR}fairness/item_groups.npy \
    --pop_bins_path ${FTKY_DIR}fairness/popularity_bins_mass.npy \
    --user_groups_path ${FTKY_DIR}user_groups.npy"
else
  echo "unknown dataset $DATA"; exit 1
fi

# 1) vanilla DiffRec (reference, no regulariser)
python -u topk_main.py $COMMON --log_name vanilla > logs/${DATA}_vanilla_seed${SEED}.txt 2>&1

# 2) SoftTopK-DiffRec: lambda sweep at K=50 (A2G-DiffRec reporting cutoff)
for LAM in 0.05 0.1 0.2 0.5 1.0; do
  python -u topk_main.py $COMMON --use_topk --lambda_topk $LAM --topk_k 50 --topk_epsilon 0.01 \
    --pop_Q_head 0.2 --pop_Q_tail 0.4 --log_name softtopk \
    > logs/${DATA}_softtopk_lam${LAM}_seed${SEED}.txt 2>&1
done

python scripts/summarize_results.py ./results/
