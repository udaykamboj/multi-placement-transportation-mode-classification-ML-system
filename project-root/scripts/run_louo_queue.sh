#!/bin/zsh
cd /Users/udaykamboj/sigma/project-root
export TRAIN_CPU=1
INTERVAL=60
echo "### LOUO queue start $(date)"

#--- wait for R1 (tag louo_u1) to finish ---
while pgrep -f "tag louo_u1" >/dev/null; do sleep $INTERVAL; done
echo "### R1 done, starting R2 $(date)"

#--- R2: aug-rich (shift+floor0.5+smoothing), base model, fs4 ---
.venv/bin/python -u scripts/train_shl.py \
  --train Bag Hand Hips Torso --train-user1 --frame-stride 4 \
  --val Torso --mask-channels gyr --norm-mode perwin --norm-floor-ratio 0.5 \
  --rotate 2 --aug-shift 8 --label-smoothing 0.05 \
  --class-weight --include-htc --stride 2 --n-clip 3 --seed 7 \
  --tag louo_r2_aug >> outputs/louo_r2_train.log 2>&1
echo "### R2 exit=$? $(date)"

#--- R3: scaled-up model, same aug pipeline, floor back to 0.35 ---
.venv/bin/python -u scripts/train_shl.py \
  --train Bag Hand Hips Torso --train-user1 --frame-stride 4 \
  --val Torso --mask-channels gyr --norm-mode perwin \
  --rotate 2 --aug-shift 8 --label-smoothing 0.05 \
  --class-weight --include-htc --stride 2 --n-clip 3 --seed 17 \
  --config configs/models/msrlstm_shl_louo_scale.yaml \
  --tag louo_r3_scale >> outputs/louo_r3_train.log 2>&1
echo "### R3 exit=$? $(date)"

echo "### LOUO queue end $(date)"