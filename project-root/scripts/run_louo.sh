#!/bin/zsh
cd /Users/udaykamboj/sigma/project-root
for i in {1..600}; do
  if grep -q "### ALL DONE" outputs/user1_parse.log 2>/dev/null; then break; fi
  sleep 30
done
grep -q "### ALL DONE" outputs/user1_parse.log || { echo "TIMEOUT waiting for parse" >> outputs/louo_u1_train.log; exit 1; }
echo "### LOUO training start $(date)" >> outputs/louo_u1_train.log
.venv/bin/python -u scripts/train_shl.py \
  --train Bag Hand Hips Torso --train-user1 --frame-stride 3 \
  --val Torso --mask-channels gyr --norm-mode perwin --rotate 2 \
  --class-weight --include-htc --stride 2 --n-clip 3 --seed 42 \
  --tag louo_u1 >> outputs/louo_u1_train.log 2>&1
echo "### LOUO training end rc=$? $(date)" >> outputs/louo_u1_train.log