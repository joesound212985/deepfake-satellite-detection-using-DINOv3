#!/bin/bash
# Check B of GDD_FORMAT_PROTOCOL.md (2026-11-29): the GDD-trained checkpoints on the four GDD test subsets with every image
# re-encoded as JPEG quality 90. Evaluation only; existing outputs are skipped.
source ~/Desktop/.venv/bin/activate
cd ~/grsl; mkdir -p logs
log() { echo "| $(date -Is) | $1 | $2 | $3 |" >> RUNLOG.md; }
R=$HOME/results_dinov3/vit/dinov3-vitl16-pretrain-sat493m; SAT=facebook/dinov3-vitl16-pretrain-sat493m
for S in 42 43 44; do for split in indomain crossgenerator crossdomain localization; do
  name=gddfmt_jpeg90_s${S}_gdd_$split; [ -f ${name}_metrics.json ] && continue
  log "\`python eval_cross_dataset.py --dinov3 $SAT --ckpt $R/gdd_s$S/best_checkpoint.pt --out ${name}_metrics.json --dataset gdd --gdd-split $split --root ~/data/gdd --degrade jpeg:90\`" "$name" "started"
  python eval_cross_dataset.py --dinov3 $SAT --ckpt $R/gdd_s$S/best_checkpoint.pt --out ${name}_metrics.json --dataset gdd --gdd-split $split --root $HOME/data/gdd --degrade jpeg:90 > logs/$name.log 2>&1
  rc=$?; [ -f ${name}_metrics.json ] && log "" "$name" "exit=$rc, written" || log "" "$name" "exit=$rc, FAILED (logs/$name.log)"
done; done
