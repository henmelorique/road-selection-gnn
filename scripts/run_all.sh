#!/bin/bash
# Run 2: per-segment predictions (resumable: existing .npz files are skipped) and analyses.
set -e
cd "$(dirname "$0")"
python3 run_preds.py rf,mlp,gnn 0,1,2,3,4                       # main models, 5 seeds
for cfg in T S G; do CFG=$cfg ANG=45 python3 run_preds.py rf,mlp,gnn 0,1,2; done   # attribute groups
for a in 30 60; do CFG=all ANG=$a python3 run_preds.py rf,mlp,gnn 0,1,2; done      # stroke angle
python3 analise.py
python3 analise2.py
python3 abl_eval.py
