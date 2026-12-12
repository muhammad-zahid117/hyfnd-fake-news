#!/usr/bin/env bash
# Reproduce every experiment in the revised paper, in order.
# CPU only. On a 2-core machine with 8 GB RAM the full run takes about two days, most of it
# RoBERTa encoding (step 2) and the GossipCop experiments (step 4). Run the GossipCop seeds one at a
# time: two GossipCop jobs in parallel can run out of memory.
set -euo pipefail
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-2}
SEEDS="0 1 2 3 4 5 6 7 8 9"

# 1. RoBERTa-base weights -> weights/roberta_base.npz and weights/bpe.json (needs weights/model.msg)
python load_weights.py

# 2. Clean and deduplicate headlines, compute frozen RoBERTa embeddings (mean and [CLS])
python prep.py
python check_data.py

# 3. Original submission pipeline (five splits): ablation study (TABLE 5, FIGURE 9) and training curves (FIGURE 4)
for ds in politifact gossipcop; do
  python run_experiments.py $ds
  python run_experiments.py $ds merge
done

# 4. Revised experiments on ten random splits (TABLES 3, 4, 6, 8, 10; FIGURES 5, 7, 8, 10, 12)
for ds in politifact gossipcop; do
  for s in $SEEDS; do python rev_experiments.py $ds $s; done
done

# 5. Chronological split and random splits of the same dated headlines (TABLE 11)
for ds in politifact gossipcop; do
  python chrono.py $ds chrono
  python chrono.py $ds 0,1,2,3,4
done

# 6. Summaries (mean +- sd, Wilcoxon tests, routing, calibration, cross-dataset)
for ds in politifact gossipcop; do
  for tag in random chrono datedrandom; do python rev_summary.py $ds $tag; done
done

# 7. Threshold rules A and B applied to the early-fusion Stage 2 (TABLE 8)
python rule_iso.py politifact
python rule_iso.py gossipcop

# 8. Learning-rate and batch-size sensitivity of the gated network (TABLE 7)
python hp_sens.py politifact $SEEDS
python hp_sens.py gossipcop 0

# 9. Near-duplicate, entity-masking and error analyses (TABLE 12, Sections 5.9 and 5.10)
for ds in politifact gossipcop; do python analysis.py $ds overlap entity errors > /dev/null; done

# 10. Timing under equal conditions (TABLE 9, FIGURE 11)
python timing.py

# 11. Reviewer round-2 checks: SVM AUC, corrected resampled t-test, overlap threshold sensitivity
python round2.py

# 12. Figures of the revised paper and the graphical abstract -> out/figures_rev/
python rev_figures.py
