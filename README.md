# HyFND: a confidence-based cascade for efficient hybrid fake news detection

Code, data splits and results for the paper *HyFND: A Confidence-Based Cascade for Efficient Hybrid Fake News
Detection* (M. Zahid, N. Bhowmick, S. S. Jaffer, J. Bolla, G. Mustafa, S. Shaoib and Y. Amin).

HyFND classifies a news headline as real or fake in two stages:

1. **Stage 1:** logistic regression on sparse TF-IDF features (word 1–2-grams and character 3–5-grams) and
   16 stylistic features. If its confidence `max(p, 1 - p)` is at least `τ`, its label is final.
2. **Stage 2:** only for the remaining headlines. Logistic regression on the concatenation of the TF-IDF
   vector, the stylistic features and a frozen RoBERTa-base embedding (early fusion).

`τ` is chosen on 5-fold out-of-fold predictions over the training and validation data: the smallest value
whose F1-score is within 0.1 points of the best. No test data are used.

The code also contains the comparison models analysed in the paper: a gated fusion network, a late gated
fusion variant (HyFND-LGF), stacking without a gate, and the baselines.

## Main results (ten random splits, mean ± standard deviation)

| Model | PolitiFact F1 (%) | GossipCop F1 (%) | Headlines sent to the transformer |
|---|---|---|---|
| TF-IDF + LR | 82.86 ± 3.54 | 66.95 ± 1.09 | 0% |
| Stage 1 alone | 82.42 ± 4.32 | 67.31 ± 1.10 | 0% |
| Early fusion + LR | 83.63 ± 3.83 | 68.02 ± 0.85 | 100% |
| **HyFND cascade** | **84.09 ± 4.15** | **68.28 ± 0.80** | 32.8% / 10.3% |

All numbers in the paper are in `results/`. The per-split files in `results/per_split/` hold every metric for
every model and split.

## Repository layout

| Path | Contents |
|---|---|
| `roberta_np.py` | RoBERTa-base encoder and byte-level BPE tokenizer in NumPy (no PyTorch needed) |
| `load_weights.py` | converts the RoBERTa-base weights from spaCy's `en_core_web_trf` package |
| `prep.py` | cleaning, deduplication and RoBERTa embeddings |
| `features.py` | lexical (TF-IDF) and stylistic views |
| `fusion.py` | gated fusion network (autograd + Adam) |
| `latefusion.py` | late gated fusion (HyFND-LGF) |
| `run_experiments.py` | original five-split pipeline, ablation study, shared helpers (`split`, `metrics`) |
| `rev_experiments.py` | revised experiments: all models, cascades, out-of-fold threshold rule, calibration, cross-dataset |
| `rev_summary.py` | mean ± sd, Wilcoxon and McNemar tests, routing statistics |
| `rule_iso.py` | old threshold rules applied to the early-fusion Stage 2 |
| `chrono.py` | chronological split (dates from tweet IDs) |
| `hp_sens.py` | learning-rate and batch-size sensitivity |
| `analysis.py` | near-duplicate overlap, entity masking, error analysis |
| `timing.py` | end-to-end timing, median of three runs |
| `rev_figures.py`, `figures.py` | figures and graphical abstract |
| `extra.py`, `summarize.py`, `make_tables.py`, `figdata.py`, `graphical_abstract.py` | scripts of the original submission |
| `check_data.py` | checks that your cleaned data and splits match ours |
| `data/` | retained headline IDs and labels (the headlines themselves come from FakeNewsNet) |
| `splits/` | train/validation/test assignment of every headline for seeds 0–9 |
| `results/` | result files of the reported runs |

## Setup

Python 3.11 or newer, CPU only.

```bash
pip install -r requirements.txt
```

**Data.** Download FakeNewsNet (see `data/README.md`):

```bash
git clone https://github.com/KaiDMML/FakeNewsNet
cp FakeNewsNet/dataset/*.csv data/
```

**RoBERTa-base weights.** Download spaCy's `en_core_web_trf-3.8.0` wheel from
<https://github.com/explosion/spacy-models/releases/tag/en_core_web_trf-3.8.0>. Unzip it, and copy the file
`en_core_web_trf/en_core_web_trf-3.8.0/transformer/model` to `weights/model.msg`. `load_weights.py` converts it
to NumPy arrays. spaCy itself is not needed.

## Reproducing the paper

```bash
bash run_all.sh
```

This runs every step in order. Each step can also be run on its own; see the comments in `run_all.sh`.
Outputs go to `out/`. Compare them with `results/`. Seeds 0–4 reproduce the original submission's numbers
exactly.

| Paper item | Script | Output |
|---|---|---|
| TABLE 2 (dataset statistics) | `prep.py` | `out/data_stats.json` |
| TABLES 3, 4; FIGURE 5 | `rev_experiments.py`, `rev_summary.py` | `out/rev_summary_<dataset>_random.json` |
| TABLE 5; FIGURE 9 (ablation) | `run_experiments.py` | `out/results_<dataset>.json` |
| TABLE 6 (fusion variants) | `rev_experiments.py` (SVD study, LGF, stacking, [CLS]) | `out/rev_summary_<dataset>_random.json` |
| TABLE 7 (learning rate, batch size) | `hp_sens.py` | `out/hp_<dataset>_seed<s>.json` |
| TABLE 8 (threshold rules) | `rev_experiments.py`, `rule_iso.py` | `out/rule_iso_<dataset>.json` |
| TABLE 9; FIGURE 11 (timing) | `timing.py` | `out/rev_timing.json` |
| TABLE 10; FIGURE 12 (cross-dataset) | `rev_experiments.py` (seeds 0–4) | `cross` in `out/rev_summary_<dataset>_random.json` |
| TABLE 11 (chronological) | `chrono.py` | `out/rev_summary_<dataset>_chrono.json`, `..._datedrandom.json` |
| TABLE 12; Sections 5.9, 5.10 | `analysis.py` | `out/overlap_<dataset>.json`, `out/entity_<dataset>.json`, `out/errors_<dataset>.json` |
| SVM AUC (TABLES 3, 4); corrected resampled t-test (Section 5.1); near-duplicate threshold sensitivity (Section 5.9) | `round2.py` | `out/round2.json` |
| Calibration (Section 5.5) | `rev_experiments.py` | `calibration` in `out/rev_summary_<dataset>_random.json` |
| FIGURES 1, 2, 5, 7, 8, 10–12; graphical abstract | `rev_figures.py` | `out/figures_rev/` |

## Environment of the reported runs

2-core Intel Xeon virtual machine (2.8 GHz, 8 GB RAM, no GPU), Python 3.13, NumPy 2.5.3, SciPy 1.18.1,
scikit-learn 1.9.1. Absolute times depend on the hardware. The share of headlines sent to the transformer
does not.

## Citation

If you use this code, please cite the paper (full reference to be added on publication).

## License

Code: MIT (see `LICENSE`). FakeNewsNet and the RoBERTa weights are distributed by their own authors under their
own terms and are not included here.
