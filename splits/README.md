# Splits

`<dataset>_random_splits.csv` lists, for each seed 0–9 and each retained headline ID, whether the headline is in
the training (70%), validation (10%) or test (20%) set. The scripts recreate these splits from the seed
(`run_experiments.split`), so the files are for reference and for anyone reimplementing the method.
Seeds 0–4 are the five splits of the original submission.
