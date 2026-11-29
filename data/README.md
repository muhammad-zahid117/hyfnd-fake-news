# Data

The headlines are not redistributed here. Download them from the FakeNewsNet repository:

```bash
git clone https://github.com/KaiDMML/FakeNewsNet
cp FakeNewsNet/dataset/*.csv data/
```

The runs in the paper used commit `654361e` (September 2021). This gives `politifact_fake.csv`,
`politifact_real.csv`, `gossipcop_fake.csv` and `gossipcop_real.csv` in this folder.

`prep.py` cleans and deduplicates them. The files `retained_ids_politifact.csv` (949 rows) and
`retained_ids_gossipcop.csv` (20,274 rows) list the IDs and labels of the headlines that remain, in the order
used by the experiments. After running `prep.py`, `out/<dataset>_clean.csv` should contain exactly these IDs in
this order; `check_data.py` verifies that.
