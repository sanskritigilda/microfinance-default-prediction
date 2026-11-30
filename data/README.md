# Dataset notes

## Bundled sample

`sample_dataset.csv` contains 1,000 anonymised records derived from the public
[UCI Statlog German Credit Data](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data)
dataset. Attribute codes were decoded into readable labels by `scripts/prepare_dataset.py`.
No values were simulated or invented.

## Proxy disclosure

This is a **general credit-risk dataset**, not data from a microfinance institution. It is used
as a documented proxy because it is public and reproducible. It must not be described as actual
microfinance customer data.

## Target encoding

- Source class `1` (good credit) → `default = 0`
- Source class `2` (bad credit) → `default = 1`

## Files

- `raw/german_credit.zip`: original archive downloaded from UCI
- `raw/german.data`: original coded data file
- `raw/german.doc`: original documentation
- `sample_dataset.csv`: decoded, analysis-ready CSV
- `predictions.db`: created locally on first saved prediction (not bundled)

Upload your own CSV from the **Dataset Explorer** page. The app auto-detects likely target and
identifier columns, but you should confirm both selections before training.
