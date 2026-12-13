# Reproduce

Use `python3 -m pip install -r requirements.txt` first. The root scripts call the code in `bixi_prediction/`. Run all commands from the repository root.

## Route 1: view saved results (0 minutes)

Open [`results.md`](results.md). Charts are in `assets/`. Metrics are in `results/`.

## Route 2: run the checks (about 1 minute, CPU)

```sh
python3 -m unittest discover -s tests -t .
```

## Route 3: rerun the saved models (no retraining)

Needs `datasets/bixi-stations-heures-mai-aout-2025.csv` (Git LFS) and `results/lstm/modeles/B_prevision_graine2.pt`.

```sh
python3 station_clusters.py             # fit clusters on the train split
python3 availability_rules.py           # write group table
python3 verify_pipeline.py              # write results/clusters/verification.json
python3 make-cluster-figures.py --png   # write assets/clusters/
python3 make-figures.py --png           # LSTM charts (needs the sequence splits)
```

## Route 4: rebuild data and retrain

| Step | Command | Output |
| --- | --- | --- |
| 1. Filter | `python3 filter-data.py` | Filtered CSV files in `datasets/` |
| 2. Hourly rows | `python3 build-station-hour-dataset.py` | `bixi-stations-heures-mai-aout-2025.csv` |
| 3. Windows | `python3 build-sequence-dataset.py --window 24` | 3,422,832 sequence rows |
| 4. Split | `python3 split-sequence-dataset.py --train 70 --val 15 --test 15` | `X_*.csv`, `y_*.csv` |
| 5. RNN search | `python3 compare_rnn.py --epochs 10` | `results/rnn-optimise/` (ignored by Git) |
| 6. LSTM | `python3 run-experiments.py` | `results/lstm/` (about 5 minutes per run on an RTX 3050) |
| 7. Forest | Run `notebooks/bixi_random_forest.ipynb` | `results/random_forest/` |

Step 1 needs the raw files listed in [`datasets/README.md`](../datasets/README.md).

## What cannot be rebuilt from the repository

- The RNN checkpoints and the random forest predictions are not committed. Some RNN and forest charts in `assets/affiche/` are redrawn from earlier SVG files by `svg_chart_data.py`.
- The weather forecast is simulated with fixed seeds. It is not an archived forecast.
