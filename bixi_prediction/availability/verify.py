#!/usr/bin/env python3
"""Verify the frozen-LSTM + clusters + rules pipeline on the validation and test splits.

Nothing is refitted on disk: the LSTM checkpoint and the saved cluster model are only read.
The test split was already viewed for the LSTM, so these numbers are descriptive.

Checks:
  - the checkpoint hash is the one recorded in git history of this work (frozen);
  - count error (MAE) of the frozen LSTM on each split;
  - determinism: the same features give the same groups twice;
  - cluster drift: share of each group per split, compared with the train split;
  - cluster stability: agreement (adjusted Rand index) with a refit on another seed and with a refit on the split;
  - group separation: mean actual next-hour net flow (departures - arrivals) of each group;
  - edge cases: zero-activity windows, sustained net departures, missing forecast weather.

Usage:
    python verify_pipeline.py             # writes results/clusters/verification.json
"""

import hashlib
import json

import joblib
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import adjusted_rand_score

from bixi_prediction.availability.rules import NET_FEATURES, NET_THRESHOLD, predict_availability
from bixi_prediction.data.flow_inputs import load_hourly, split_inputs, windows
from bixi_prediction.models.frozen import CHECKPOINT, load_frozen_model
from bixi_prediction.availability.clusters import CHUNK, MODEL_FILE, OUTPUT_DIR, SEED, cluster_features

CHECKPOINT_SHA256 = "152f23489fb9d1a4da15fb9345bbf26528416759e9acabbff0d3cb6da87b3261"
REPORT_FILE = OUTPUT_DIR / "verification.json"
ARI_SAMPLE = 300_000
HOUR_COLUMN = 0  # heure_du_jour in the model context


def evaluate_split(hourly, split, frozen):
    """Cluster features, LSTM MAE and missing-forecast mask of one split."""
    samples = split_inputs(hourly, split)
    features, predicted = [], []
    for start in range(0, len(samples.y), CHUNK):
        part = slice(start, start + CHUNK)
        window = windows(hourly, samples.hour_index[part], samples.station_index[part])
        context = samples.context[part]
        pred = frozen.predict(window, context)
        predicted.append(pred)
        features.append(cluster_features(window, pred, context[:, HOUR_COLUMN]))
    features, predicted = np.concatenate(features), np.concatenate(predicted)
    mae = np.abs(predicted - samples.y).mean(axis=0)
    return (features, {"mae_arrivees": float(mae[0]), "mae_departs": float(mae[1])},
            samples.context[:, -1] == 1, samples.y[:, 1] - samples.y[:, 0])


def refit_agreement(model, features, seed):
    """Adjusted Rand index between the saved clusters and a new fit of the same size."""
    rng = np.random.default_rng(seed)
    rows = rng.choice(len(features), size=min(ARI_SAMPLE, len(features)), replace=False)
    scaled = model["scaler"].transform(features[rows])
    refit = MiniBatchKMeans(model["kmeans"].n_clusters, random_state=seed, n_init=10).fit_predict(scaled)
    return float(adjusted_rand_score(model["kmeans"].predict(scaled), refit))


def main() -> None:
    digest = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
    if digest != CHECKPOINT_SHA256:
        raise SystemExit("The LSTM checkpoint changed since step 1.")
    model = joblib.load(MODEL_FILE)
    hourly, frozen = load_hourly(), load_frozen_model()
    names = list(model["feature_names"])
    report = {"checkpoint_sha256": digest, "k": int(model["kmeans"].n_clusters), "splits": {}}

    for split in ("train", "val", "test"):
        features, mae, missing, actual_net = evaluate_split(hourly, split, frozen)
        result = predict_availability(model, features)
        again = predict_availability(model, features)
        net = features[:, [names.index(n) for n in NET_FEATURES]]
        sustained = (net > NET_THRESHOLD).all(axis=1)
        zero_activity = features[:, names.index("activite_24h")] == 0
        report["splits"][split] = {
            "samples": int(len(features)), **mae,
            "deterministic": bool(result.equals(again)),
            "group_share_pct": (result.groupe.value_counts(normalize=True) * 100).round(2).to_dict(),
            "answer_yes_pct": round(float(result.velo_disponible.mean() * 100), 2),
            "uncertain_pct": round(float(result.incertain.mean() * 100), 2),
            # Label-free check: do the groups separate the ACTUAL next-hour net flow (departures - arrivals)?
            "actual_next_hour_net_flow_by_group": {
                group: {"mean": round(float(actual_net[result.groupe == group].mean()), 3),
                        "share_net_positive_pct": round(float((actual_net[result.groupe == group] > 0).mean() * 100), 2)}
                for group in ("possibly_empty", "uncertain", "likely_available")
            },
            "refit_ari_other_seed": round(refit_agreement(model, features, SEED + 1), 3),
            "edge_cases": {
                "zero_activity_24h_pct_of_rows": round(float(zero_activity.mean() * 100), 2),
                "zero_activity_uncertain_pct": round(float(result.incertain[zero_activity].mean() * 100), 2)
                if zero_activity.any() else None,
                "sustained_departures_pct_of_rows": round(float(sustained.mean() * 100), 2),
                "sustained_departures_no_bike_pct": round(float((~result.velo_disponible[sustained]).mean() * 100), 2)
                if sustained.any() else None,
                "missing_forecast_rows": int(missing.sum()),
                "missing_forecast_uncertain_pct": round(float(result.incertain[missing].mean() * 100), 2)
                if missing.any() else None,
            },
        }
        print(split, json.dumps(report["splits"][split], indent=1), flush=True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {REPORT_FILE}")


if __name__ == "__main__":
    main()
