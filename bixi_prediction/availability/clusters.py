#!/usr/bin/env python3
"""Fit station-hour clusters on training data, using the frozen B_prevision flow predictions.

Clustering is unsupervised: no availability label is used. Every feature is known when the
prediction is made (past counts, LSTM-predicted flows, hour of day); the actual flows of the
target hour are never used.

Usage:
    python station_clusters.py            # fit on the train split, save to results/clusters/
"""

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from bixi_prediction.paths import RESULTS
from bixi_prediction.data.flow_inputs import load_hourly, split_inputs, windows
from bixi_prediction.models.frozen import CONTEXT_NAMES, load_frozen_model

OUTPUT_DIR = RESULTS / "clusters"
MODEL_FILE = OUTPUT_DIR / "station_clusters.joblib"
PROFILE_FILE = OUTPUT_DIR / "profil_grappes.csv"
CLUSTER_FEATURES = (
    "pred_arrivees", "pred_departs", "pred_flux_net",      # LSTM prediction (net = departures - arrivals)
    "flux_net_3h", "flux_net_24h", "activite_24h",         # observed past, same sign convention
    "heure_sin", "heure_cos",
)
CANDIDATE_K = (4, 6, 8, 10)
CHUNK = 200_000
SEED = 0


def _signed_log(values: np.ndarray) -> np.ndarray:
    return np.sign(values) * np.log1p(np.abs(values))


def cluster_features(window: np.ndarray, predicted: np.ndarray, hour: np.ndarray) -> np.ndarray:
    """Features (n, len(CLUSTER_FEATURES)) of a station-hour.

    `window` (n, hours, features) holds past counts (arrivals, departures), `predicted` (n, 2)
    the expected arrivals and departures of the target hour, `hour` (n,) its local hour 0-23.
    A positive net flow means more bikes leave than arrive.
    """
    arrivals, departures = window[:, :, 0], window[:, :, 1]
    net = departures - arrivals
    angle = 2 * np.pi * hour / 24
    return np.stack([
        np.log1p(predicted[:, 0]), np.log1p(predicted[:, 1]),
        _signed_log(predicted[:, 1] - predicted[:, 0]),
        _signed_log(net[:, -3:].sum(axis=1)), _signed_log(net.sum(axis=1)),
        np.log1p((arrivals + departures).sum(axis=1)),
        np.sin(angle), np.cos(angle),
    ], axis=1).astype(np.float32)


def split_features(hourly, split: str, frozen) -> np.ndarray:
    """Cluster features of every sample of a split, computed in chunks to limit memory."""
    samples = split_inputs(hourly, split)
    hour_column = CONTEXT_NAMES.index("heure_du_jour")
    out = []
    for start in range(0, len(samples.y), CHUNK):
        part = slice(start, start + CHUNK)
        window = windows(hourly, samples.hour_index[part], samples.station_index[part])
        context = samples.context[part]
        out.append(cluster_features(window, frozen.predict(window, context), context[:, hour_column]))
    return np.concatenate(out)


def fit_clusters(features: np.ndarray) -> dict:
    """Scale the features, pick the number of clusters by silhouette, and fit on all rows."""
    scaler = StandardScaler().fit(features)
    scaled = scaler.transform(features)
    rng = np.random.default_rng(SEED)
    sample = scaled[rng.choice(len(scaled), size=min(300_000, len(scaled)), replace=False)]
    scores = {}
    for k in CANDIDATE_K:
        labels = MiniBatchKMeans(k, random_state=SEED, n_init=3).fit_predict(sample)
        scores[k] = float(silhouette_score(sample, labels, sample_size=20_000, random_state=SEED))
        print(f"  k={k}: silhouette={scores[k]:.4f}", flush=True)
    best = max(scores, key=scores.get)
    kmeans = MiniBatchKMeans(best, random_state=SEED, n_init=10, batch_size=8192).fit(scaled)
    return {"scaler": scaler, "kmeans": kmeans, "feature_names": CLUSTER_FEATURES, "silhouette": scores}


def assign_clusters(model: dict, features: np.ndarray) -> np.ndarray:
    return model["kmeans"].predict(model["scaler"].transform(features))


def main() -> None:
    started = time.time()
    hourly = load_hourly()
    frozen = load_frozen_model()
    print("Computing training features with the frozen LSTM...", flush=True)
    features = split_features(hourly, "train", frozen)
    print(f"  {len(features):,} station-hours in {time.time() - started:.0f} s. Selecting k...", flush=True)
    model = fit_clusters(features)
    labels = assign_clusters(model, features)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_FILE)
    profile = pd.DataFrame(features, columns=CLUSTER_FEATURES).assign(grappe=labels)
    summary = profile.groupby("grappe").mean().round(3)
    summary.insert(0, "part_pct", (profile.grappe.value_counts(normalize=True).sort_index() * 100).round(2))
    summary.to_csv(PROFILE_FILE)
    print(f"k={model['kmeans'].n_clusters}; saved {MODEL_FILE} and {PROFILE_FILE}")
    print(summary.to_string())


if __name__ == "__main__":
    main()
