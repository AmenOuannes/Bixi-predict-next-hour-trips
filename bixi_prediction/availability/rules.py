#!/usr/bin/env python3
"""Group station-hour clusters into availability groups with documented rules.

No availability label exists. The group names are hypotheses drawn from flow patterns:
a positive net flow means more bikes leave than arrive, so a station that loses bikes in
the past and is predicted to keep losing them may run empty.

Rules, applied to the center of each cluster (original units, signed-log of the net flow):
  - possibly_empty:    predicted net flow, net flow of the last 3 h and net flow of the last 24 h
                       are all above +NET_THRESHOLD (sustained net departures).
  - likely_available:  the same three values are all below -NET_THRESHOLD (sustained net arrivals).
  - uncertain:         every other cluster, such as low-activity clusters. A quiet station with
                       bikes and an empty one look the same in trip data.

Answer: possibly_empty -> no bike; likely_available -> bike. Uncertain clusters still get a
yes/no answer (UNCERTAIN_ANSWER) with the uncertain flag set.

Usage:
    python availability_rules.py          # print the group of each saved cluster
"""

import joblib
import numpy as np
import pandas as pd

from bixi_prediction.availability.clusters import MODEL_FILE, OUTPUT_DIR, assign_clusters

NET_THRESHOLD = 0.25  # signed-log units: about 0.28 trips of net flow
NET_FEATURES = ("pred_flux_net", "flux_net_3h", "flux_net_24h")
UNCERTAIN_ANSWER = True  # assumption: without flow evidence of a shortage, answer "bike available"
GROUPS_FILE = OUTPUT_DIR / "groupes_grappes.csv"


def group_clusters(model: dict) -> pd.DataFrame:
    """Return one row per cluster: its center (original units), group and yes/no answer."""
    centers = pd.DataFrame(
        model["scaler"].inverse_transform(model["kmeans"].cluster_centers_),
        columns=model["feature_names"],
    )
    net = centers[list(NET_FEATURES)]
    centers["groupe"] = np.select(
        [(net > NET_THRESHOLD).all(axis=1), (net < -NET_THRESHOLD).all(axis=1)],
        ["possibly_empty", "likely_available"],
        default="uncertain",
    )
    centers["incertain"] = centers["groupe"] == "uncertain"
    centers["velo_disponible"] = np.select(
        [centers["groupe"] == "likely_available", centers["groupe"] == "possibly_empty"],
        [True, False],
        default=UNCERTAIN_ANSWER,
    )
    centers.index.name = "grappe"
    return centers


def predict_availability(model: dict, features: np.ndarray) -> pd.DataFrame:
    """Cluster, group, answer and uncertain flag for each row of cluster features."""
    clusters = assign_clusters(model, features)
    table = group_clusters(model).loc[clusters, ["groupe", "velo_disponible", "incertain"]]
    table.insert(0, "grappe", clusters)
    return table.reset_index(drop=True)


def main() -> None:
    table = group_clusters(joblib.load(MODEL_FILE))
    table.round(3).to_csv(GROUPS_FILE)
    print(f"Saved {GROUPS_FILE}")
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
