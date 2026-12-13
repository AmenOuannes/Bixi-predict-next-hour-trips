#!/usr/bin/env python3
"""Load the saved B_prevision LSTM (frozen) and predict next-hour arrivals and departures."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from bixi_prediction.paths import RESULTS
from bixi_prediction.models.rnn import BixiRNN, ContextEncoder, RNNConfig, select_features

CHECKPOINT = RESULTS / "lstm" / "modeles" / "B_prevision_graine2.pt"
# Column order of the sequence CSV (build-sequence-dataset.py); the saved encoder expects this order.
FEATURE_NAMES = ("arrivees", "departs", "pluie", "soleil", "chaud", "travaux", "meteo_manquante")
CONTEXT_NAMES = (
    "heure_du_jour", "jour_semaine", "ferie", "temp_cible", "pluie_mm_cible", "nuages_cible",
    "vent_cible", "humidite_cible", "travaux_500m", "panne_metro_500m", "meteo_cible_manquante",
)
BATCH = 8192


@dataclass(frozen=True)
class FrozenFlowModel:
    model: BixiRNN
    encoder: ContextEncoder
    sequence_index: list[int]  # columns of X used by the model
    context_index: list[int]   # columns of C used by the model
    device: torch.device

    @torch.no_grad()
    def predict(self, x: np.ndarray, context: np.ndarray) -> np.ndarray:
        """Return expected counts (n, 2) = arrivals, departures.

        `x` has shape (n, window, len(FEATURE_NAMES)) with raw counts; `context` has shape
        (n, len(CONTEXT_NAMES)) with target-hour forecast values, never observed future flows.
        """
        if x.ndim != 3 or x.shape[2] != len(FEATURE_NAMES):
            raise ValueError(f"x must have shape (n, window, {len(FEATURE_NAMES)}).")
        if context.shape != (len(x), len(CONTEXT_NAMES)):
            raise ValueError(f"context must have shape (n, {len(CONTEXT_NAMES)}).")
        seq = np.log1p(np.asarray(x[:, :, self.sequence_index], dtype=np.float32))
        ctx = self.encoder.transform(np.asarray(context[:, self.context_index], dtype=np.float32))
        out = []
        for start in range(0, len(seq), BATCH):
            xb = torch.from_numpy(seq[start:start + BATCH]).to(self.device)
            cb = torch.from_numpy(ctx[start:start + BATCH]).to(self.device)
            out.append(self.model(xb, cb).float().cpu())
        return torch.expm1(torch.cat(out)).clamp_min(0).numpy()


def load_frozen_model(path: Path = CHECKPOINT, device: str | torch.device = "cpu") -> FrozenFlowModel:
    """Load a checkpoint written by run-experiments.py. Weights are put in eval mode and frozen."""
    device = torch.device(device)
    saved = torch.load(path, map_location=device, weights_only=False)
    sequence_index, context_index = select_features(saved["groupes"], FEATURE_NAMES, CONTEXT_NAMES)
    encoder = ContextEncoder([CONTEXT_NAMES[i] for i in context_index])
    encoder.mean, encoder.std = saved["encoder_mean"], saved["encoder_std"]
    model = BixiRNN(len(sequence_index), RNNConfig(**saved["config"]), encoder.output_size).to(device)
    model.load_state_dict(saved["state_dict"])
    model.eval().requires_grad_(False)
    return FrozenFlowModel(model, encoder, sequence_index, context_index, device)
