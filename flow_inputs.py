#!/usr/bin/env python3
"""Build inputs for the frozen B_prevision LSTM from the hourly station CSV.

The checked-in sequence splits have no target-hour context, so windows and context are
rebuilt here with the same rules as build-sequence-dataset.py and split-sequence-dataset.py.
The target-hour weather is a simulated forecast (same noise as the training of seed 2),
never the observed weather of the hour to predict.
"""

import importlib.util
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from frozen_flow_model import CONTEXT_NAMES, FEATURE_NAMES

ROOT = Path(__file__).parent
HOURLY_FILE = ROOT / "datasets" / "bixi-stations-heures-mai-aout-2025.csv"
WINDOW = 24
SPLIT_PERCENT = {"train": 70, "val": 15, "test": 15}
SPLIT_INDEX = {"train": 0, "val": 1, "test": 2}  # same index as in run-experiments.py
FORECAST_SEED = 2  # seed of the saved B_prevision_graine2 checkpoint
TARGET_WEATHER = ("temp_cible", "pluie_mm_cible", "nuages_cible", "vent_cible", "humidite_cible")
CONTEXT_COLUMNS = CONTEXT_NAMES[:-1]  # meteo_cible_manquante is derived


def _load_script(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@dataclass(frozen=True)
class Hourly:
    """Hourly data as dense arrays: H hours, S stations."""

    hours: list[str]
    stations: pd.DataFrame      # columns station, arrondissement; row = station index
    counts: np.ndarray          # (H, S, 2) arrivals, departures
    context: np.ndarray         # (H, S, len(CONTEXT_COLUMNS)) observed values; missing weather is NaN


@dataclass(frozen=True)
class SplitInputs:
    """Samples of one split, ordered by target hour then station (as in the sequence CSV)."""

    context: np.ndarray         # (n, len(CONTEXT_NAMES)) forecast-like target-hour context
    y: np.ndarray               # (n, 2) actual arrivals, departures of the target hour
    hour_index: np.ndarray      # (n,) row in Hourly.hours
    station_index: np.ndarray   # (n,) row in Hourly.stations


def load_hourly(path: Path = HOURLY_FILE) -> Hourly:
    columns = ["station", "arrondissement", "heure", "arrivees_cette_heure", "departs_cette_heure",
               *CONTEXT_COLUMNS]
    df = pd.read_csv(path, usecols=columns)
    hour_codes, hours = pd.factorize(df["heure"])  # the file is in chronological order
    pairs = pd.MultiIndex.from_frame(df[["station", "arrondissement"]])
    station_codes, stations = pd.factorize(pairs)
    n_hours, n_stations = len(hours), len(stations)
    flat = hour_codes * n_stations + station_codes
    if len(df) != n_hours * n_stations or len(np.unique(flat)) != len(df):
        raise ValueError("The hourly CSV must have exactly one row per station and hour.")

    def dense(names):
        out = np.empty((n_hours * n_stations, len(names)), dtype=np.float32)
        out[flat] = df[list(names)].to_numpy(dtype=np.float32)  # empty weather cells become NaN
        return out.reshape(n_hours, n_stations, len(names))

    return Hourly(
        hours=list(hours),
        stations=stations.to_frame(index=False, name=["station", "arrondissement"]),
        counts=dense(("arrivees_cette_heure", "departs_cette_heure")),
        context=dense(CONTEXT_COLUMNS),
    )


def split_target_hours(hourly: Hourly, split: str) -> np.ndarray:
    """Target-hour indices of a split, using the chronological rule of split-sequence-dataset.py."""
    assign = _load_script("split_sequence_dataset", "split-sequence-dataset.py").assign_hours
    targets = hourly.hours[WINDOW:]  # the first WINDOW hours have no full window
    names = assign(targets, SPLIT_PERCENT, WINDOW)
    return np.array([i + WINDOW for i, hour in enumerate(targets) if names.get(hour) == split])


def split_inputs(hourly: Hourly, split: str) -> SplitInputs:
    hours = split_target_hours(hourly, split)
    n_stations = len(hourly.stations)
    context = hourly.context[hours].reshape(-1, len(CONTEXT_COLUMNS))
    weather = [CONTEXT_COLUMNS.index(name) for name in TARGET_WEATHER]
    missing = np.isnan(context[:, weather]).any(axis=1)
    context = np.nan_to_num(context)  # missing weather becomes 0 and is flagged, as in the sequence CSV
    context[missing[:, None] & np.isin(np.arange(context.shape[1]), weather)[None, :]] = 0
    context = np.concatenate([context, missing[:, None].astype(np.float32)], axis=1)

    experiments = _load_script("run_experiments", "run-experiments.py")
    forecast = experiments.forecast_context(
        SimpleNamespace(C=context, context_names=CONTEXT_NAMES),
        1000 * FORECAST_SEED + SPLIT_INDEX[split],
    )
    return SplitInputs(
        context=forecast,
        y=hourly.counts[hours].reshape(-1, 2),
        hour_index=np.repeat(hours, n_stations),
        station_index=np.tile(np.arange(n_stations), len(hours)),
    )


def windows(hourly: Hourly, hour_index: np.ndarray, station_index: np.ndarray) -> np.ndarray:
    """Raw windows (n, WINDOW, len(FEATURE_NAMES)) ending the hour before each target hour.

    Only arrivals and departures are filled; the frozen model does not use the other features.
    """
    out = np.zeros((len(hour_index), WINDOW, len(FEATURE_NAMES)), dtype=np.float32)
    steps = hour_index[:, None] - WINDOW + np.arange(WINDOW)[None, :]
    out[:, :, :2] = hourly.counts[steps, station_index[:, None]]
    return out
