"""Build recording metadata, the quality ledger, and window-level feature data."""

from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_io import (
    RECORD_COLUMNS,
    SENSORS_CM,
    list_recordings,
    open_dataset,
    read_modal_inventory,
    read_signal,
)
from src.feature_engineering import extract_window_features, feature_columns, iter_windows


WINDOW_COLUMNS = ["window_start_sample", "window_start_s", "window_end_s"]


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        config = json.load(stream)
    window = config["window_seconds"]
    welch = config["welch_segment_seconds"]
    edges = config["spectral_band_edges_hz"]
    modes = config["modal_bands_hz"]
    fractions = config["learning_curve_fractions"]
    if not 0 < welch <= window or config["max_centered_peak_g"] <= 0:
        raise ValueError("Set positive window, Welch segment, and quality threshold values.")
    if len(edges) < 2 or edges != sorted(set(edges)) or not 0 <= edges[0] < edges[-1] < 300:
        raise ValueError("Spectral edges must increase and lie below 300 Hz.")
    if not modes or any(not 0 < low < high < 300 for low, high in modes.values()):
        raise ValueError("Each modal band must be an increasing frequency range below 300 Hz.")
    if fractions != sorted(set(fractions)) or not fractions or not 0 < fractions[0] <= fractions[-1] == 1:
        raise ValueError("Learning-curve fractions must increase from a positive value to 1.")
    return config


def _analyze_recording(recording, acceleration, config, compute_features):
    fs = recording["sampling_frequency_hz"]
    length = round(config["window_seconds"] * fs)
    quality = []
    features = []
    for start, window in iter_windows(acceleration, fs, config["window_seconds"]):
        finite = np.isfinite(window).all()
        peak = float(np.abs(window - window.mean(axis=0)).max()) if finite else np.nan
        reason = ""
        if not finite:
            reason = "nonfinite_signal"
        elif peak > config["max_centered_peak_g"]:
            reason = "centered_peak_above_threshold"
        times = dict(zip(WINDOW_COLUMNS, [start, start / fs, (start + len(window)) / fs]))
        quality.append(
            {
                "state_id": recording["state_id"],
                **times,
                "n_samples": len(window),
                "centered_peak_g": peak,
                "accepted": not reason,
                "rejection_reason": reason,
            }
        )
        if compute_features and not reason:
            values = extract_window_features(
                window,
                fs,
                config["welch_segment_seconds"],
                config["spectral_band_edges_hz"],
                config["modal_bands_hz"],
            )
            features.append({**{key: recording[key] for key in RECORD_COLUMNS}, **times, **values})
    recording["candidate_windows"] = len(quality)
    recording["accepted_windows"] = sum(window["accepted"] for window in quality)
    recording["discarded_tail_samples"] = len(acceleration) % length
    if not recording["accepted_windows"]:
        raise ValueError(f"No acceptable windows in {recording['file']}.")
    return quality, features


def prepare_dataset(raw: Path, config: dict, data_dir: Path, feature_path: Path | None):
    metadata = []
    window_rows = []
    feature_rows = []
    with open_dataset(raw) as (names, read):
        labels = list_recordings(names)
        modal_csv, modal_info = read_modal_inventory(names, read, labels)
        for label in labels.to_dict(orient="records"):
            acceleration, audit = read_signal(read(label["file"]), label)
            recording = {**label, **audit}
            windows, features = _analyze_recording(recording, acceleration, config, feature_path is not None)
            metadata.append(recording)
            window_rows.extend(windows)
            feature_rows.extend(features)

    metadata = pd.DataFrame(metadata)
    if metadata["signal_sha256"].duplicated().any():
        duplicates = metadata.loc[metadata["signal_sha256"].duplicated(keep=False), "state_id"]
        raise ValueError(f"Identical signals across recording IDs: {', '.join(duplicates)}")
    digest = None
    if raw.is_file():
        with raw.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
    inventory = {
        "source_doi": "10.25835/dr0bu9oq",
        "archive_sha256": digest,
        "source_member_count": len(names),
        "raw_recordings": len(metadata),
        "reference_recordings": int(metadata["is_reference"].sum()),
        "unique_setups": int(metadata["setup_id"].nunique()),
        "sampling_frequencies_hz": sorted(metadata["sampling_frequency_hz"].unique().tolist()),
        "raw_mat_format": "MATLAB level 5",
        "raw_struct": "Dat",
        "raw_struct_fields": ["Fs", "Time", "Data", "ChannelNames", "ChannelUnits"],
        "canonical_sensor_positions_cm": SENSORS_CM,
        "accepted_windows": int(metadata["accepted_windows"].sum()),
        "rejected_windows": int((metadata["candidate_windows"] - metadata["accepted_windows"]).sum()),
        "modal_file": modal_info,
    }
    interim = data_dir / "interim"
    interim.mkdir(parents=True, exist_ok=True)
    metadata.to_csv(data_dir / "metadata.csv", index=False)
    pd.DataFrame(window_rows).to_csv(interim / "window_quality.csv", index=False)
    modal_csv.to_csv(interim / "modal_inventory.csv", index=False)
    (interim / "dataset_inventory.json").write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8")
    if feature_path is not None:
        frame = pd.DataFrame(feature_rows)
        feature_columns(frame)
        feature_path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(feature_path, index=False)
        print(f"Features: {len(frame)} windows, {len(feature_columns(frame))} predictors -> {feature_path}", flush=True)
    print(
        f"Dataset: {len(metadata)} recordings, {inventory['unique_setups']} setups, "
        f"{inventory['rejected_windows']} rejected windows.",
        flush=True,
    )
    return inventory
