"""Build test predictions, recording votes, and comparable classification scores."""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from src.data_io import POSITIONS_CM, RECORD_COLUMNS
from src.prepare import WINDOW_COLUMNS


TASK_LABELS = {"detection": (0, 1), "localisation": POSITIONS_CM}
TASK_NAMES = {"detection": "Change detection", "localisation": "Change localisation"}
PROTOCOL_NAMES = {"known_range": "Known mass range", "unseen_mass": "Unseen mass"}


def task_data(features, task):
    if task == "detection":
        return features.assign(target=1 - features["is_reference"])
    return features.loc[features["is_reference"] == 0].assign(target=lambda frame: frame["position_cm"])


def split_data(frame, assignment):
    partition = frame["state_id"].map(assignment.set_index("state_id")["partition"])
    if partition.isna().any():
        raise ValueError("Some windows have no recording-level split assignment.")
    return tuple(frame.loc[partition == role] for role in ("train", "validation", "test"))


def predict_windows(pipeline, data, columns):
    return data[RECORD_COLUMNS + WINDOW_COLUMNS].assign(
        y_true=data["target"].to_numpy(),
        y_pred=pipeline.predict(data[columns]),
    )


def vote_recordings(windows):
    # Sorting labels gives a deterministic tie-break towards the lowest class.
    votes = windows.groupby(["state_id", "y_pred"]).size().unstack(fill_value=0).sort_index(axis=1)
    records = windows.drop_duplicates("state_id").set_index("state_id")
    records = records[[*RECORD_COLUMNS[1:], "y_true"]].join(
        pd.DataFrame({"y_pred": votes.idxmax(axis=1).astype(int), "n_windows": votes.sum(axis=1)})
    )
    return records.reset_index()


def score_predictions(predictions, task):
    true, predicted = predictions["y_true"], predictions["y_pred"]
    present = set(true)
    supported = [label for label in TASK_LABELS[task] if label in present]
    precision, recall, f1, _ = precision_recall_fscore_support(
        true, predicted, labels=supported, average="macro", zero_division=0
    )
    scores = {
        "n_predictions": len(predictions),
        "n_recordings": predictions["state_id"].nunique(),
        "metric_labels": "|".join(map(str, supported)),
        "accuracy": accuracy_score(true, predicted),
        "balanced_accuracy": recall,
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1,
    }
    if task == "detection":
        precision, recall, f1, _ = precision_recall_fscore_support(
            true, predicted, labels=TASK_LABELS[task], zero_division=0,
        )
        scores.update(
            precision_changed=precision[1], recall_reference=recall[0], recall_changed=recall[1], f1_changed=f1[1],
        )
    return scores


def metric_tables(predictions, level):
    keys = ["protocol", "task", "model", "partition"]
    pooled = [
        {**dict(zip(keys, group)), "level": level, **score_predictions(frame, group[1])}
        for group, frame in predictions.groupby(keys, sort=False)
    ]
    fold_keys = [*keys, "fold", "held_out_mass_g"]
    by_fold = [
        {**dict(zip(fold_keys, group)), "level": level, **score_predictions(frame, group[1])}
        for group, frame in predictions.groupby(fold_keys, sort=False, dropna=False)
    ]
    return pd.DataFrame(pooled), pd.DataFrame(by_fold)


def confusion_table(predictions, level, additional_keys=()):
    rows = []
    test = predictions.loc[predictions["partition"] == "test"]
    keys = ["protocol", "task", "model", *additional_keys]
    for group, frame in test.groupby(keys, sort=False):
        task = group[1]
        labels = TASK_LABELS[task]
        matrix = confusion_matrix(frame["y_true"], frame["y_pred"], labels=labels)
        for i, true in enumerate(labels):
            for j, predicted in enumerate(labels):
                rows.append(
                    {
                        **dict(zip(keys, group)),
                        "level": level,
                        "true_label": true,
                        "predicted_label": predicted,
                        "count": matrix[i, j],
                    }
                )
    return pd.DataFrame(rows)


def mass_scores(fold_metrics, recording_predictions):
    scores = fold_metrics.loc[
        (fold_metrics["protocol"] == "unseen_mass")
        & (fold_metrics["partition"] == "test")
        & (fold_metrics["level"] == "recording")
    ].copy()
    changes = recording_predictions.loc[
        (recording_predictions["protocol"] == "unseen_mass")
        & (recording_predictions["partition"] == "test")
        & (recording_predictions["is_reference"] == 0)
    ]
    coverage = changes.groupby("held_out_mass_g")["position_cm"].nunique().rename("n_test_locations")
    return scores.merge(coverage, on="held_out_mass_g", validate="many_to_one")
