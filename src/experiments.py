"""Select and evaluate all five model families on the same frozen splits."""

import json

import numpy as np
import pandas as pd

from src.evaluation import (
    TASK_LABELS,
    confusion_table,
    mass_scores,
    metric_tables,
    predict_windows,
    score_predictions,
    split_data,
    task_data,
    vote_recordings,
)
from src.feature_engineering import feature_columns
from src.models import fit_model, model_specs
from src.splits import create_splits, recordings_from_features


def read_features(path):
    frame = pd.read_csv(path)
    predictors = feature_columns(frame)
    if np.isinf(frame[predictors].to_numpy()).any():
        raise ValueError("Feature data contain infinite predictors.")
    return frame


def _compare_models(features, assignments, specs):
    columns = feature_columns(features)
    windows = []
    votes = []
    trials = []
    selections = []
    tasks = {task: task_data(features, task) for task in TASK_LABELS}
    for (protocol, fold), assignment in assignments.groupby(["protocol", "fold"], sort=False):
        print(f"Evaluating {protocol} / {fold}", flush=True)
        held_out_mass = assignment["held_out_mass_g"].iloc[0]
        for task, frame in tasks.items():
            train, validation, test = split_data(frame, assignment)
            refit = pd.concat([train, validation], ignore_index=True)
            for model, spec in specs.items():
                keys = {"protocol": protocol, "fold": fold, "held_out_mass_g": held_out_mass,
                        "task": task, "model": model}
                best_score = -1.0
                candidate_rows = []
                for index, parameters in enumerate(spec.candidates):
                    pipeline, warning = fit_model(spec, parameters, train, columns)
                    validation_windows = predict_windows(pipeline, validation, columns)
                    validation_votes = vote_recordings(validation_windows)
                    scores = score_predictions(validation_votes, task)
                    if scores["f1_macro"] > best_score:
                        best_score = scores["f1_macro"]
                        selected = index
                        best_validation = (validation_windows, validation_votes)
                    candidate_rows.append(
                        {**keys, "candidate": index + 1, "parameters": json.dumps(parameters, sort_keys=True),
                         "convergence_warning": warning, **scores}
                    )

                for index, row in enumerate(candidate_rows):
                    trials.append({**row, "selected": index == selected})
                pipeline, warning = fit_model(spec, spec.candidates[selected], refit, columns)
                test_windows = predict_windows(pipeline, test, columns)
                test_votes = vote_recordings(test_windows)
                for partition, (window_predictions, record_predictions) in (
                    ("validation", best_validation), ("test", (test_windows, test_votes)),
                ):
                    windows.append(window_predictions.assign(**keys, partition=partition))
                    votes.append(record_predictions.assign(**keys, partition=partition))
                selections.append(
                    {**keys, "parameters": candidate_rows[selected]["parameters"], "validation_f1_macro": best_score,
                     "n_train_recordings": train["state_id"].nunique(),
                     "n_validation_recordings": validation["state_id"].nunique(),
                     "n_test_recordings": test["state_id"].nunique(), "refit_convergence_warning": warning}
                )
    return tuple(pd.DataFrame(rows) for rows in (trials, selections)), pd.concat(windows), pd.concat(votes)


def run_experiments(features, seed, tables_dir):
    assignments = create_splits(recordings_from_features(features), seed)
    (trials, selections), windows, votes = _compare_models(features, assignments, model_specs(seed))
    record_pooled, record_folds = metric_tables(votes, "recording")
    window_pooled, window_folds = metric_tables(windows, "window")
    metrics = pd.concat([record_pooled, window_pooled], ignore_index=True)
    fold_metrics = pd.concat([record_folds, window_folds], ignore_index=True)
    confusion = pd.concat(
        [confusion_table(votes, "recording"), confusion_table(windows, "window")], ignore_index=True,
    )
    masses = mass_scores(fold_metrics, votes)
    tables = {
        "split_manifest": assignments,
        "model_metrics": metrics,
        "fold_metrics": fold_metrics,
        "model_selection": selections,
        "validation_grid": trials,
        "window_predictions": windows,
        "recording_predictions": votes,
        "confusion_matrices": confusion,
        "leave_one_mass_out": masses,
    }
    tables_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(tables_dir / f"{name}.csv", index=False)
    return metrics, confusion, masses, assignments
