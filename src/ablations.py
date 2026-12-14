"""Proposal experiments using the unchanged known-range recording partitions."""

from itertools import combinations
import math
import re

import numpy as np
import pandas as pd

from src.data_io import SENSORS_CM
from src.evaluation import TASK_LABELS, predict_windows, score_predictions, split_data, task_data, vote_recordings
from src.feature_engineering import feature_columns
from src.models import fit_model, model_specs


def _fixed_test(spec, parameters, train, test, columns, task):
    model, warning = fit_model(spec, parameters, train, columns)
    votes = vote_recordings(predict_windows(model, test, columns))
    return {**score_predictions(votes, task), "convergence_warning": warning}


def _ablation_settings(columns, specs):
    groups = {name: [c for c in columns if c.startswith(f"{name}_")] for name in ("time", "spectral", "modal")}
    logistic = "logistic"
    baseline = {"C": 1.0}
    for name, features in {**groups, "combined": columns}.items():
        yield "feature_set", name, logistic, baseline, features

    signal_features = [*groups["time"], *groups["spectral"]]
    dependencies = {name: set(re.findall(r"acc[1-4](?=_|$)", name)) for name in signal_features}
    yield "sensor_subset", "All sensors", logistic, baseline, signal_features
    for sensor, position in SENSORS_CM.items():
        only = [name for name, channels in dependencies.items() if channels == {sensor.lower()}]
        yield "sensor_subset", f"Only {position} cm", logistic, baseline, only
    for left, right in combinations(SENSORS_CM, 2):
        pair = {left.lower(), right.lower()}
        subset = [name for name, channels in dependencies.items() if channels <= pair]
        yield "sensor_subset", f"Only {SENSORS_CM[left]} + {SENSORS_CM[right]} cm", logistic, baseline, subset
    for sensor, position in SENSORS_CM.items():
        remaining = [name for name, channels in dependencies.items() if sensor.lower() not in channels]
        yield "sensor_subset", f"Without {position} cm", logistic, baseline, remaining

    for parameters in specs["logistic"].candidates:
        yield "model_complexity", f"C = {parameters['C']:g}", logistic, parameters, columns
    for parameters in specs["random_forest"].candidates:
        depth = parameters["max_depth"]
        setting = f"Depth {depth}" if depth is not None else "Unlimited depth"
        yield "model_complexity", setting, "random_forest", parameters, columns


def _learning_subsets(train, fractions, seed, fold_index, repeat):
    rng = np.random.default_rng(np.random.SeedSequence([seed, fold_index, repeat]))
    records = train[["state_id", "target"]].drop_duplicates()
    order = [rng.permutation(sorted(group["state_id"])) for _, group in records.groupby("target", sort=True)]
    for fraction in fractions:
        states = [state for names in order for state in names[:math.ceil(fraction * len(names))]]
        yield fraction, train.loc[train["state_id"].isin(states)]


def sensor_subset_means(ablations):
    subsets = ablations.loc[ablations["experiment"] == "sensor_subset"]
    keys = ["protocol", "task", "n_sensors", "setting"]
    return subsets.groupby(keys, as_index=False)["f1_macro"].mean()


def run_ablations(features, assignments, config, tables_dir):
    seed = config["random_state"]
    columns = feature_columns(features)
    specs = model_specs(seed)
    tasks = {task: task_data(features, task) for task in TASK_LABELS}
    known = assignments.loc[assignments["protocol"] == "known_range"]
    ablations = []
    learning = []
    for fold_index, (fold, assignment) in enumerate(known.groupby("fold", sort=False)):
        print(f"Running proposal ablations / {fold}", flush=True)
        for task, frame in tasks.items():
            train, _, test = split_data(frame, assignment)
            keys = {"fold": fold, "task": task, "protocol": "known_range"}
            for experiment, setting, model, params, subset in _ablation_settings(columns, specs):
                scores = _fixed_test(specs[model], params, train, test, subset, task)
                sensors = {sensor for name in subset for sensor in re.findall(r"acc[1-4](?=_|$)", name)}
                ablations.append(
                    {**keys, "experiment": experiment, "setting": setting, "model": model,
                     "n_predictors": len(subset), "n_train_recordings": train["state_id"].nunique(),
                     "n_sensors": len(sensors) if experiment == "sensor_subset" else None, **scores}
                )
            for repeat in range(3):
                for fraction, subset in _learning_subsets(
                    train, config["learning_curve_fractions"], seed, fold_index, repeat,
                ):
                    for model, params in (("logistic", {"C": 1.0}), ("random_forest", {"max_depth": 6})):
                        scores = _fixed_test(specs[model], params, subset, test, columns, task)
                        learning.append(
                            {**keys, "model": model, "repeat": repeat + 1, "train_fraction": fraction,
                             "n_train_recordings": subset["state_id"].nunique(),
                             "n_train_windows": len(subset), **scores}
                        )

    ablation_frame = pd.DataFrame(ablations)
    ablation_frame["n_sensors"] = ablation_frame["n_sensors"].astype("Int64")
    sensor_counts = sensor_subset_means(ablation_frame).groupby(["protocol", "task", "n_sensors"], as_index=False).agg(
        n_subsets=("setting", "size"), mean_f1_macro=("f1_macro", "mean"),
        min_subset_f1_macro=("f1_macro", "min"), max_subset_f1_macro=("f1_macro", "max"),
    )
    learning_frame = pd.DataFrame(learning)
    tables_dir.mkdir(parents=True, exist_ok=True)
    ablation_frame.to_csv(tables_dir / "ablation_results.csv", index=False)
    learning_frame.to_csv(tables_dir / "sample_size_results.csv", index=False)
    sensor_counts.to_csv(tables_dir / "sensor_count_results.csv", index=False)
    return ablation_frame, learning_frame
