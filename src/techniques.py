"""Paired technique comparisons with recording-level inner grid search."""

from dataclasses import dataclass, replace
import json

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import ParameterGrid

from src.data_io import RECORD_COLUMNS
from src.evaluation import TASK_LABELS, confusion_table, predict_windows, score_predictions, split_data, task_data, vote_recordings
from src.feature_engineering import feature_columns
from src.models import RecordingANOVA, fit_model, model_specs
from src.splits import inner_cv_blocks


BASE_PARAMETERS = {
    "logistic": {"C": 1.0},
    "svm": {"C": 1.0, "kernel": "rbf", "gamma": "scale"},
    "random_forest": {"n_estimators": 180, "max_depth": None, "min_samples_leaf": 1},
    "gradient_boosting": {"learning_rate": 0.08, "max_iter": 120, "max_depth": None, "max_leaf_nodes": 15},
    "mlp": {"hidden_layer_sizes": (16,), "alpha": 1.0},
}
PARAMETER_GRIDS = {
    "logistic": {"C": [0.01, 0.1, 1.0, 10.0, 100.0]},
    "svm": [
        {"kernel": ["rbf"], "C": [0.5, 2.0, 8.0], "gamma": ["scale", 0.01, 0.05]},
        {"kernel": ["linear"], "C": [0.1, 1.0, 10.0], "gamma": ["scale"]},
    ],
    "random_forest": {"n_estimators": [120, 240], "max_depth": [4, None], "min_samples_leaf": [1, 4]},
    "gradient_boosting": {
        "learning_rate": [0.05, 0.10], "max_iter": [80, 160], "max_depth": [3, None], "max_leaf_nodes": [15],
    },
    "mlp": {"hidden_layer_sizes": [(16,), (32,)], "alpha": [0.3, 1.0, 3.0]},
}
FEATURE_MODELS = ("logistic", "svm")
PCA_LEVELS = (90, 95, 99)
ANOVA_COUNTS = (5, 10, 20, 30, 50, 100)
CONTROLS = {
    "tuning": "fixed",
    "features": "time",
    "standardisation": "original_scales",
    "pca": "no_reduction",
    "feature_selection": "no_reduction",
    "class_weighting": "recording_only",
    "prevalence": "all_changed",
}
SCORE_KEYS = ["protocol", "task", "model", "study", "variant"]


@dataclass(frozen=True)
class Setting:
    parameters: dict
    columns: tuple[str, ...]
    scale: bool
    balance_classes: bool = True
    reduction: PCA | RecordingANOVA | None = None


@dataclass
class RecordingEvaluation:
    predictions: pd.DataFrame
    dimensions: int
    warning: str
    selected_features: dict[str, float]


def _fit_predict(spec, setting, train, test):
    columns = list(setting.columns)
    pipeline, warning = fit_model(
        replace(spec, scale=setting.scale), setting.parameters, train, columns, reduction=setting.reduction,
        balance_classes=setting.balance_classes, scale_by_class=False,
    )
    votes = vote_recordings(predict_windows(pipeline, test, columns))
    reduction = pipeline.named_steps.get("reduce")
    selected_features = {}
    dimensions = len(columns)
    if isinstance(reduction, PCA):
        dimensions = int(reduction.n_components_)
    elif isinstance(reduction, RecordingANOVA):
        selected_features = {
            columns[index]: float(reduction.scores_[index]) for index in reduction.get_support(indices=True)
        }
        dimensions = len(selected_features)
    return RecordingEvaluation(votes, dimensions, warning, selected_features)


def _grid_search(spec, candidates, folds, keys, study, trial_rows, baseline_trial=None):
    trials = []
    for index, (name, setting) in enumerate(candidates):
        if index == 0 and baseline_trial is not None:
            trials.append({**baseline_trial, "study": study, "candidate": name})
            continue
        evaluations = [_fit_predict(spec, setting, train, validation) for train, validation in folds]
        task = keys["task"]
        votes = pd.concat([evaluation.predictions for evaluation in evaluations], ignore_index=True)
        scores = score_predictions(votes, task)
        trials.append(
            {
                **keys,
                "study": study,
                "candidate": name,
                "parameters": json.dumps(setting.parameters, sort_keys=True),
                "cv_f1_macro": scores["f1_macro"],
                "cv_balanced_accuracy": scores["balanced_accuracy"],
                "inner_1_f1_macro": score_predictions(evaluations[0].predictions, task)["f1_macro"],
                "inner_2_f1_macro": score_predictions(evaluations[1].predictions, task)["f1_macro"],
                "inner_1_dimensions": evaluations[0].dimensions,
                "inner_2_dimensions": evaluations[1].dimensions,
                "n_cv_recordings": scores["n_recordings"],
                "n_fit_warnings": sum(bool(evaluation.warning) for evaluation in evaluations),
                "convergence_warning": "\n".join(evaluation.warning for evaluation in evaluations if evaluation.warning),
            }
        )
    selected = max(range(len(trials)), key=lambda index: trials[index]["cv_f1_macro"])
    trial_rows.extend({**trial, "selected": index == selected} for index, trial in enumerate(trials))
    return selected, trials


def _store_result(tables, keys, study, variant, setting, evaluation, chosen_variant="", cv_f1=np.nan):
    identifiers = {**keys, "study": study, "variant": variant}
    scores = score_predictions(evaluation.predictions, keys["task"])
    tables["recording_predictions"].append(evaluation.predictions.assign(**identifiers, partition="test"))
    tables["fold_metrics"].append(
        {
            **identifiers,
            "chosen_variant": chosen_variant,
            "cv_f1_macro": cv_f1,
            "parameters": json.dumps(setting.parameters, sort_keys=True) if setting is not None else "{}",
            "n_input_features": len(setting.columns) if setting is not None else 0,
            "n_dimensions": evaluation.dimensions,
            "convergence_warning": evaluation.warning,
            **scores,
        }
    )
    for feature, score in evaluation.selected_features.items():
        tables["selected_features"].append({**identifiers, "feature": feature, "anova_f_score": score})


def _model_comparisons(spec, model, columns, groups, development, folds, test, keys, tables):
    baseline = Setting(BASE_PARAMETERS[model], tuple(columns), spec.scale)
    fixed = _fit_predict(spec, baseline, development, test)

    def add(study, variant, setting, fitted=None, chosen_variant="", cv_f1=np.nan):
        evaluation = fitted if fitted is not None else _fit_predict(spec, setting, development, test)
        _store_result(tables, keys, study, variant, setting, evaluation, chosen_variant, cv_f1)
        return evaluation

    alternatives = [parameters for parameters in ParameterGrid(PARAMETER_GRIDS[model]) if parameters != baseline.parameters]
    tuning = [("fixed", baseline)] + [
        (f"candidate_{index}", replace(baseline, parameters=parameters))
        for index, parameters in enumerate(alternatives, 1)
    ]
    selected, trials = _grid_search(spec, tuning, folds, keys, "tuning", tables["cv_trials"])
    name, tuned = tuning[selected]
    add("tuning", "fixed", baseline, fixed, cv_f1=trials[0]["cv_f1_macro"])
    add("tuning", "tuned", tuned, fixed if selected == 0 else None, name, trials[selected]["cv_f1_macro"])

    add("class_weighting", "recording_only", replace(baseline, balance_classes=False))
    add("class_weighting", "class_balanced", baseline, fixed)
    if model not in FEATURE_MODELS:
        return

    for name, subset in groups.items():
        setting = replace(baseline, columns=subset)
        add("features", name, setting, fixed if name == "combined" else None)

    scaling = baseline
    if model == "logistic":
        # Use the same Hessian-based solver in both arms for the ill-conditioned original scales.
        scaling = replace(
            baseline, parameters={**baseline.parameters, "solver": "newton-cholesky", "max_iter": 250, "tol": 1e-6},
        )
    add("standardisation", "original_scales", replace(scaling, scale=False))
    add("standardisation", "standardised", scaling, fixed if scaling is baseline else None)

    pca = [
        (f"pca_{level}", replace(baseline, reduction=PCA(n_components=level / 100, svd_solver="full")))
        for level in PCA_LEVELS
    ]
    screening = [
        (f"anova_{count}", replace(baseline, reduction=RecordingANOVA(k=count)))
        for count in ANOVA_COUNTS if count < len(columns)
    ]
    for study, variants in (("pca", pca), ("feature_selection", screening)):
        candidates = [("no_reduction", baseline), *variants]
        selected, cv = _grid_search(spec, candidates, folds, keys, study, tables["cv_trials"], trials[0])
        evaluations = [
            add(study, name, setting, fixed if index == 0 else None, cv_f1=cv[index]["cv_f1_macro"])
            for index, (name, setting) in enumerate(candidates)
        ]
        name, setting = candidates[selected]
        add(study, "cv_selected", setting, evaluations[selected], name, cv[selected]["cv_f1_macro"])


def _all_changed(test):
    reference = test.drop_duplicates("state_id")[RECORD_COLUMNS + ["target"]].rename(columns={"target": "y_true"})
    votes = reference.assign(y_pred=1).merge(
        test.groupby("state_id").size().rename("n_windows"), on="state_id", validate="one_to_one",
    )
    return RecordingEvaluation(votes, 0, "", {})


def _pooled_metrics(predictions, fold_metrics):
    pooled = pd.DataFrame(
        [
            {**dict(zip(SCORE_KEYS, keys)), **score_predictions(group, keys[1])}
            for keys, group in predictions.groupby(SCORE_KEYS, sort=False)
        ]
    )
    sizes = fold_metrics.groupby(SCORE_KEYS, sort=False)["n_dimensions"].agg(
        mean_dimensions="mean", min_dimensions="min", max_dimensions="max", n_outer_folds="size",
    )
    pooled = pooled.merge(sizes, on=SCORE_KEYS, validate="one_to_one")
    pooled["control"] = pooled["study"].map(CONTROLS)
    deltas = ["f1_macro", "balanced_accuracy", "accuracy", "recall_reference", "recall_changed"]
    keys = SCORE_KEYS[:-1]
    controls = pooled.loc[pooled["variant"] == pooled["control"], [*keys, *deltas]]
    pooled = pooled.merge(controls.rename(columns={name: f"control_{name}" for name in deltas}),
                          on=keys, validate="many_to_one")
    for name in deltas:
        pooled[f"delta_{name}"] = pooled[name] - pooled.pop(f"control_{name}")
    return pooled


def _feature_stability(selected_features, fold_metrics):
    keys = ["protocol", "task", "model", "variant"]
    folds = fold_metrics.loc[fold_metrics["study"] == "feature_selection"].groupby(keys).size()
    counts = selected_features.groupby([*keys, "feature"]).size().rename("n_folds_selected").reset_index()
    counts = counts.merge(folds.rename("n_outer_folds"), on=keys, validate="many_to_one")
    counts["selection_rate"] = counts["n_folds_selected"] / counts["n_outer_folds"]
    return counts.sort_values([*keys, "n_folds_selected", "feature"], ascending=[True] * len(keys) + [False, True])


def run_technique_studies(features, assignments, seed, tables_dir):
    columns = feature_columns(features)
    groups = {name: tuple(column for column in columns if column.startswith(f"{name}_"))
              for name in ("time", "spectral", "modal")}
    groups["time_spectral"] = groups["time"] + groups["spectral"]
    groups["combined"] = tuple(columns)
    specs = model_specs(seed)
    tasks = {task: task_data(features, task) for task in TASK_LABELS}
    tables = {"recording_predictions": [], "fold_metrics": [], "cv_trials": [], "selected_features": []}
    manifests = []
    for index, ((protocol, fold), assignment) in enumerate(assignments.groupby(["protocol", "fold"], sort=False)):
        print(f"Technique comparisons for {protocol} / {fold}", flush=True)
        manifest = inner_cv_blocks(assignment, np.random.SeedSequence([seed, index]))
        blocks = manifest.set_index("state_id")["inner_validation_fold"]
        manifests.append(assignment.merge(blocks, how="left", on="state_id", validate="one_to_one"))
        for task, frame in tasks.items():
            train, validation, test = split_data(frame, assignment)
            development = pd.concat([train, validation], ignore_index=True)
            inner = development["state_id"].map(blocks)
            folds = [
                (development.loc[inner != block], development.loc[inner == block]) for block in (1, 2)
            ]
            keys = {"protocol": protocol, "fold": fold, "task": task,
                    "held_out_mass_g": assignment["held_out_mass_g"].iloc[0]}
            if task == "detection":
                _store_result(tables, {**keys, "model": "always_changed"}, "prevalence", "all_changed",
                              None, _all_changed(test))
            for model, spec in specs.items():
                _model_comparisons(spec, model, columns, groups, development, folds, test,
                                   {**keys, "model": model}, tables)

    predictions = pd.concat(tables["recording_predictions"], ignore_index=True)
    fold_metrics = pd.DataFrame(tables["fold_metrics"])
    metrics = _pooled_metrics(predictions, fold_metrics)
    selections = pd.DataFrame(tables["selected_features"])
    outputs = {
        "metrics": metrics,
        "fold_metrics": fold_metrics,
        "inner_cv_manifest": pd.concat(manifests, ignore_index=True),
        "cv_trials": pd.DataFrame(tables["cv_trials"]),
        "selected_features": selections,
        "feature_stability": _feature_stability(selections, fold_metrics),
        "confusion_matrices": confusion_table(predictions, "recording", additional_keys=("study", "variant")),
        "recording_predictions": predictions,
    }
    tables_dir.mkdir(parents=True, exist_ok=True)
    for name, table in outputs.items():
        table.to_csv(tables_dir / f"{name}.csv", index=False)
    return metrics
