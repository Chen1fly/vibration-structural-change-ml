"""Class-balanced model and preprocessing pipelines."""

from dataclasses import dataclass
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def _anova_scores(features, labels):
    varying = np.ptp(features, axis=0) > 0
    scores = np.full(features.shape[1], -np.inf)
    if varying.any():
        with np.errstate(divide="ignore", invalid="ignore"):
            values, _ = f_classif(features[:, varying], labels)
        scores[varying] = np.where(np.isnan(values), -np.inf, values)
    return scores


class RecordingANOVA(SelectKBest):
    """Screen features using one median per training recording."""

    def __init__(self, k):
        super().__init__(score_func=_anova_scores, k=k)

    def fit(self, X, y, *, recording_ids):
        groups = np.asarray(recording_ids)
        medians = pd.DataFrame(X).groupby(groups, sort=False).median()
        labels = pd.Series(np.asarray(y)).groupby(groups, sort=False).first()
        return super().fit(medians.to_numpy(), labels.loc[medians.index].to_numpy())


@dataclass(frozen=True)
class ModelSpec:
    name: str
    estimator: object
    scale: bool
    candidates: tuple[dict, ...]

    def pipeline(self, parameters, reduction=None):
        steps = [("impute", SimpleImputer(strategy="median", keep_empty_features=True))]
        if self.scale:
            steps.append(("scale", StandardScaler()))
        if reduction is not None:
            steps.append(("reduce", clone(reduction)))
        steps.append(("model", clone(self.estimator).set_params(**parameters)))
        return Pipeline(steps)


def model_specs(seed):
    return {
        "logistic": ModelSpec(
            "Logistic Regression",
            LogisticRegression(solver="lbfgs", max_iter=2000, random_state=seed),
            True,
            tuple({"C": c} for c in (0.1, 1.0, 10.0)),
        ),
        "svm": ModelSpec(
            "RBF SVM",
            SVC(kernel="rbf", gamma="scale", probability=False, random_state=seed),
            True,
            tuple({"C": c} for c in (0.5, 2.0, 8.0)),
        ),
        "random_forest": ModelSpec(
            "Random Forest",
            RandomForestClassifier(n_estimators=180, max_features="sqrt", n_jobs=1, random_state=seed),
            False,
            tuple({"max_depth": depth} for depth in (3, 6, None)),
        ),
        "gradient_boosting": ModelSpec(
            "Gradient Boosting",
            HistGradientBoostingClassifier(
                max_iter=120, learning_rate=0.08, min_samples_leaf=10,
                l2_regularization=0.1, early_stopping=False, random_state=seed,
            ),
            False,
            tuple({"max_leaf_nodes": leaves} for leaves in (7, 15, 31)),
        ),
        "mlp": ModelSpec(
            "MLP",
            MLPClassifier(
                solver="lbfgs", hidden_layer_sizes=(16,), max_iter=6000, max_fun=100000,
                early_stopping=False, random_state=seed,
            ),
            True,
            (
                {"hidden_layer_sizes": (16,), "alpha": 0.3},
                {"hidden_layer_sizes": (16,), "alpha": 1.0},
                {"hidden_layer_sizes": (32,), "alpha": 1.0},
            ),
        ),
    }


def fit_model(
    spec, parameters, data: pd.DataFrame, columns, *, reduction=None, balance_classes=True, scale_by_class=True,
):
    """Weight recordings equally within each label or across the training set."""
    windows_per_recording = data.groupby("state_id")["state_id"].transform("size")
    if balance_classes:
        recordings_per_class = data.drop_duplicates("state_id")["target"].value_counts()
        weights = 1.0 / (windows_per_recording * data["target"].map(recordings_per_class))
    else:
        weights = 1.0 / windows_per_recording
    weights = (weights / weights.mean()).to_numpy()
    fit_params = {"model__sample_weight": weights}
    if spec.scale:
        scaler_weights = weights if scale_by_class else (1.0 / windows_per_recording).to_numpy()
        fit_params["scale__sample_weight"] = scaler_weights
    if isinstance(reduction, RecordingANOVA):
        fit_params["reduce__recording_ids"] = data["state_id"].to_numpy()

    pipeline = spec.pipeline(parameters, reduction)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        pipeline.fit(data[columns], data["target"], **fit_params)
    convergence = []
    for item in caught:
        if issubclass(item.category, ConvergenceWarning):
            convergence.append(str(item.message))
        else:
            warnings.warn_explicit(item.message, item.category, item.filename, item.lineno)
    return pipeline, "\n".join(convergence)
