"""Figures for paired comparisons on held-out recordings."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluation import PROTOCOL_NAMES, TASK_NAMES
from src.figures import MODEL_NAMES, _save, _style
from src.techniques import ANOVA_COUNTS, FEATURE_MODELS, PCA_LEVELS


def _heatmap(axis, scores, row_labels, column_labels, annotations=None):
    values = scores.to_numpy()
    image = axis.imshow(values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    axis.set_xticks(range(len(column_labels)), column_labels)
    axis.set_yticks(range(len(row_labels)), row_labels)
    for (row, col), score in np.ndenumerate(values):
        if np.isfinite(score):
            label = f"{score:.3f}" if annotations is None else annotations[row][col]
            axis.text(col, row, label, ha="center", va="center",
                      color="white" if score > 0.57 else "#273746", fontsize=9)
    axis.tick_params(length=0)
    return image


def _feature_matrix(metrics, study, variants, title, directory, show_dimensions=False):
    width = max(8.5, 2.5 + 1.05 * len(variants))
    figure, axes = plt.subplots(2, 1, figsize=(width, 6.2), layout="constrained")
    rows = pd.MultiIndex.from_product([PROTOCOL_NAMES, FEATURE_MODELS], names=["protocol", "model"])
    row_labels = [f"{PROTOCOL_NAMES[protocol]}  /  {MODEL_NAMES[model]}" for protocol, model in rows]
    for axis, (task, title_task) in zip(axes, TASK_NAMES.items()):
        data = metrics.loc[(metrics["study"] == study) & (metrics["task"] == task)]
        scores = data.pivot(index=["protocol", "model"], columns="variant", values="f1_macro")
        scores = scores.reindex(index=rows, columns=list(variants))
        annotations = None
        if show_dimensions:
            dimensions = data.pivot(index=["protocol", "model"], columns="variant", values="mean_dimensions")
            dimensions = dimensions.reindex(index=rows, columns=list(variants)).to_numpy()
            annotations = [
                [f"{score:.3f}\n{count:.1f} dims." for score, count in zip(scores_row, counts_row)]
                for scores_row, counts_row in zip(scores.to_numpy(), dimensions)
            ]
        image = _heatmap(axis, scores, row_labels, list(variants.values()), annotations)
        axis.set_title(title_task)
    figure.colorbar(image, ax=axes, shrink=0.8, label="Recording macro-F1")
    figure.suptitle(title, fontsize=14, weight="bold")
    _save(figure, directory, study)


def _plot_tuning(metrics, directory):
    data = metrics.loc[metrics["study"] == "tuning"]
    figure, axes = plt.subplots(2, 2, figsize=(11, 6.3), sharex=True, layout="constrained")
    models = list(MODEL_NAMES)[::-1]
    names = {**MODEL_NAMES, "svm": "SVM (linear / RBF)"}
    index = np.arange(len(models))
    for row, (task, task_name) in enumerate(TASK_NAMES.items()):
        for column, (protocol, protocol_name) in enumerate(PROTOCOL_NAMES.items()):
            axis = axes[row, column]
            subset = data.loc[(data["task"] == task) & (data["protocol"] == protocol)]
            scores = subset.pivot(index="model", columns="variant", values="f1_macro").loc[models]
            axis.hlines(index, scores["fixed"], scores["tuned"], color="#98a4ad", linewidth=2.0)
            axis.scatter(scores["fixed"], index, label="Fixed settings", s=52, marker="o",
                         facecolor="white", edgecolor="#155d78", linewidth=1.6, zorder=3)
            axis.scatter(scores["tuned"], index, label="After tuning", s=24, marker="D",
                         color="#b5562d", zorder=4)
            axis.set_yticks(index, [names[model] for model in models])
            axis.set(xlim=(0, 1.04), title=f"{task_name}  /  {protocol_name}")
            if row == 1:
                axis.set_xlabel("Recording macro-F1")
            _style(axis, "x")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)
    figure.suptitle("Effect of grouped hyperparameter search", fontsize=14, weight="bold")
    _save(figure, directory, "tuning")


def _plot_class_weights(metrics, directory):
    selected = metrics.loc[(metrics["study"] == "class_weighting") & (metrics["task"] == "detection")]
    variants = ["recording_only", "class_balanced"]
    metric_columns = {
        "recall_reference": "Reference\nrecall",
        "recall_changed": "Changed\nrecall",
        "balanced_accuracy": "Balanced\naccuracy",
    }
    figure, axes = plt.subplots(2, 1, figsize=(10.0, 6.8), layout="constrained")
    for axis, (protocol, title) in zip(axes, PROTOCOL_NAMES.items()):
        data = selected.loc[selected["protocol"] == protocol].set_index(["model", "variant"])
        values = [data[column].unstack().loc[list(MODEL_NAMES), variants] for column in metric_columns]
        values = pd.concat(values, axis=1)
        labels = [f"{name}\n{weight}" for name in metric_columns.values() for weight in ("Record only", "Class balanced")]
        image = _heatmap(axis, values, list(MODEL_NAMES.values()), labels)
        axis.set_title(title)
    figure.colorbar(image, ax=axes, shrink=0.8, label="Score")
    figure.suptitle("Detection with and without class balancing", fontsize=14, weight="bold")
    _save(figure, directory, "class_weighting")


def plot_technique_studies(metrics, directory):
    _plot_tuning(metrics, directory)
    _plot_class_weights(metrics, directory)
    _feature_matrix(
        metrics, "features", {"time": "Time", "spectral": "Welch", "modal": "Modal",
                              "time_spectral": "Time + Welch", "combined": "All"},
        "Signal representation", directory,
    )
    _feature_matrix(
        metrics, "standardisation", {"original_scales": "Original scales", "standardised": "Standardised"},
        "Effect of standardisation", directory,
    )
    _feature_matrix(
        metrics, "pca", {"no_reduction": "All predictors", **{f"pca_{level}": f"PCA {level}%" for level in PCA_LEVELS},
                         "cv_selected": "CV choice"},
        "PCA variance thresholds and mean retained dimensions", directory, show_dimensions=True,
    )
    available = set(metrics.loc[metrics["study"] == "feature_selection", "variant"])
    _feature_matrix(
        metrics, "feature_selection",
        {"no_reduction": "All predictors",
         **{f"anova_{count}": f"Top {count}" for count in ANOVA_COUNTS if f"anova_{count}" in available},
         "cv_selected": "CV choice"},
        "ANOVA feature screening", directory,
    )
