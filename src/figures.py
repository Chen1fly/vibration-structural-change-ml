"""Publication-ready static plots from the exported experiment tables."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.ablations import sensor_subset_means
from src.evaluation import PROTOCOL_NAMES, TASK_LABELS, TASK_NAMES
from src.models import model_specs


MODEL_NAMES = {key: spec.name for key, spec in model_specs(0).items()}
MODEL_COLORS = ("#155d78", "#b5562d", "#498350", "#7355a0", "#996828")


def _save(figure, directory: Path, name):
    directory.mkdir(parents=True, exist_ok=True)
    figure.savefig(directory / f"{name}.png", dpi=220, facecolor="white")
    plt.close(figure)


def _style(axis, orientation="y"):
    axis.spines[["top", "right"]].set_visible(False)
    axis.set_axisbelow(True)
    axis.grid(axis=orientation, color="#e1e6ea", linewidth=0.8)


def plot_dataset(recordings, directory):
    changed = recordings.loc[recordings["is_reference"] == 0]
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), layout="constrained")
    for axis, dimension, title in zip(
        axes, ("position_cm", "day"), ("Mass and change location", "Mass and measurement day")
    ):
        counts = pd.crosstab(changed[dimension], changed["mass_g"]).sort_index(ascending=False)
        values = counts.to_numpy()
        axis.imshow(values, vmin=0, vmax=int(values.max()), cmap="Blues", aspect="auto")
        axis.set(xticks=range(len(counts.columns)), xticklabels=[f"{value:g}" for value in counts.columns],
                 yticks=range(len(counts.index)), yticklabels=counts.index, xlabel="Added mass (g)", title=title)
        axis.set_ylabel("Location (cm)" if dimension == "position_cm" else "Measurement day")
        for index, value in np.ndenumerate(values):
            axis.text(index[1], index[0], str(value), ha="center", va="center",
                      color="white" if value > values.max() * 0.55 else "#273746")
    figure.suptitle("Number of independent recordings with added mass", fontsize=14, weight="bold")
    _save(figure, directory, "recording_design")


def plot_model_comparison(metrics, directory):
    selected = metrics.loc[(metrics["partition"] == "test") & (metrics["level"] == "recording")]
    figure, axes = plt.subplots(2, 2, figsize=(12, 7.2), sharex=True, layout="constrained")
    for row, (task, task_name) in enumerate(TASK_NAMES.items()):
        for column, (protocol, protocol_name) in enumerate(PROTOCOL_NAMES.items()):
            axis = axes[row, column]
            data = selected.loc[(selected["task"] == task) & (selected["protocol"] == protocol)]
            data = data.set_index("model").loc[list(MODEL_NAMES)].iloc[::-1]
            index = np.arange(len(data))
            axis.barh(index - 0.17, data["accuracy"], height=0.29, label="Accuracy", color="#9cbfcd")
            axis.barh(index + 0.17, data["f1_macro"], height=0.29, label="Macro-F1", color="#155d78")
            axis.set_yticks(index, [MODEL_NAMES[model] for model in data.index])
            axis.set(xlim=(0, 1.03), title=f"{task_name}  /  {protocol_name}")
            if row == 1:
                axis.set_xlabel("Score")
            _style(axis, "x")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)
    figure.suptitle("Model comparison on held-out recordings", fontsize=15, weight="bold")
    _save(figure, directory, "model_comparison")


def plot_confusions(confusion, directory):
    data = confusion.loc[confusion["level"] == "recording"]
    for (task, protocol), group in data.groupby(["task", "protocol"], sort=False):
        labels = TASK_LABELS[task]
        axis_labels = ("Reference", "Changed") if task == "detection" else tuple(map(str, labels))
        figure, axes = plt.subplots(1, 5, figsize=(14.4, 3.8), sharey=True, layout="constrained")
        for axis, (model, model_name) in zip(axes, MODEL_NAMES.items()):
            selected = group.loc[group["model"] == model]
            counts = selected.pivot(index="true_label", columns="predicted_label", values="count")
            counts = counts.loc[list(labels), list(labels)].to_numpy()
            support = counts.sum(axis=1, keepdims=True)
            rates = np.divide(counts, support, out=np.zeros_like(counts, dtype=float), where=support > 0)
            image = axis.imshow(rates, cmap="Blues", vmin=0, vmax=1)
            axis.set_title(model_name, fontsize=11)
            axis.set_xticks(range(len(labels)), axis_labels, rotation=28 if task == "detection" else 0)
            axis.set_yticks(range(len(labels)), axis_labels)
            for index, value in np.ndenumerate(counts):
                axis.text(index[1], index[0], str(value), ha="center", va="center",
                          color="white" if rates[index] > 0.55 else "#273746", fontsize=9)
        axes[0].set_ylabel("True class")
        figure.supxlabel("Predicted class" if task == "detection" else "Predicted location (cm)", fontsize=10)
        figure.colorbar(image, ax=axes, shrink=0.63, label="Fraction of true class")
        figure.suptitle(
            f"{TASK_NAMES[task]}  /  {PROTOCOL_NAMES[protocol]}\nRecording counts",
            fontsize=14, weight="bold",
        )
        _save(figure, directory, f"confusion_{task}_{protocol}")


def plot_mass_generalisation(masses, directory):
    figure, axes = plt.subplots(1, 2, figsize=(12.3, 4.2), layout="constrained")
    for axis, (task, task_name) in zip(axes, TASK_NAMES.items()):
        data = masses.loc[masses["task"] == task]
        scores = data.pivot(index="model", columns="held_out_mass_g", values="f1_macro").loc[list(MODEL_NAMES)]
        partial = set(data.loc[data["n_test_locations"] < len(TASK_LABELS["localisation"]), "held_out_mass_g"])
        labels = [f"{mass:g}*" if task == "localisation" and mass in partial else f"{mass:g}" for mass in scores]
        image = axis.imshow(scores, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        axis.set_xticks(range(len(scores.columns)), labels)
        axis.set_yticks(range(len(scores.index)), MODEL_NAMES.values() if task == "detection" else [])
        axis.set(xlabel="Held-out mass (g)", title=task_name)
        for (i, j), score in np.ndenumerate(scores.to_numpy()):
            axis.text(j, i, f"{score:.2f}", ha="center", va="center",
                      color="white" if score > 0.55 else "#273746", fontsize=9)
    figure.colorbar(image, ax=axes, shrink=0.8, label="Recording macro-F1")
    figure.supxlabel("* Localisation at 15 g and 20 g covers two positions.", fontsize=9)
    figure.suptitle("Generalisation to unseen added masses", fontsize=14, weight="bold")
    _save(figure, directory, "mass_generalisation")


def plot_ablations(ablations, learning, directory):
    titles = {
        "feature_set": "Feature representation",
        "sensor_subset": "Sensor availability",
        "model_complexity": "Model complexity",
    }
    for experiment, title in titles.items():
        unique_settings = ablations.loc[ablations["experiment"] == experiment, "setting"].nunique()
        height = max(5.1, unique_settings * 0.34 + 1.25)
        figure, axes = plt.subplots(1, 2, figsize=(10.7, height), layout="constrained", sharex=True)
        for axis, (task, task_name) in zip(axes, TASK_NAMES.items()):
            data = ablations.loc[(ablations["task"] == task) & (ablations["experiment"] == experiment)]
            groups = list(data.groupby("setting", sort=False))[::-1]
            index = np.arange(len(groups))
            means = [group["f1_macro"].mean() for _, group in groups]
            axis.barh(index, means, color="#9cbfcd", height=0.64)
            for y, (_, group) in enumerate(groups):
                axis.scatter(group["f1_macro"], np.full(len(group), y), s=15, color="#155d78", alpha=0.7)
            axis.set_yticks(index, [setting for setting, _ in groups])
            axis.set(xlim=(0, 1.03), xlabel="Recording macro-F1", title=task_name)
            _style(axis, "x")
        figure.suptitle(f"{title}  /  Known mass range", fontsize=14, weight="bold")
        _save(figure, directory, f"ablation_{experiment}")

    figure, axes = plt.subplots(1, 2, figsize=(10.7, 4.4), layout="constrained")
    for axis, (task, task_name) in zip(axes, TASK_NAMES.items()):
        sample_counts = set()
        for index, (model, group) in enumerate(learning.loc[learning["task"] == task].groupby("model", sort=False)):
            curve = group.groupby("train_fraction")[["n_train_recordings", "f1_macro"]].mean()
            sample_counts.update(curve["n_train_recordings"])
            axis.plot(curve["n_train_recordings"], curve["f1_macro"], color=MODEL_COLORS[index],
                      label=MODEL_NAMES[model], marker="o")
        ticks = sorted(sample_counts)
        axis.set_xticks(ticks, [f"{count:g}" for count in ticks])
        axis.set(xlabel="Mean number of training recordings", ylabel="Mean recording macro-F1",
                 ylim=(-0.02, 1.04), title=task_name)
        _style(axis)
    axes[0].legend(loc="best", frameon=False, fontsize=9)
    figure.suptitle("Training sample size  /  Known mass range", fontsize=14, weight="bold")
    _save(figure, directory, "learning_curve")

    subsets = sensor_subset_means(ablations)
    figure, axes = plt.subplots(1, 2, figsize=(10.7, 4.0), layout="constrained", sharey=True)
    for axis, (task, task_name) in zip(axes, TASK_NAMES.items()):
        data = subsets.loc[subsets["task"] == task]
        counts = data.groupby("n_sensors")["f1_macro"].agg(["size", "mean"])
        axis.scatter(data["n_sensors"], data["f1_macro"], color="#a9c4cf", s=28, label="Subset mean")
        axis.plot(counts.index, counts["mean"], color="#155d78", marker="s", label="Mean across subsets")
        axis.set_xticks(counts.index, [
            f"{count}\n({size} {'subset' if size == 1 else 'subsets'})" for count, size in counts["size"].items()
        ])
        axis.set(xlabel="Number of sensors", ylabel="Mean recording macro-F1", ylim=(0, 1.03), title=task_name)
        _style(axis)
    axes[0].legend(loc="best", frameon=False, fontsize=9)
    figure.suptitle("Sensor count  /  Known mass range", fontsize=14, weight="bold")
    _save(figure, directory, "sensor_count")
