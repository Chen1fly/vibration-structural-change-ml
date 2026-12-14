"""Write a compact report table from the saved results."""

from pathlib import Path

import pandas as pd

from src.evaluation import PROTOCOL_NAMES, TASK_NAMES
from src.figures import MODEL_NAMES


def write_summary(results: Path):
    metrics = pd.read_csv(results / "tables/model_metrics.csv")
    scores = metrics.loc[(metrics["partition"] == "test") & (metrics["level"] == "recording")]
    lines = [
        "# Held-out recording results",
        "",
        "Each model was tuned on validation macro-F1 before refitting on the training and validation recordings. "
        "The tables pool held-out recording votes across the folds in each protocol.",
        "",
    ]
    for (protocol, task), group in scores.groupby(["protocol", "task"], sort=False):
        view = group[["model", "accuracy", "precision_macro", "recall_macro", "f1_macro"]].copy()
        view["model"] = view["model"].map(MODEL_NAMES)
        view.columns = ["Model", "Accuracy", "Macro-precision", "Macro-recall", "Macro-F1"]
        count = group["n_predictions"].iloc[0]
        unique = group["n_recordings"].iloc[0]
        lines.extend(
            [
                f"## {TASK_NAMES[task]} / {PROTOCOL_NAMES[protocol]}",
                "",
                f"The test pool contains {count} predictions from {unique} distinct recordings.",
                "",
                view.to_markdown(index=False, floatfmt=".3f"),
                "",
            ]
        )
    lines.extend(
        [
            "## Reading the tables",
            "",
            "The three reference recordings can recur in different unseen-mass folds. "
            "The localisation metrics pool one prediction for each changed recording in either protocol. "
            "The 15 g and 20 g fold scores use the two observed locations, 40 cm and 60 cm.",
            "",
            "The split manifest gives every recording assignment. [Split manifest](tables/split_manifest.csv)",
            "",
        ]
    )
    (results / "PROJECT_SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
