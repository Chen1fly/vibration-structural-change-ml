"""Unified entry point for the COM S 5730 experiments."""

import argparse
from hashlib import file_digest
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
from tempfile import gettempdir

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
os.environ.setdefault("MPLCONFIGDIR", str(Path(gettempdir()) / "coms5730-matplotlib"))

from threadpoolctl import threadpool_limits

from src.ablations import run_ablations
from src.experiments import read_features, run_experiments
from src.figures import plot_ablations, plot_confusions, plot_dataset, plot_mass_generalisation, plot_model_comparison
from src.prepare import load_config, prepare_dataset
from src.splits import create_splits, recordings_from_features
from src.summary import write_summary
from src.technique_figures import plot_technique_studies
from src.techniques import run_technique_studies


def _write_run_info(results, feature_path, config, inventory):
    with feature_path.open("rb") as stream:
        sha = file_digest(stream, "sha256").hexdigest()
    run_info = {
        "dataset_doi": "10.25835/dr0bu9oq",
        "archive_sha256": inventory["archive_sha256"] if inventory else None,
        "features_sha256": sha,
        "configuration": config,
        "python": platform.python_version(),
        "packages": {
            package: version(package) for package in (
                "numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "threadpoolctl", "joblib", "tabulate",
            )
        },
    }
    (results / "run_info.json").write_text(json.dumps(run_info, indent=2) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", nargs="?", default="all",
        choices=["all", "inventory", "features", "evaluate", "ablations", "techniques", "summary"],
    )
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--raw", type=Path, help="Official ZIP or extracted dataset directory.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--features", "--output", type=Path, help="Window feature CSV path.")
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args(argv)

    if args.stage == "summary":
        write_summary(args.results)
        return

    config = load_config(args.config)
    raw = args.raw
    if raw is None:
        raw_dir = args.data_dir / "raw"
        archive = raw_dir / "cantilever_beam.zip"
        raw = archive if archive.is_file() else raw_dir
    feature_path = args.features or args.data_dir / "processed" / "features.csv"
    tables_dir = args.results / "tables"
    figures_dir = args.results / "figures"

    with threadpool_limits(limits=1):
        inventory = None
        if args.stage in ("all", "inventory", "features"):
            output = None if args.stage == "inventory" else feature_path
            inventory = prepare_dataset(raw, config, args.data_dir, output)
        if args.stage in ("inventory", "features"):
            return

        features = read_features(feature_path)
        assignments = None
        if args.stage in ("all", "evaluate"):
            metrics, confusion, masses, assignments = run_experiments(features, config["random_state"], tables_dir)
            plot_model_comparison(metrics, figures_dir)
            plot_confusions(confusion, figures_dir)
            plot_mass_generalisation(masses, figures_dir)
            plot_dataset(recordings_from_features(features), figures_dir)
            write_summary(args.results)
        if args.stage in ("all", "ablations"):
            if assignments is None:
                assignments = create_splits(recordings_from_features(features), config["random_state"])
            ablations, learning = run_ablations(features, assignments, config, tables_dir)
            plot_ablations(ablations, learning, figures_dir)
        if args.stage in ("all", "evaluate"):
            _write_run_info(args.results, feature_path, config, inventory)
        if args.stage in ("all", "techniques"):
            if assignments is None:
                assignments = create_splits(recordings_from_features(features), config["random_state"])
            study_dir = args.results / "techniques"
            scores = run_technique_studies(features, assignments, config["random_state"], study_dir / "tables")
            plot_technique_studies(scores, study_dir / "figures")
            _write_run_info(study_dir, feature_path, config, inventory)
    print(f"Results saved under {args.results}", flush=True)


if __name__ == "__main__":
    main()
