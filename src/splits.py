"""Assign complete recordings to the two evaluation protocols."""

import numpy as np
import pandas as pd

from src.data_io import POSITIONS_CM, RECORD_COLUMNS
from src.prepare import WINDOW_COLUMNS


PARTITIONS = ("train", "validation", "test")
PROTOCOLS = ("known_range", "unseen_mass")


def recordings_from_features(frame):
    if frame.empty or frame[RECORD_COLUMNS + WINDOW_COLUMNS].isna().any().any():
        raise ValueError("Features need recording metadata and nonmissing window identifiers.")
    if frame.duplicated(["state_id", "window_start_sample"]).any():
        raise ValueError("Duplicate window identifiers within a recording.")
    recordings = frame[RECORD_COLUMNS].drop_duplicates().sort_values("state_id").reset_index(drop=True)
    if recordings["state_id"].duplicated().any():
        raise ValueError("Recording metadata disagree across windows.")
    if not set(recordings["is_reference"]) == {0, 1}:
        raise ValueError("Expected binary reference flags.")
    controls = recordings.loc[recordings["is_reference"] == 1]
    changed = recordings.loc[recordings["is_reference"] == 0]
    if (
        len(controls) != 3
        or sorted(controls["day"]) != [1, 2, 3]
        or (controls[["position_cm", "mass_g"]] != 0).any().any()
        or set(changed["position_cm"]) != set(POSITIONS_CM)
        or (changed["mass_g"] <= 0).any()
    ):
        raise ValueError("Unexpected reference records or changes in the feature metadata.")
    expected_setups = [
        f"{position:g}cm_{mass:g}g" for position, mass in zip(recordings["position_cm"], recordings["mass_g"])
    ]
    if expected_setups != recordings["setup_id"].tolist():
        raise ValueError("Setup IDs must agree with position and mass labels.")
    return recordings


def _full_coverage_masses(changed):
    masses = [
        mass for mass, group in changed.groupby("mass_g", sort=True)
        if set(group["position_cm"]) == set(POSITIONS_CM)
    ]
    if len(masses) < 3:
        raise ValueError("Three-fold evaluation needs at least three masses covering all five locations.")
    return masses


def _known_range_blocks(recordings, changed, complete_masses, rng):
    # Rotate the complete position × mass grid, giving each block every common
    # mass and position. Keep each sparse mass in distinct blocks when possible.
    grid = {
        (position, mass): (i + j) % 3
        for i, position in enumerate(rng.permutation(POSITIONS_CM))
        for j, mass in enumerate(sorted(complete_masses))
    }
    sparse_order = rng.permutation(3)
    for mass, group in changed.loc[~changed["mass_g"].isin(complete_masses)].groupby("mass_g", sort=True):
        for index, position in enumerate(rng.permutation(sorted(group["position_cm"].unique()))):
            grid[(position, mass)] = int(sparse_order[index % 3])

    reference_states = recordings.loc[recordings["is_reference"] == 1, "state_id"].to_numpy()
    reference_blocks = dict(zip(rng.permutation(reference_states), range(3)))
    return np.array(
        [
            reference_blocks[row.state_id] if row.is_reference else grid[(row.position_cm, row.mass_g)]
            for row in recordings.itertuples()
        ]
    )


def _validate_partition(assignment):
    if assignment["state_id"].duplicated().any() or set(assignment["partition"]) != set(PARTITIONS):
        raise ValueError("A recording must be assigned exactly once to a valid partition in each fold.")

    changed = assignment.loc[assignment["is_reference"] == 0]
    for partition in PARTITIONS:
        if assignment.loc[assignment["partition"] == partition, "is_reference"].sum() != 1:
            raise ValueError("Every partition needs one independent reference recording.")
        group = changed.loc[changed["partition"] == partition]
        if group.empty or (partition != "test" and set(group["position_cm"]) != set(POSITIONS_CM)):
            raise ValueError(f"Missing required localisation support in the {partition} partition.")
    if changed.groupby("setup_id")["partition"].nunique().max() != 1:
        raise ValueError("A changed setup crosses partitions.")

    train = changed.loc[changed["partition"] == "train"]
    validation = changed.loc[changed["partition"] == "validation"]
    test = changed.loc[changed["partition"] == "test"]
    if assignment["protocol"].iloc[0] == "known_range":
        if set(test["position_cm"]) != set(POSITIONS_CM) or not set(test["mass_g"]) <= set(train["mass_g"]):
            raise ValueError("Known-range test masses and locations must be seen during training.")
    elif (
        test["mass_g"].nunique() != 1
        or validation["mass_g"].nunique() != 1
        or changed.groupby("mass_g")["partition"].nunique().max() != 1
    ):
        raise ValueError("An unseen-mass test or validation mass overlaps another partition.")


def create_splits(recordings, seed):
    rng = np.random.default_rng(seed)
    changed = recordings.loc[recordings["is_reference"] == 0]
    complete_masses = _full_coverage_masses(changed)
    assignments = []
    blocks = _known_range_blocks(recordings, changed, complete_masses, rng)
    for test_block in range(3):
        test_masses = set(recordings.loc[(blocks == test_block) & (recordings["is_reference"] == 0), "mass_g"])
        for validation_block in ((test_block + 1) % 3, (test_block + 2) % 3):
            training = (blocks != test_block) & (blocks != validation_block)
            if test_masses <= set(recordings.loc[training, "mass_g"]):
                break
        else:
            raise ValueError("Could not retain all known-range test masses in training.")
        partition = np.where(blocks == test_block, "test", np.where(training, "train", "validation"))
        assignments.append(
            recordings.assign(
                protocol="known_range",
                fold=f"block_{test_block + 1}",
                partition=partition,
                held_out_mass_g=np.nan,
                validation_mass_g=np.nan,
            )
        )

    reference_days = recordings.loc[recordings["is_reference"] == 1, "day"].tolist()
    validation_order = rng.permutation(complete_masses).tolist()
    for index, mass in enumerate(sorted(changed["mass_g"].unique())):
        if mass in validation_order:
            validation_mass = validation_order[(validation_order.index(mass) + 1) % len(validation_order)]
        else:
            validation_mass = validation_order[index % len(validation_order)]

        # Match the negative control to the day with the most changed test
        # recordings. Break ties using the earlier day and reserve a different
        # reference for validation.
        test_days = changed.loc[changed["mass_g"] == mass, "day"].value_counts().to_dict()
        validation_days = changed.loc[changed["mass_g"] == validation_mass, "day"].value_counts().to_dict()
        test_day = min(reference_days, key=lambda day: (-test_days.get(day, 0), day))
        validation_day = min(
            (day for day in reference_days if day != test_day),
            key=lambda day: (-validation_days.get(day, 0), day),
        )
        reference = recordings["is_reference"] == 1
        test = (recordings["mass_g"] == mass) | (reference & (recordings["day"] == test_day))
        validation = (recordings["mass_g"] == validation_mass) | (reference & (recordings["day"] == validation_day))
        assignments.append(
            recordings.assign(
                protocol="unseen_mass",
                fold=f"mass_{mass:g}g",
                partition=np.select([test, validation], ["test", "validation"], default="train"),
                held_out_mass_g=mass,
                validation_mass_g=validation_mass,
            )
        )

    for assignment in assignments:
        _validate_partition(assignment)
    return pd.concat(assignments, ignore_index=True)


def inner_cv_blocks(assignment, seed):
    """Partition outer development data into two complementary inner folds."""
    development = assignment.loc[assignment["partition"] != "test"].copy()
    development["inner_validation_fold"] = development["partition"].map({"train": 1, "validation": 2})
    protocol = development["protocol"].iloc[0]
    changed = development.loc[development["is_reference"] == 0]
    if protocol == "unseen_mass":
        counts = changed.groupby("mass_g")["state_id"].size()
        rng = np.random.default_rng(seed)
        masses = sorted(rng.permutation(counts.index), key=lambda mass: -counts[mass])
        block_sizes = [0, 0]
        mass_blocks = {}
        for mass in masses:
            block = int(np.argmin(block_sizes))
            mass_blocks[mass] = block + 1
            block_sizes[block] += counts[mass]
        development.loc[changed.index, "inner_validation_fold"] = changed["mass_g"].map(mass_blocks)
    if set(development["inner_validation_fold"]) != {1, 2}:
        raise ValueError("Each outer development set must cover both inner folds.")
    for block, records in development.groupby("inner_validation_fold"):
        positions = records.loc[records["is_reference"] == 0, "position_cm"]
        if records["is_reference"].sum() != 1 or set(positions) != set(POSITIONS_CM):
            raise ValueError(f"Missing reference or position support in inner fold {block}.")
    changed = development.loc[development["is_reference"] == 0]
    grouping = "mass_g" if protocol == "unseen_mass" else "setup_id"
    if changed.groupby(grouping)["inner_validation_fold"].nunique().max() != 1:
        raise ValueError(f"{grouping} crosses inner folds.")
    return development
