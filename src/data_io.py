"""Read and audit the published Hannover cantilever-beam release."""

from collections.abc import Callable
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
from pathlib import Path, PurePosixPath
import re
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.io import loadmat


SENSORS_CM = {"Acc1": 50, "Acc2": 72, "Acc3": 94, "Acc4": 116}
POSITIONS_CM = (40, 60, 80, 100, 120)
RECORD_COLUMNS = ["state_id", "setup_id", "day", "position_cm", "mass_g", "is_reference"]
RAW_NAME = re.compile(
    r"(?P<position>\d+)cm_(?P<mass>\d+(?:[,.]\d+)?)g?_Day(?P<day>\d+)"
    r"_(?P<nominal_fs>\d+)Hz\.mat",
    flags=re.ASCII | re.IGNORECASE,
)
MODAL_FIELDS = ["mfFreqAna", "mfFreqAnaStds", "mfFreqRef", "mfFreqRefStds"]


@contextmanager
def open_dataset(path: Path):
    """Yield member names and a byte reader for a ZIP or its extracted tree."""
    if path.is_dir():
        names = sorted(file.relative_to(path).as_posix() for file in path.rglob("*") if file.is_file())
        yield names, lambda name: (path / name).read_bytes()
    elif path.is_file():
        with ZipFile(path) as archive:
            names = sorted(entry.filename for entry in archive.infolist() if not entry.is_dir())
            if len(names) != len(set(names)):
                raise ValueError("The ZIP contains duplicate member names.")
            yield names, archive.read
    else:
        raise FileNotFoundError(
            f"Dataset not found at {path}. Open the official repository linked in README.md "
            "and place cantilever_beam.zip under data/raw/ or pass --raw."
        )


def parse_recording_name(member: str) -> dict:
    name = PurePosixPath(member).name
    match = RAW_NAME.fullmatch(name)
    if match is None:
        raise ValueError(f"Unrecognized raw measurement filename: {member}")
    position = int(match["position"])
    mass = float(match["mass"].replace(",", "."))
    day = int(match["day"])
    is_reference = position == 0 and mass == 0
    if day not in (1, 2, 3) or (not is_reference and (position not in POSITIONS_CM or mass <= 0)):
        raise ValueError(f"Invalid recording label: {member}")
    return {
        "file": member,
        "state_id": PurePosixPath(name).stem,
        "setup_id": f"{position}cm_{mass:g}g",
        "day": day,
        "position_cm": position,
        "mass_g": mass,
        "is_reference": int(is_reference),
        "nominal_fs_hz": int(match["nominal_fs"]),
    }


def read_signal(data: bytes, meta: dict) -> tuple[np.ndarray, dict]:
    """Load the documented Dat struct and order columns by sensor name."""
    dat = loadmat(BytesIO(data), simplify_cells=True, variable_names=["Dat"]).get("Dat")
    required = {"Fs", "Time", "Data", "ChannelNames", "ChannelUnits"}
    if not isinstance(dat, dict) or required - dat.keys():
        raise ValueError(f"Expected Dat fields {sorted(required)} in {meta['file']}")

    names = list(np.asarray(dat["ChannelNames"], dtype=str).ravel())
    units = list(np.asarray(dat["ChannelUnits"], dtype=str).ravel())
    values = np.asarray(dat["Data"])
    fs = float(dat["Fs"])
    if len(names) != len(SENSORS_CM) or set(names) != set(SENSORS_CM) or units != ["g"] * len(names):
        raise ValueError(f"Unexpected channel names or units in {meta['file']}: {names}, {units}")
    if (
        values.ndim != 2
        or values.shape[1] != len(names)
        or not np.issubdtype(values.dtype, np.number)
        or not np.isrealobj(values)
        or len(values) == 0
    ):
        raise ValueError(f"Invalid Dat.Data in {meta['file']}: {values.shape}, {values.dtype}")
    if not np.isclose(fs, meta["nominal_fs_hz"], rtol=0, atol=1e-3) or meta["nominal_fs_hz"] != 600:
        raise ValueError(f"Unexpected Dat.Fs in {meta['file']}: {fs}")

    time = np.asarray(dat["Time"])
    time_type = str(time.dtype)
    if time.dtype.names and "s2" in time.dtype.names and time.size == 1:
        tag = time["s2"].item()
        if isinstance(tag, bytes):
            time_type = f"MATLAB {tag.decode('ascii')}"

    acceleration = np.asarray(values[:, [names.index(sensor) for sensor in SENSORS_CM]], dtype=float)
    audit = {
        "sampling_frequency_hz": fs,
        "n_samples": len(values),
        "duration_s": len(values) / fs,
        "data_dtype": str(values.dtype),
        "raw_channel_order": "|".join(names),
        "channel_unit": "g",
        "time_type": time_type,
        "nonfinite_values": int(values.size - np.isfinite(values).sum()),
        "signal_sha256": sha256(acceleration.tobytes()).hexdigest(),
    }
    return acceleration, audit


def read_modal_inventory(names: list[str], read: Callable[[str], bytes], labels: pd.DataFrame):
    """Audit the official modal table and corroborate setup labels."""
    members = [name for name in names if PurePosixPath(name).name == "LiveBeamModalData.mat"]
    if len(members) != 1:
        raise ValueError("Expected one official LiveBeamModalData.mat file.")

    fields = ["mfMassCase", *MODAL_FIELDS]
    modal = loadmat(BytesIO(read(members[0])), simplify_cells=True, variable_names=fields)
    cases = modal["mfMassCase"]
    if cases.ndim != 2 or cases.shape[1] != 2 or not np.isfinite(cases).all():
        raise ValueError("Expected two finite columns in mfMassCase.")
    for field in MODAL_FIELDS:
        if modal[field].shape != (len(cases), 3) or not np.isfinite(modal[field]).all():
            raise ValueError(f"Unexpected dimensions or values in {field}.")

    pairs = np.unique(cases, axis=0)
    filename_labels = set(labels[["position_cm", "mass_g"]].itertuples(index=False, name=None))
    if filename_labels != set(map(tuple, pairs)):
        raise ValueError("Raw filename labels and mfMassCase describe different setups.")

    records = []
    for position, mass in pairs:
        matches = (cases[:, 0] == position) & (cases[:, 1] == mass)
        ana = np.column_stack([modal["mfFreqAna"][matches], modal["mfFreqAnaStds"][matches]])
        ref = np.column_stack([modal["mfFreqRef"][matches], modal["mfFreqRefStds"][matches]])
        records.append(
            {
                "position_cm": int(position),
                "mass_g": mass,
                "modal_rows": int(matches.sum()),
                "distinct_analysis_vectors": len(np.unique(ana, axis=0)),
                "distinct_reference_vectors": len(np.unique(ref, axis=0)),
            }
        )
    inventory = {
        "file": members[0],
        "mat_variables": {name: list(modal[name].shape) for name in fields},
        "identification_window_seconds": 30,
        "mode_numbers": [2, 3, 4],
    }
    return pd.DataFrame(records), inventory


def list_recordings(names: list[str]) -> pd.DataFrame:
    members = [
        name for name in names
        if PurePosixPath(name).parent.name == "RawData_DatFormat"
        and PurePosixPath(name).suffix.lower() == ".mat"
    ]
    if not members:
        raise ValueError("No .MAT measurement files found in RawData_DatFormat.")
    labels = pd.DataFrame(map(parse_recording_name, members))
    if labels["state_id"].duplicated().any() or labels.duplicated(["setup_id", "day"]).any():
        raise ValueError("Each state_id and setup/day combination must identify one recording.")
    reference = labels.loc[labels["is_reference"] == 1]
    if sorted(reference["day"]) != [1, 2, 3]:
        raise ValueError("Expected one reference recording for each of days 1, 2, and 3.")
    return labels.sort_values(["day", "position_cm", "mass_g"]).reset_index(drop=True)
