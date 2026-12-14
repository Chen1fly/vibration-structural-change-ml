"""Compute signal and frequency-domain decomposition features within each window."""

from itertools import combinations

import numpy as np
from scipy import signal, stats

from src.data_io import SENSORS_CM


def iter_windows(acceleration, fs, window_seconds=30.0, overlap=0.0):
    size = round(fs * window_seconds)
    if size < 4 or not 0 <= overlap < 1:
        raise ValueError("A window must have at least four samples and overlap in [0, 1).")
    hop = max(1, round(size * (1 - overlap)))
    for start in range(0, len(acceleration) - size + 1, hop):
        yield start, acceleration[start : start + size]


def _peak_frequency(frequencies, power, index):
    """Sub-bin peak location by quadratic interpolation of log power."""
    frequency = frequencies[index]
    if 0 < index < len(power) - 1:
        left, peak, right = np.log(np.maximum(power[index - 1 : index + 2], np.finfo(float).tiny))
        curvature = left - 2 * peak + right
        if curvature < 0:
            offset = np.clip((left - right) / (2 * curvature), -0.5, 0.5)
            frequency += offset * (frequencies[1] - frequencies[0])
    return frequency


def _time_features(window, centered):
    features = {}
    rms = np.sqrt(np.mean(centered**2, axis=0))
    for index, name in enumerate(SENSORS_CM):
        samples = centered[:, index]
        peak = np.abs(samples).max()
        variable = rms[index] > np.finfo(float).eps
        values = {
            "mean_g": window[:, index].mean(),
            "std_g": samples.std(ddof=1),
            "rms_g": rms[index],
            "peak_g": peak,
            "peak_to_peak_g": np.ptp(samples),
            "crest_factor": peak / rms[index] if variable else np.nan,
            "skew": stats.skew(samples, bias=False) if variable else np.nan,
            "excess_kurtosis": stats.kurtosis(samples, bias=False) if variable else np.nan,
        }
        features.update({f"time_{name.lower()}_{key}": value for key, value in values.items()})

    with np.errstate(invalid="ignore", divide="ignore"):
        correlation = np.corrcoef(centered, rowvar=False)
    for (i, left), (j, right) in combinations(enumerate(SENSORS_CM), 2):
        pair = f"{left.lower()}_{right.lower()}"
        features[f"time_corr_{pair}"] = correlation[i, j]
        features[f"time_rms_ratio_{pair}"] = rms[i] / rms[j] if rms[j] > 0 else np.nan
    return features


def _spectral_features(frequencies, power, edges):
    features = {}
    step = frequencies[1] - frequencies[0]
    band = (frequencies >= edges[0]) & (frequencies <= edges[-1])
    band_bins = np.flatnonzero(band)
    band_frequencies, band_power = frequencies[band], power[band]
    for index, name in enumerate(SENSORS_CM):
        prefix = f"spectral_{name.lower()}"
        density = band_power[:, index]
        total = density.sum()
        centroid = width = entropy = np.nan
        if total > 0:
            probabilities = density / total
            centroid = probabilities @ band_frequencies
            width = np.sqrt(probabilities @ (band_frequencies - centroid) ** 2)
            positive = probabilities[probabilities > 0]
            entropy = -np.sum(positive * np.log(positive)) / np.log(len(probabilities))
        features.update(
            {
                f"{prefix}_centroid_hz": centroid,
                f"{prefix}_bandwidth_hz": width,
                f"{prefix}_entropy": entropy,
                f"{prefix}_total_power_g2": total * step,
            }
        )
        for band_index, (low, high) in enumerate(zip(edges[:-1], edges[1:]), 1):
            segment = (frequencies >= low) & (frequencies < high)
            if band_index == len(edges) - 1:
                segment |= frequencies == high
            features[f"{prefix}_band{band_index}_power_g2"] = power[segment, index].sum() * step

        peaks = signal.find_peaks(density)[0]
        ranked = peaks[np.argsort(-density[peaks], kind="stable")]
        for rank in range(3):
            peak_hz = peak_psd = np.nan
            if rank < len(ranked):
                peak_bin = band_bins[ranked[rank]]
                peak_hz = _peak_frequency(frequencies, power[:, index], peak_bin)
                peak_psd = power[peak_bin, index]
            features[f"{prefix}_peak{rank + 1}_hz"] = peak_hz
            features[f"{prefix}_peak{rank + 1}_psd"] = peak_psd
    return features


def _modal_features(frequencies, cross_psd, mode_bands):
    """Pick resonances from the leading CSD eigenvalue in fixed frequency bands."""
    features = {}
    for mode, (low, high) in mode_bands.items():
        band = (frequencies >= low) & (frequencies <= high)
        band_frequencies = frequencies[band]
        eigenvalues, eigenvectors = np.linalg.eigh(cross_psd[band])
        leading = eigenvalues[:, -1]
        index = leading.argmax()
        trace = eigenvalues[index].sum()
        prefix = f"modal_mode{mode}"
        features[f"{prefix}_frequency_hz"] = _peak_frequency(band_frequencies, leading, index)
        features[f"{prefix}_energy_fraction"] = leading[index] / trace if trace > 0 else np.nan
        for name, component in zip(SENSORS_CM, eigenvectors[index, :, -1]):
            features[f"{prefix}_shape_{name.lower()}"] = abs(component) if trace > 0 else np.nan
    return features


def extract_window_features(window, fs, welch_seconds, edges, mode_bands):
    centered = window - window.mean(axis=0)
    nperseg = min(len(window), round(fs * welch_seconds))
    frequencies, cross_psd = signal.csd(
        centered[:, :, None],
        centered[:, None, :],
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=nperseg // 2,
        detrend="constant",
        scaling="density",
        axis=0,
    )
    if np.count_nonzero((frequencies >= edges[0]) & (frequencies <= edges[-1])) < 2:
        raise ValueError("The configured spectral range must contain at least two Welch bins.")
    for low, high in mode_bands.values():
        if np.count_nonzero((frequencies >= low) & (frequencies <= high)) < 3:
            raise ValueError("Each configured modal band must contain at least three Welch bins.")
    psd = np.maximum(cross_psd.diagonal(axis1=1, axis2=2).real, 0)
    return {
        **_time_features(window, centered),
        **_spectral_features(frequencies, psd, edges),
        **_modal_features(frequencies, cross_psd, mode_bands),
    }


def feature_columns(frame):
    """Only waveform-derived columns can become predictors."""
    columns = [name for name in frame if name.startswith(("time_", "spectral_", "modal_"))]
    if not columns or any(not np.issubdtype(frame[name].dtype, np.number) for name in columns):
        raise ValueError("Expected numeric time_, spectral_, and modal_ features.")
    return columns
