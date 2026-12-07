"""EchoGuard V15: multiscale complex phase dynamics."""

import time
import numpy as np
import pandas as pd

from scipy.fft import fft
from scipy.signal import sosfiltfilt

from src.features_v2 import (
    ROOT, DATA, NTS, PRF,
    WAVELENGTH, MTI_FILTER,
    EPS, summarize,
)

DEST = ROOT / "outputs/features_v15"

LAGS = (1, 4, 16)
WINDOW = 128
TOP_BINS = 8

VELOCITY_EDGES = np.array([
    -np.inf, -2, -1.4, -1, -0.7,
    -0.45, -0.25, -0.12, 0,
    0.12, 0.25, 0.45, 0.7,
    1, 1.4, 2, np.inf,
])

PHASE_EDGES = np.linspace(
    -np.pi, np.pi, 17
)


def active_bounds(energy):

    active = np.maximum(
        energy - np.percentile(energy, 20),
        0,
    )

    if active.sum() <= EPS:
        active = energy.copy()

    if active.sum() <= EPS:
        return 0, len(energy)

    cumulative = np.cumsum(active)

    lo = int(np.searchsorted(
        cumulative, 0.03 * cumulative[-1]
    ))

    hi = int(np.searchsorted(
        cumulative, 0.97 * cumulative[-1]
    )) + 1

    lo = min(lo, len(energy) - 1)
    hi = min(max(hi, lo + 1), len(energy))

    return lo, hi


def interpolate(values, size=32):

    return np.interp(
        np.linspace(0, 1, size),
        np.linspace(0, 1, len(values)),
        values,
    )


def phase_histogram(values, weights, edges):
    """Weighted distribution per temporal window."""

    n_frames = values.shape[0]
    n_bins = len(edges) - 1

    indices = np.searchsorted(
        edges, values, side="right"
    ) - 1

    indices = np.clip(
        indices, 0, n_bins - 1
    )

    offsets = (
        np.arange(n_frames)[:, None, None]
        * n_bins
    )

    counts = np.bincount(
        (indices + offsets).ravel(),
        weights=weights.ravel(),
        minlength=n_frames * n_bins,
    ).reshape(n_frames, n_bins)

    counts /= (
        counts.sum(axis=1, keepdims=True)
        + EPS
    )

    return counts


def describe_lag(out, blocks, lag):

    a = blocks[:, :-lag, :]
    b = blocks[:, lag:, :]

    products = b * np.conjugate(a)

    amplitude = np.abs(products)

    # Per-range-bin circular correlation.
    correlation = products.sum(axis=1)

    bin_weight = amplitude.sum(axis=1)

    normalized = correlation / (
        bin_weight + EPS
    )

    # Aggregate across selected moving range bins.
    total_weight = bin_weight.sum(axis=1)

    pooled = correlation.sum(axis=1) / (
        total_weight + EPS
    )

    range_weights = bin_weight / (
        total_weight[:, None] + EPS
    )

    bin_coherence = np.abs(normalized)

    mean_coherence = (
        range_weights * bin_coherence
    ).sum(axis=1)

    coherence_spread = np.sqrt(np.maximum(
        (
            range_weights
            * (
                bin_coherence
                - mean_coherence[:, None]
            ) ** 2
        ).sum(axis=1),
        0,
    ))

    angles = np.angle(products)

    direction_balance = (
        amplitude * np.sign(angles)
    ).sum(axis=(1, 2)) / (
        total_weight + EPS
    )

    phase_activity = total_weight / (
        total_weight.max() + EPS
    )

    series = {
        "real_correlation": pooled.real,
        "imag_correlation": pooled.imag,
        "pooled_coherence": np.abs(pooled),
        "mean_bin_coherence": mean_coherence,
        "coherence_spread": coherence_spread,
        "direction_balance": direction_balance,
        "phase_activity": phase_activity,
    }

    prefix = f"lag_{lag}"

    for name, values in series.items():

        summarize(
            out,
            f"{prefix}_{name}",
            interpolate(values),
        )

    if lag == 1:

        # Short-lag phase velocity proxy.
        # Not an exact velocity estimate for mixtures.
        values = (
            angles * WAVELENGTH * PRF
            / (4 * np.pi * lag)
        )

        edges = VELOCITY_EDGES

    else:

        # Longer lags retain wrapped circular phase.
        values = angles
        edges = PHASE_EDGES

    hist = phase_histogram(
        values, amplitude, edges
    )

    for band in range(hist.shape[1]):

        values = interpolate(
            hist[:, band]
        )

        key = f"{prefix}_band_{band:02d}"

        out[f"{key}_mean"] = float(
            values.mean()
        )

        out[f"{key}_std"] = float(
            values.std()
        )

        for i, segment in enumerate(
            np.array_split(values, 6)
        ):

            out[f"{key}_phase_{i}"] = float(
                segment.mean()
            )

    entropy = -np.sum(
        hist * np.log(hist + EPS),
        axis=1,
    ) / np.log(hist.shape[1])

    summarize(
        out,
        f"{prefix}_phase_entropy",
        interpolate(entropy),
    )


def extract_phase_features(path):

    signal = np.load(
        path, allow_pickle=False
    )

    assert signal.ndim == 1
    assert signal.dtype == np.complex64
    assert signal.size % NTS == 0
    assert np.isfinite(signal).all()

    signal = signal.reshape(-1, NTS)

    rt = fft(
        signal, axis=1
    )[:, :NTS // 2]

    # Keep complex values throughout clutter filtering.
    rt = sosfiltfilt(
        MTI_FILTER, rt, axis=0
    )

    range_energy = np.mean(
        np.abs(rt) ** 2,
        axis=0,
    )

    selected = (
        np.argsort(range_energy[1:])[-TOP_BINS:]
        + 1
    )

    selected = np.sort(selected)

    moving = rt[:, selected]

    n_frames = len(moving) // WINDOW

    assert n_frames >= 1

    blocks = moving[
        :n_frames * WINDOW
    ].reshape(
        n_frames, WINDOW, TOP_BINS
    )

    energy = np.mean(
        np.abs(blocks) ** 2,
        axis=(1, 2),
    )

    lo, hi = active_bounds(energy)

    blocks = blocks[lo:hi]

    assert len(blocks) >= 1

    out = {}

    for lag in LAGS:

        describe_lag(
            out, blocks, lag
        )

    out["active_duration"] = (
        len(blocks) * WINDOW / PRF
    )

    out["activity_fraction"] = (
        len(blocks) / n_frames
    )

    values = np.asarray(
        list(out.values()),
        dtype=np.float32,
    )

    assert np.isfinite(values).all()

    return out


def main():

    start = time.perf_counter()

    DEST.mkdir(
        parents=True, exist_ok=True
    )

    meta = pd.read_csv(
        DATA / "train/metadata.csv"
    )

    rows = []
    names = None

    print("=== ECHOGUARD V15 PHASE EXTRACTION ===")

    for i, sample_id in enumerate(
        meta.sample_id, 1
    ):

        features = extract_phase_features(
            DATA / "train/radar"
            / f"{sample_id}.npy"
        )

        if names is None:
            names = list(features)

        assert list(features) == names

        rows.append(
            list(features.values())
        )

        if i % 100 == 0 or i == len(meta):

            print(
                f"[{i}/{len(meta)}] processed",
                flush=True,
            )

    X = np.asarray(
        rows, dtype=np.float32
    )

    assert X.shape[0] == 1331
    assert np.isfinite(X).all()

    np.savez_compressed(
        DEST / "train_features.npz",
        X=X,
        feature_names=np.asarray(names),
        sample_ids=meta.sample_id.to_numpy(
            dtype=str
        ),
    )

    print("\n=== V15 EXTRACTION SUMMARY ===")
    print("Phase feature matrix:", X.shape)
    print("Temporal lags:", LAGS)
    print("Non-finite values: 0")
    print("Test data accessed: No")
    print(
        f"Elapsed seconds: "
        f"{time.perf_counter()-start:.2f}"
    )
    print("PASS: V15 phase extraction completed.")


if __name__ == "__main__":
    main()
