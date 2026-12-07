"""EchoGuard V10: multivariate micro-Doppler sequences."""

import time

import numpy as np
import pandas as pd

from scipy.fft import fft
from scipy.signal import sosfiltfilt, stft

from src.features_v2 import (
    ROOT, DATA, NTS, PRF,
    WAVELENGTH, MTI_FILTER, EPS,
)

DEST = ROOT / "outputs/features_v10"

STEPS = 32

EDGES = np.array([
    -np.inf, -2, -1.4, -1,
    -0.7, -0.45, -0.25, -0.12,
    0,
    0.12, 0.25, 0.45, 0.7,
    1, 1.4, 2, np.inf,
])


def extract_sequence(path):
    signal = np.load(path, allow_pickle=False)

    assert signal.ndim == 1
    assert signal.dtype == np.complex64
    assert signal.size % NTS == 0
    assert np.isfinite(signal).all()

    mat = signal.reshape(-1, NTS)

    rt = fft(mat, axis=1)[:, :NTS // 2]
    rt = sosfiltfilt(MTI_FILTER, rt, axis=0)

    range_energy = np.mean(
        np.abs(rt) ** 2, axis=0
    )

    selected = np.argsort(
        range_energy[1:], kind="stable"
    )[-8:] + 1

    slow = rt[:, selected].T

    win = min(256, slow.shape[-1])
    hop = max(1, win // 8)

    f, t, z = stft(
        slow,
        fs=PRF,
        window="hann",
        nperseg=win,
        noverlap=win - hop,
        nfft=512,
        return_onesided=False,
        boundary=None,
        padded=False,
        axis=-1,
    )

    power = np.sum(np.abs(z) ** 2, axis=0)

    power /= power.max() + EPS

    velocity = f * WAVELENGTH / 2

    energy = power.sum(axis=0)

    activity = np.maximum(
        energy - np.percentile(energy, 20),
        0,
    )

    if activity.sum() <= EPS:
        activity = energy.copy()

    if activity.sum() > EPS:

        cumulative = np.cumsum(activity)

        lo = int(np.searchsorted(
            cumulative, 0.03 * cumulative[-1]
        ))

        hi = int(np.searchsorted(
            cumulative, 0.97 * cumulative[-1]
        ))

        lo = min(lo, len(t) - 1)
        hi = min(max(lo, hi), len(t) - 1)

        power = power[:, lo:hi + 1]

    energy = power.sum(axis=0)

    weights = power / (
        energy[None, :] + EPS
    )

    channels = []

    # Square-root transformed spectral probabilities.
    # Euclidean distances between these vectors are
    # related to Hellinger distances.

    for lo, hi in zip(EDGES[:-1], EDGES[1:]):

        mask = (
            (velocity >= lo)
            & (velocity < hi)
        )

        band = weights[mask].sum(axis=0)

        channels.append(
            np.sqrt(np.maximum(band, 0))
        )

    relative_energy = energy / (
        energy.max() + EPS
    )

    channels.append(
        0.35 * np.log1p(
            9 * relative_energy
        ) / np.log(10)
    )

    centroid = (
        weights * velocity[:, None]
    ).sum(axis=0)

    speed = (
        weights * np.abs(velocity[:, None])
    ).sum(axis=0)

    channels.append(
        0.25 * np.clip(centroid / 2, -1, 1)
    )

    channels.append(
        0.25 * np.clip(speed / 2, 0, 1)
    )

    old_time = np.linspace(
        0, 1, power.shape[1]
    )

    new_time = np.linspace(0, 1, STEPS)

    sequence = np.stack([
        np.interp(new_time, old_time, channel)
        for channel in channels
    ], axis=1).astype(np.float32)

    assert sequence.shape == (32, 19)
    assert np.isfinite(sequence).all()

    return sequence


def main():
    start = time.perf_counter()
    DEST.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(
        DATA / "train/metadata.csv"
    )

    rows = []

    print("=== ECHOGUARD V10 SEQUENCE EXTRACTION ===")

    for i, sample_id in enumerate(meta.sample_id, 1):

        rows.append(extract_sequence(
            DATA / "train/radar" / f"{sample_id}.npy"
        ))

        if i % 100 == 0 or i == len(meta):
            print(
                f"[{i}/{len(meta)}] processed",
                flush=True,
            )

    X = np.stack(rows)

    assert X.shape == (1331, 32, 19)
    assert np.isfinite(X).all()

    np.savez_compressed(
        DEST / "train_sequences.npz",
        X=X,
        sample_ids=meta.sample_id.to_numpy(dtype=str),
    )

    print("\n=== V10 EXTRACTION SUMMARY ===")
    print("Sequence tensor:", X.shape)
    print("Temporal steps:", X.shape[1])
    print("Channels:", X.shape[2])
    print("Non-finite values:", (~np.isfinite(X)).sum())
    print("Test data accessed: No")
    print(f"Elapsed seconds: {time.perf_counter()-start:.2f}")
    print("PASS: V10 sequence extraction completed.")


if __name__ == "__main__":
    main()
