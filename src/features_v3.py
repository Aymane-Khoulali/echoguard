"""EchoGuard V3: activity-aligned multi-resolution features."""

import time

import numpy as np
import pandas as pd
from scipy.signal import sosfilt, stft

from src.features_v2 import (
    ROOT, DATA, NTS, PRF, WAVELENGTH,
    MTI_FILTER, EPS, summarize,
)

OUTPUT = ROOT / "outputs" / "features_v3"


def extract_features_v3(path):
    signal = np.load(path, allow_pickle=False)

    assert signal.ndim == 1
    assert signal.size % NTS == 0

    mat = signal.reshape(-1, NTS)
    rt = np.fft.fft(mat, axis=1)[:, :NTS // 2]
    rt = sosfilt(MTI_FILTER, rt, axis=0)

    energy = (np.abs(rt) ** 2).mean(axis=0)

    selected = np.argsort(
        energy[1:], kind="stable"
    )[-8:] + 1

    slow = rt[:, selected].T

    out = {}

    # Fine velocity bands, emphasizing slower movements.
    edges = [
        -np.inf, -4, -2, -1, -0.5, -0.2,
        0, 0.2, 0.5, 1, 2, 4, np.inf
    ]

    for window in [128, 384]:
        prefix = f"w{window}"
        win = min(window, slow.shape[-1])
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
        velocity = f * WAVELENGTH / 2

        energy_t = power.sum(axis=0)

        # Locate the active movement period using
        # this recording alone.
        activity = np.maximum(
            energy_t - np.percentile(energy_t, 20),
            0,
        )

        if activity.sum() <= EPS:
            activity = energy_t.copy()

        cumulative = np.cumsum(activity)
        total = cumulative[-1]

        lo = np.searchsorted(cumulative, 0.05 * total)
        hi = np.searchsorted(cumulative, 0.95 * total)

        lo = min(lo, len(t) - 1)
        hi = min(max(hi, lo), len(t) - 1)

        active = power[:, lo:hi + 1]

        out[f"{prefix}_active_duration"] = float(
            t[hi] - t[lo]
        )

        out[f"{prefix}_active_fraction"] = (
            active.shape[1] / power.shape[1]
        )

        weights = active / (
            active.sum(axis=0, keepdims=True) + EPS
        )

        centroid = (
            velocity[:, None] * weights
        ).sum(axis=0)

        speed = (
            np.abs(velocity[:, None]) * weights
        ).sum(axis=0)

        summarize(
            out, f"{prefix}_centroid", centroid
        )

        summarize(
            out, f"{prefix}_speed", speed
        )

        summarize(
            out,
            f"{prefix}_active_energy",
            active.sum(axis=0)
            / (energy_t.max() + EPS),
        )

        # Preserve fine-grained velocity structure
        # throughout the aligned activity.
        phases = np.array_split(
            np.arange(active.shape[1]), 6
        )

        for i in range(len(edges) - 1):
            mask = (
                (velocity >= edges[i])
                & (velocity < edges[i + 1])
            )

            band = weights[mask].sum(axis=0)

            out[f"{prefix}_band{i}_mean"] = float(
                band.mean()
            )

            out[f"{prefix}_band{i}_std"] = float(
                band.std()
            )

            for j, phase in enumerate(phases):
                out[f"{prefix}_band{i}_phase{j}"] = (
                    float(band[phase].mean())
                    if len(phase) else 0.0
                )

    return out


def main():
    start = time.perf_counter()
    OUTPUT.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(DATA / "train/metadata.csv")
    rows = []

    print("=== ECHOGUARD V3 FEATURE EXTRACTION ===")

    for i, sample_id in enumerate(meta.sample_id, 1):
        rows.append(extract_features_v3(
            DATA / "train/radar" / f"{sample_id}.npy"
        ))

        if i % 100 == 0 or i == len(meta):
            print(
                f"[{i}/{len(meta)}] processed",
                flush=True,
            )

    frame = pd.DataFrame(rows)
    X = frame.to_numpy(dtype=np.float32)

    assert len(X) == 1331
    assert np.isfinite(X).all()

    np.savez_compressed(
        OUTPUT / "train_features.npz",
        X=X,
        feature_names=frame.columns.to_numpy(dtype=str),
        sample_ids=meta.sample_id.to_numpy(dtype=str),
    )

    print("\n=== V3 EXTRACTION SUMMARY ===")
    print("Feature matrix:", X.shape)
    print("Non-finite values:", (~np.isfinite(X)).sum())
    print("Test data accessed: No")
    print(f"Elapsed seconds: {time.perf_counter()-start:.2f}")
    print("PASS: V3 feature extraction completed.")


if __name__ == "__main__":
    main()
