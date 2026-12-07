"""EchoGuard V9: physically motivated velocity reflection."""

import time

import numpy as np
import pandas as pd

from scipy.fft import fft
from scipy.signal import sosfiltfilt, stft

from src.features_v2 import (
    ROOT, DATA, NTS, PRF,
    WAVELENGTH, MTI_FILTER, EPS,
)

from src.features_v8 import (
    resize_spectrogram,
    shape_descriptors,
)

OUTPUT = ROOT / "outputs"
DEST = OUTPUT / "features_v9"


def extract_reflection_views(path):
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

    power = np.fft.fftshift(
        np.sum(np.abs(z) ** 2, axis=0),
        axes=0,
    )

    velocity = (
        np.fft.fftshift(f)
        * WAVELENGTH / 2
    )

    energy = power.sum(axis=0)

    activity = np.maximum(
        energy - np.percentile(energy, 20),
        0,
    )

    if activity.sum() <= EPS:
        activity = energy.copy()

    if activity.sum() > EPS:
        cumulative = np.cumsum(activity)

        lo = np.searchsorted(
            cumulative, 0.03 * cumulative[-1]
        )

        hi = np.searchsorted(
            cumulative, 0.97 * cumulative[-1]
        )

        lo = min(lo, len(t) - 1)
        hi = min(max(lo, hi), len(t) - 1)

        power = power[:, lo:hi + 1]

    image = resize_spectrogram(
        power, velocity
    )

    relative = image / (image.max() + EPS)

    intensity = np.clip(
        (10 * np.log10(relative + EPS) + 50) / 50,
        0, 1,
    )

    column_peak = image.max(
        axis=0, keepdims=True
    )

    normalized = image / (
        column_peak + EPS
    )

    structure = np.clip(
        (10 * np.log10(normalized + EPS) + 40) / 40,
        0, 1,
    )

    structure *= np.sqrt(
        column_peak / (image.max() + EPS)
    )

    # Original V8 representation.
    original = shape_descriptors(
        intensity, "intensity"
    )

    original.update(shape_descriptors(
        structure, "structure"
    ))

    # Reflect only the signed velocity axis.
    # Time is unchanged.
    reflected = shape_descriptors(
        intensity[::-1, :], "intensity"
    )

    reflected.update(shape_descriptors(
        structure[::-1, :], "structure"
    ))

    assert list(original) == list(reflected)

    return original, reflected


def invariant_features(original, reflected):
    """Representation unchanged by swapping velocity views."""

    assert original.shape == reflected.shape

    return np.column_stack([
        (original + reflected) / 2,
        np.abs(original - reflected),
    ]).astype(np.float32)


def main():
    start = time.perf_counter()
    DEST.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(DATA / "train/metadata.csv")

    cache = np.load(
        OUTPUT / "features_v8/train_features.npz",
        allow_pickle=False,
    )

    ids = meta.sample_id.to_numpy(dtype=str)

    assert np.array_equal(
        ids, cache["sample_ids"]
    )

    names = cache["feature_names"]
    X8 = cache["X"]

    assert X8.shape == (1331, 992)

    mirrored_rows = []

    max_difference = 0.0

    print("=== ECHOGUARD V9 REFLECTION EXTRACTION ===")

    for i, sample_id in enumerate(meta.sample_id):

        path = (
            DATA / "train/radar"
            / f"{sample_id}.npy"
        )

        original, reflected = (
            extract_reflection_views(path)
        )

        assert list(original) == list(names)

        current = np.asarray(
            list(original.values()),
            dtype=np.float32,
        )

        reference = X8[i]

        difference = float(
            np.max(np.abs(current - reference))
        )

        max_difference = max(
            max_difference, difference
        )

        assert np.allclose(
            current,
            reference,
            rtol=1e-5,
            atol=1e-6,
        ), f"V8 reproduction failed: {sample_id}"

        mirrored_rows.append(
            list(reflected.values())
        )

        if (i + 1) % 100 == 0 or i + 1 == len(meta):
            print(
                f"[{i+1}/{len(meta)}] processed",
                flush=True,
            )

    X_reflected = np.asarray(
        mirrored_rows, dtype=np.float32
    )

    assert X_reflected.shape == X8.shape
    assert np.isfinite(X_reflected).all()

    X_invariant = invariant_features(
        X8, X_reflected
    )

    assert X_invariant.shape == (1331, 1984)

    assert np.isfinite(X_invariant).all()

    # Mathematical invariance audit.
    reversed_view = invariant_features(
        X_reflected, X8
    )

    assert np.array_equal(
        X_invariant, reversed_view
    )

    np.savez_compressed(
        DEST / "train_features.npz",
        X_reflected=X_reflected,
        X_invariant=X_invariant,
        sample_ids=ids,
        feature_names=names,
    )

    print("\n=== V9 EXTRACTION SUMMARY ===")
    print("Original V8 matrix:", X8.shape)
    print("Reflected matrix:", X_reflected.shape)
    print("Invariant matrix:", X_invariant.shape)
    print("Maximum V8 reproduction difference:", max_difference)
    print("Reflection invariance: VERIFIED")
    print("Non-finite values: 0")
    print("Test data accessed: No")
    print(f"Elapsed seconds: {time.perf_counter()-start:.2f}")
    print("PASS: V9 reflection extraction completed.")


if __name__ == "__main__":
    main()
