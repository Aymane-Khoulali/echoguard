"""EchoGuard V8: classical time-frequency shape descriptors."""

import time

import numpy as np
import pandas as pd

from scipy.fft import fft, dctn
from scipy.signal import sosfiltfilt, stft

from src.features_v2 import (
    ROOT, DATA, NTS, PRF,
    WAVELENGTH, MTI_FILTER, EPS,
)

OUTPUT = ROOT / "outputs" / "features_v8"


def resize_spectrogram(power, velocity):
    """Map each recording to a fixed physical velocity grid."""

    target_v = np.linspace(-3.2, 3.2, 48)

    intermediate = np.stack([
        np.interp(
            target_v,
            velocity,
            power[:, j],
        )
        for j in range(power.shape[1])
    ], axis=1)

    old_t = np.linspace(0, 1, intermediate.shape[1])
    new_t = np.linspace(0, 1, 48)

    return np.stack([
        np.interp(new_t, old_t, row)
        for row in intermediate
    ])


def shape_descriptors(image, prefix):
    """Spatial pooling, low-frequency DCT and cell-wise HOG."""

    assert image.shape == (48, 48)
    assert np.isfinite(image).all()

    out = {}

    # 12 x 12 spatial pooling.
    pooled = image.reshape(
        12, 4, 12, 4
    ).mean(axis=(1, 3))

    for i, value in enumerate(pooled.ravel()):
        out[f"{prefix}_pool_{i}"] = float(value)

    # Low-frequency two-dimensional DCT.
    coefficients = dctn(
        image, type=2, norm="ortho"
    )[:8, :8]

    for i, value in enumerate(coefficients.ravel()):
        out[f"{prefix}_dct_{i}"] = float(value)

    # Signed gradient orientations.
    gy, gx = np.gradient(image)

    magnitude = np.hypot(gx, gy)

    angle = np.mod(
        np.arctan2(gy, gx),
        2 * np.pi,
    )

    # 6 x 6 cells, 8 orientations per cell.
    for r in range(6):
        for c in range(6):
            rs = slice(r * 8, (r + 1) * 8)
            cs = slice(c * 8, (c + 1) * 8)

            hist, _ = np.histogram(
                angle[rs, cs].ravel(),
                bins=8,
                range=(0, 2 * np.pi),
                weights=magnitude[rs, cs].ravel(),
            )

            hist = hist / (
                np.linalg.norm(hist) + EPS
            )

            for b, value in enumerate(hist):
                out[
                    f"{prefix}_hog_{r}_{c}_{b}"
                ] = float(value)

    return out


def extract_features_v8(path):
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

    # Detect active movement from this recording only.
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

    image = resize_spectrogram(power, velocity)

    # View 1: retain relative movement intensity.
    relative = image / (image.max() + EPS)

    intensity_view = np.clip(
        (10 * np.log10(relative + EPS) + 50) / 50,
        0, 1,
    )

    # View 2: emphasize velocity structure independently
    # of changes in overall movement intensity.
    column_peak = image.max(
        axis=0, keepdims=True
    )

    column_normalized = image / (
        column_peak + EPS
    )

    structure_view = np.clip(
        (10 * np.log10(
            column_normalized + EPS
        ) + 40) / 40,
        0, 1,
    )

    # Suppress amplification of low-energy frames.
    frame_weight = np.sqrt(
        column_peak / (image.max() + EPS)
    )

    structure_view *= frame_weight

    out = shape_descriptors(
        intensity_view, "intensity"
    )

    out.update(shape_descriptors(
        structure_view, "structure"
    ))

    return out


def main():
    start = time.perf_counter()
    OUTPUT.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(DATA / "train/metadata.csv")

    rows = []

    print("=== ECHOGUARD V8 SHAPE EXTRACTION ===")

    for i, sample_id in enumerate(meta.sample_id, 1):
        features = extract_features_v8(
            DATA / "train/radar" / f"{sample_id}.npy"
        )

        if rows:
            assert list(features) == list(rows[0])

        rows.append(features)

        if i % 100 == 0 or i == len(meta):
            print(
                f"[{i}/{len(meta)}] processed",
                flush=True,
            )

    frame = pd.DataFrame(rows)
    X = frame.to_numpy(dtype=np.float32)

    assert X.shape == (1331, 992)
    assert np.isfinite(X).all()

    np.savez_compressed(
        OUTPUT / "train_features.npz",
        X=X,
        feature_names=frame.columns.to_numpy(dtype=str),
        sample_ids=meta.sample_id.to_numpy(dtype=str),
    )

    print("\n=== V8 EXTRACTION SUMMARY ===")
    print("Feature matrix:", X.shape)
    print("Non-finite values:", (~np.isfinite(X)).sum())
    print("Test data accessed: No")
    print(
        f"Elapsed seconds: "
        f"{time.perf_counter()-start:.2f}"
    )
    print("PASS: V8 shape extraction completed.")


if __name__ == "__main__":
    main()
