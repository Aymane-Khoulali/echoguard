"""EchoGuard V2: physics-informed radar feature extraction."""

from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt, stft

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUT = ROOT / "outputs" / "features_v2"

EPS = 1e-12
C = 299_792_458.0

PARAMS = json.loads(
    (DATA / "radar_params.json").read_text()
)

NTS = PARAMS["samples_per_chirp"]
PRF = 1.0 / PARAMS["chirp_duration_s"]
WAVELENGTH = C / PARAMS["carrier_frequency_hz"]
RANGE_RESOLUTION = C / (2 * PARAMS["bandwidth_hz"])

MTI_FILTER = butter(
    4, 0.0075, btype="high", output="sos"
)


def summarize(out, prefix, x):
    """Statistical and temporal descriptors."""

    x = np.asarray(x, dtype=float).ravel()

    assert len(x) > 0
    assert np.isfinite(x).all()

    q10, q25, q50, q75, q90 = np.percentile(
        x, [10, 25, 50, 75, 90]
    )

    stats = {
        "mean": x.mean(),
        "std": x.std(),
        "min": x.min(),
        "max": x.max(),
        "q10": q10,
        "q50": q50,
        "q90": q90,
        "iqr": q75 - q25,
        "rms": np.sqrt(np.mean(x ** 2)),
        "mean_abs_diff": (
            np.mean(np.abs(np.diff(x)))
            if len(x) > 1 else 0.0
        ),
    }

    for key, value in stats.items():
        out[f"{prefix}_{key}"] = float(value)

    for i, segment in enumerate(np.array_split(x, 4)):
        out[f"{prefix}_phase{i}"] = (
            float(segment.mean()) if len(segment) else 0.0
        )


def doppler_power(slow):
    """Return signed velocity axis and Doppler power."""

    slow = np.atleast_2d(slow)

    win = min(200, slow.shape[-1])
    hop = min(20, max(1, win // 4))

    f, _, z = stft(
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
    power = np.fft.fftshift(power, axes=0)

    velocity = (
        np.fft.fftshift(f) * WAVELENGTH / 2
    )

    return velocity, power


def spectral_features(out, prefix, velocity, power):
    """Preserve movement dynamics and Doppler structure."""

    power = power / (power.max() + EPS)

    energy = power.sum(axis=0)
    energy_norm = energy / (energy.max() + EPS)

    weights = power / (energy[None, :] + EPS)

    centroid = (velocity[:, None] * weights).sum(axis=0)

    abs_centroid = (
        np.abs(velocity[:, None]) * weights
    ).sum(axis=0)

    spread = np.sqrt(
        (
            weights
            * (velocity[:, None] - centroid) ** 2
        ).sum(axis=0)
    )

    positive_ratio = weights[velocity > 0].sum(axis=0)

    entropy = -(
        weights * np.log(weights + EPS)
    ).sum(axis=0) / np.log(len(velocity))

    order = np.argsort(np.abs(velocity))

    cumulative = np.cumsum(
        weights[order], axis=0
    )

    idx = np.clip(
        (cumulative < 0.90).sum(axis=0),
        0,
        len(order) - 1,
    )

    velocity90 = np.abs(velocity[order[idx]])

    series = {
        "energy": energy_norm,
        "centroid": centroid,
        "abs_centroid": abs_centroid,
        "spread": spread,
        "positive_ratio": positive_ratio,
        "entropy": entropy,
        "velocity90": velocity90,
    }

    for name, values in series.items():
        summarize(out, f"{prefix}_{name}", values)

    out[f"{prefix}_active_fraction"] = float(
        np.mean(energy_norm > 0.10)
    )

    out[f"{prefix}_peak_position"] = float(
        np.argmax(energy_norm)
        / max(1, len(energy_norm) - 1)
    )

    tail = energy_norm[-max(1, len(energy_norm) // 5):]

    out[f"{prefix}_tail_energy"] = float(tail.mean())

    # Preserve frequency distribution and temporal order.
    # Each recording is divided into six temporal phases.

    freq_bands = np.array_split(
        np.arange(power.shape[0]), 16
    )

    time_segments = np.array_split(
        np.arange(power.shape[1]), 6
    )

    for i, band in enumerate(freq_bands):
        out[f"{prefix}_band{i}"] = float(
            np.log10(power[band].mean() + EPS)
        )

        for j, segment in enumerate(time_segments):
            value = (
                power[np.ix_(band, segment)].mean()
                if len(segment) else 0.0
            )

            out[f"{prefix}_band{i}_phase{j}"] = float(
                np.log10(value + EPS)
            )


def extract_features(path):
    signal = np.load(path, allow_pickle=False)

    assert signal.ndim == 1
    assert signal.dtype == np.complex64
    assert signal.size % NTS == 0
    assert np.isfinite(signal).all()

    mat = signal.reshape(-1, NTS)

    assert len(mat) >= 200

    # Range FFT and static clutter suppression.
    rt = np.fft.fft(mat, axis=1)[:, :NTS // 2]
    rt = sosfilt(MTI_FILTER, rt, axis=0)

    out = {}

    # Representation 1: official fixed-range approach,
    # retaining substantially more temporal information.

    coherent = rt[:, 10:30].sum(axis=1)

    velocity, power = doppler_power(coherent)

    spectral_features(
        out, "coherent", velocity, power
    )

    # Representation 2: adaptive non-coherent fusion.
    # Select energetic bins from this recording only.

    range_energy = (np.abs(rt) ** 2).mean(axis=0)

    selected = np.argsort(
        range_energy[1:], kind="stable"
    )[-8:] + 1

    velocity, power = doppler_power(
        rt[:, selected].T
    )

    spectral_features(
        out, "adaptive", velocity, power
    )

    # Representation 3: spatial movement descriptors.
    # These are moving-scatterer statistics, not a
    # direct reconstruction of the person's trajectory.

    rp = np.abs(rt[:, 1:]) ** 2

    distance = (
        np.arange(1, rt.shape[1]) * RANGE_RESOLUTION
    )

    motion_energy = rp.sum(axis=1)
    weights = rp / (motion_energy[:, None] + EPS)

    center = (weights * distance).sum(axis=1)

    spread = np.sqrt(
        (
            weights
            * (distance[None, :] - center[:, None]) ** 2
        ).sum(axis=1)
    )

    relative_center = center - np.median(center)

    summarize(out, "range_center_relative", relative_center)
    summarize(out, "range_spread", spread)

    summarize(
        out,
        "range_energy",
        motion_energy / (motion_energy.max() + EPS),
    )

    out["range_net_displacement"] = float(
        center[-max(1, len(center) // 10):].mean()
        - center[:max(1, len(center) // 10)].mean()
    )

    out["range_duration"] = float(len(mat) / PRF)

    return out


def main():
    start = time.perf_counter()

    OUTPUT.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(DATA / "train/metadata.csv")

    rows = []

    print("=== ECHOGUARD V2 FEATURE EXTRACTION ===")

    for i, sample_id in enumerate(meta.sample_id, 1):
        features = extract_features(
            DATA / "train/radar" / f"{sample_id}.npy"
        )

        rows.append(features)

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

    print("\n=== FEATURE EXTRACTION SUMMARY ===")
    print("Feature matrix:", X.shape)
    print("Non-finite values:", (~np.isfinite(X)).sum())

    for prefix in ["coherent", "adaptive", "range"]:
        count = sum(
            name.startswith(prefix)
            for name in frame.columns
        )
        print(f"{prefix} features: {count}")

    print(f"Elapsed seconds: {time.perf_counter() - start:.2f}")
    print("Test data accessed: No")
    print("PASS: V2 feature extraction completed.")


if __name__ == "__main__":
    main()
