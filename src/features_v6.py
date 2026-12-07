"""EchoGuard V6: joint range-Doppler-temporal descriptors."""

import time

import numpy as np
import pandas as pd

from scipy.fft import fft
from scipy.signal import sosfiltfilt, stft

from src.features_v2 import (
    ROOT, DATA, NTS, PRF, WAVELENGTH,
    RANGE_RESOLUTION, MTI_FILTER, EPS,
    summarize,
)

OUTPUT = ROOT / "outputs" / "features_v6"


def extract_features_v6(path):
    signal = np.load(path, allow_pickle=False)

    assert signal.ndim == 1
    assert signal.dtype == np.complex64
    assert signal.size % NTS == 0
    assert np.isfinite(signal).all()

    mat = signal.reshape(-1, NTS)

    # Zero-phase MTI to reduce filter startup artifacts.
    rt = fft(mat, axis=1)[:, :NTS // 2]
    rt = sosfiltfilt(MTI_FILTER, rt, axis=0)

    range_energy = np.mean(np.abs(rt) ** 2, axis=0)

    selected = np.sort(
        np.argsort(
            range_energy[1:], kind="stable"
        )[-12:] + 1
    )

    distance = selected * RANGE_RESOLUTION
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

    # Shape: selected ranges x velocity bins x time.
    power = np.abs(z) ** 2

    power /= power.max() + EPS

    velocity = f * WAVELENGTH / 2

    energy = power.sum(axis=(0, 1))

    activity = np.maximum(
        energy - np.percentile(energy, 20),
        0,
    )

    if activity.sum() <= EPS:
        activity = energy.copy()

    cumulative = np.cumsum(activity)
    total = cumulative[-1]

    lo = int(np.searchsorted(
        cumulative, 0.05 * total
    ))

    hi = int(np.searchsorted(
        cumulative, 0.95 * total
    ))

    lo = min(lo, len(t) - 1)
    hi = min(max(lo, hi), len(t) - 1)

    p = power[:, :, lo:hi + 1]

    # Relative range reference computed independently
    # for each recording.
    range_profile = p.sum(axis=(1, 2))

    anchor = (
        np.sum(distance * range_profile)
        / (range_profile.sum() + EPS)
    )

    relative_range = distance - anchor

    frame_energy = p.sum(axis=(0, 1))

    weights = p / (
        frame_energy[None, None, :] + EPS
    )

    r = relative_range[:, None, None]
    v = velocity[None, :, None]

    r_center = (weights * r).sum(axis=(0, 1))
    v_center = (weights * v).sum(axis=(0, 1))

    abs_speed = (
        weights * np.abs(v)
    ).sum(axis=(0, 1))

    covariance = (
        weights
        * (r - r_center[None, None, :])
        * (v - v_center[None, None, :])
    ).sum(axis=(0, 1))

    r_spread = np.sqrt(
        (
            weights
            * (r - r_center[None, None, :]) ** 2
        ).sum(axis=(0, 1))
    )

    out = {}

    series = {
        "range_center": r_center,
        "velocity_center": v_center,
        "absolute_speed": abs_speed,
        "range_spread": r_spread,
        "range_velocity_covariance": covariance,
        "energy": frame_energy / (
            frame_energy.max() + EPS
        ),
    }

    for name, values in series.items():
        summarize(out, f"joint_{name}", values)

    out["joint_active_duration"] = float(
        t[hi] - t[lo]
    )

    out["joint_net_range_change"] = float(
        r_center[-1] - r_center[0]
    )

    out["joint_range_excursion"] = float(
        np.ptp(r_center)
    )

    # Spatial zones relative to the motion anchor.
    half_bin = RANGE_RESOLUTION / 2

    range_masks = [
        relative_range < -half_bin,
        np.abs(relative_range) <= half_bin,
        relative_range > half_bin,
    ]

    # Fine signed radial velocity bands.
    edges = [
        -np.inf, -2, -1, -0.4, -0.15,
        0, 0.15, 0.4, 1, 2, np.inf
    ]

    velocity_masks = [
        (velocity >= edges[i])
        & (velocity < edges[i + 1])
        for i in range(len(edges) - 1)
    ]

    phases = np.array_split(
        np.arange(p.shape[-1]), 6
    )

    total_energy = p.sum()

    for k, phase in enumerate(phases):
        segment = p[:, :, phase]

        segment_energy = segment.sum()

        out[f"joint_phase{k}_energy_share"] = float(
            segment_energy / (total_energy + EPS)
        )

        for ri, rm in enumerate(range_masks):
            for vi, vm in enumerate(velocity_masks):
                value = segment[rm][:, vm, :].sum()

                out[
                    f"joint_phase{k}_range{ri}_velocity{vi}"
                ] = float(
                    value / (segment_energy + EPS)
                )

    return out


def main():
    start = time.perf_counter()
    OUTPUT.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(DATA / "train/metadata.csv")

    rows = []

    print("=== ECHOGUARD V6 FEATURE EXTRACTION ===")

    for i, sample_id in enumerate(meta.sample_id, 1):
        features = extract_features_v6(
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

    assert len(X) == 1331
    assert np.isfinite(X).all()

    np.savez_compressed(
        OUTPUT / "train_features.npz",
        X=X,
        feature_names=frame.columns.to_numpy(dtype=str),
        sample_ids=meta.sample_id.to_numpy(dtype=str),
    )

    print("\n=== V6 EXTRACTION SUMMARY ===")
    print("Feature matrix:", X.shape)
    print("Non-finite values:", (~np.isfinite(X)).sum())
    print("Test data accessed: No")
    print(
        f"Elapsed seconds: "
        f"{time.perf_counter()-start:.2f}"
    )
    print("PASS: V6 feature extraction completed.")


if __name__ == "__main__":
    main()
