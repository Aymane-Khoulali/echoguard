"""EchoGuard V23: absolute-time motion episode descriptors."""

import time
import numpy as np
import pandas as pd

from scipy.fft import fft
from scipy.signal import sosfiltfilt, stft, find_peaks
from scipy.ndimage import gaussian_filter1d

from src.features_v2 import (
    ROOT, DATA, NTS, PRF,
    WAVELENGTH, MTI_FILTER, EPS,
)

DEST = ROOT / "outputs/features_v23"

WINDOW = 256
HOP = 32
DT = HOP / PRF

THRESHOLDS = (0.10, 0.25, 0.50)


def runs(mask):

    changes = np.diff(
        np.pad(mask.astype(int), (1, 1))
    )

    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)

    assert len(starts) == len(ends)

    return starts, ends


def describe_envelope(out, prefix, values):

    values = np.maximum(values, 0)

    n = len(values)
    assert n >= 1

    duration = n * DT
    peak = values.max()

    x = values / (peak + EPS)

    x = gaussian_filter1d(
        x, sigma=2.0, mode="nearest"
    )

    x /= x.max() + EPS

    out[f"{prefix}_relative_peak"] = float(peak)
    out[f"{prefix}_mean"] = float(x.mean())
    out[f"{prefix}_std"] = float(x.std())

    out[f"{prefix}_integral_s"] = float(
        x.sum() * DT
    )

    out[f"{prefix}_variation"] = float(
        np.abs(np.diff(x)).sum()
    )

    quantiles = [
        0.05, 0.10, 0.25,
        0.50, 0.75, 0.90, 0.95,
    ]

    if x.sum() > EPS:

        cumulative = np.cumsum(x)
        cumulative /= cumulative[-1]

        times = np.interp(
            quantiles,
            cumulative,
            np.arange(n) * DT,
        )

    else:
        times = np.zeros(len(quantiles))

    for q, t in zip(quantiles, times):

        key = f"{prefix}_q{int(q*100)}"

        out[f"{key}_s"] = float(t)
        out[f"{key}_relative"] = float(
            t / max(duration, DT)
        )

    out[f"{prefix}_central_energy_duration_s"] = (
        float(times[-1] - times[0])
    )

    peaks, properties = find_peaks(
        x,
        prominence=0.08,
        distance=max(1, round(0.25 / DT)),
    )

    out[f"{prefix}_peak_count"] = len(peaks)
    out[f"{prefix}_peak_rate"] = len(peaks) / duration

    prominence = properties["prominences"]

    out[f"{prefix}_mean_prominence"] = (
        float(prominence.mean())
        if len(prominence) else 0.0
    )

    out[f"{prefix}_max_prominence"] = (
        float(prominence.max())
        if len(prominence) else 0.0
    )

    gaps = np.diff(peaks) * DT

    out[f"{prefix}_mean_peak_gap_s"] = (
        float(gaps.mean()) if len(gaps) else 0.0
    )

    out[f"{prefix}_max_peak_gap_s"] = (
        float(gaps.max()) if len(gaps) else 0.0
    )

    out[f"{prefix}_peak_span_s"] = (
        float((peaks[-1] - peaks[0]) * DT)
        if len(peaks) >= 2 else 0.0
    )

    for threshold in THRESHOLDS:

        key = f"{prefix}_thr_{int(threshold*100)}"

        active = x >= threshold

        starts, ends = runs(active)
        lengths = (ends - starts) * DT

        out[f"{key}_count"] = len(lengths)
        out[f"{key}_total_s"] = float(active.sum()*DT)
        out[f"{key}_fraction"] = float(active.mean())

        out[f"{key}_mean_s"] = (
            float(lengths.mean())
            if len(lengths) else 0.0
        )

        out[f"{key}_max_s"] = (
            float(lengths.max())
            if len(lengths) else 0.0
        )

        qs, qe = runs(~active)

        internal = (qs > 0) & (qe < n)

        quiet = (
            qe[internal] - qs[internal]
        ) * DT

        out[f"{key}_internal_quiet_count"] = len(quiet)

        out[f"{key}_internal_quiet_total_s"] = (
            float(quiet.sum())
        )

        out[f"{key}_internal_quiet_max_s"] = (
            float(quiet.max())
            if len(quiet) else 0.0
        )


def extract_duration_features(path):

    signal = np.load(path, allow_pickle=False)

    assert signal.ndim == 1
    assert signal.dtype == np.complex64
    assert signal.size % NTS == 0
    assert np.isfinite(signal).all()

    mat = signal.reshape(-1, NTS)

    rt = fft(mat, axis=1)[:, :NTS // 2]

    rt = sosfiltfilt(
        MTI_FILTER, rt, axis=0
    )

    range_energy = np.mean(
        np.abs(rt) ** 2, axis=0
    )

    selected = (
        np.argsort(range_energy[1:])[-8:] + 1
    )

    slow = rt[:, selected].T

    assert slow.shape[1] >= WINDOW

    f, t, z = stft(
        slow,
        fs=PRF,
        window="hann",
        nperseg=WINDOW,
        noverlap=WINDOW-HOP,
        nfft=512,
        return_onesided=False,
        boundary=None,
        padded=False,
        axis=-1,
    )

    power = np.sum(np.abs(z)**2, axis=0)

    velocity = f * WAVELENGTH / 2
    speed = np.abs(velocity)

    total = power.sum(axis=0)

    activity = np.maximum(
        total - np.percentile(total, 20), 0
    )

    if activity.sum() <= EPS:
        activity = total.copy()

    scale = activity.max() + EPS

    if activity.sum() > EPS:

        cumulative = np.cumsum(activity)
        cumulative /= cumulative[-1]

        lo = int(np.searchsorted(cumulative, .03))
        hi = int(np.searchsorted(cumulative, .97)) + 1

    else:
        lo, hi = 0, len(total)

    lo = min(lo, len(total)-1)
    hi = min(max(hi, lo+1), len(total))

    out = {
        "recording_duration_s": len(mat) / PRF,
        "active_duration_s": (hi-lo)*DT,
        "active_fraction": (hi-lo)/len(total),
        "activity_start_s": float(t[lo]),
        "activity_end_s": float(t[hi-1]),
        "leading_duration_s": lo*DT,
        "trailing_duration_s": (len(total)-hi)*DT,
    }

    masks = {
        "slow": speed < 0.25,
        "medium": (speed >= 0.25) & (speed < 0.80),
        "fast": speed >= 0.80,
        "positive": velocity > 0,
        "negative": velocity < 0,
    }

    envelopes = {
        "total": activity / scale,
    }

    for name, mask in masks.items():

        values = power[mask].sum(axis=0)

        values = np.maximum(
            values - np.percentile(values, 20),
            0,
        )

        envelopes[name] = values / scale

        out[f"{name}_energy_share"] = float(
            power[mask].sum() / (power.sum() + EPS)
        )

    for name, values in envelopes.items():

        describe_envelope(
            out,
            f"active_{name}",
            values[lo:hi],
        )

    describe_envelope(
        out,
        "full_total",
        envelopes["total"],
    )

    assert np.isfinite(list(out.values())).all()

    return out


def main():

    start = time.perf_counter()

    DEST.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(
        DATA / "train/metadata.csv"
    )

    rows = []
    names = None

    print("=== ECHOGUARD V23 DURATION EXTRACTION ===")

    for i, sample_id in enumerate(meta.sample_id, 1):

        features = extract_duration_features(
            DATA / "train/radar" / f"{sample_id}.npy"
        )

        if names is None:
            names = list(features)

        assert list(features) == names

        rows.append(list(features.values()))

        if i % 100 == 0 or i == len(meta):
            print(
                f"[{i}/{len(meta)}] processed",
                flush=True,
            )

    X = np.asarray(rows, dtype=np.float32)

    assert X.shape[0] == 1331
    assert X.shape[1] == len(names)
    assert np.isfinite(X).all()

    np.savez_compressed(
        DEST / "train_features.npz",
        X=X,
        feature_names=np.asarray(names),
        sample_ids=meta.sample_id.to_numpy(dtype=str),
    )

    print("\n=== V23 EXTRACTION SUMMARY ===")
    print("Duration feature matrix:", X.shape)
    print("Temporal resolution:", DT, "seconds")
    print("Non-finite values: 0")
    print("Test data accessed: No")
    print("Elapsed seconds:", time.perf_counter()-start)
    print("PASS: V23 duration extraction completed.")


if __name__ == "__main__":
    main()
