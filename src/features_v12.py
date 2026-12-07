"""EchoGuard V12: range-resolved temporal morphology."""

import time
import numpy as np
import pandas as pd

from scipy.fft import fft
from scipy.signal import sosfiltfilt, stft

from src.features_v2 import (
    ROOT, DATA, NTS, PRF,
    WAVELENGTH, RANGE_RESOLUTION,
    MTI_FILTER, EPS, summarize,
)

from src.features_v8 import (
    resize_spectrogram,
    shape_descriptors,
)

DEST = ROOT / "outputs/features_v12"

OFFSETS = np.arange(-8, 9)

ZONES = {
    "near": OFFSETS < -1,
    "central": np.abs(OFFSETS) <= 1,
    "far": OFFSETS > 1,
}


def resize_map(image, size=48):

    old_t = np.linspace(0, 1, image.shape[1])
    new_t = np.linspace(0, 1, size)

    time_resized = np.stack([
        np.interp(new_t, old_t, row)
        for row in image
    ])

    old_r = np.linspace(0, 1, image.shape[0])
    new_r = np.linspace(0, 1, size)

    return np.stack([
        np.interp(
            new_r, old_r,
            time_resized[:, j],
        )
        for j in range(size)
    ], axis=1)


def log_image(image, peak, floor_db=50):

    relative = np.maximum(image, 0) / (
        peak + EPS
    )

    return np.clip(
        (
            10 * np.log10(relative + EPS)
            + floor_db
        ) / floor_db,
        0, 1,
    )


def extract_range_features(path):

    signal = np.load(
        path, allow_pickle=False
    )

    assert signal.ndim == 1
    assert signal.dtype == np.complex64
    assert signal.size % NTS == 0
    assert np.isfinite(signal).all()

    mat = signal.reshape(-1, NTS)

    rt = fft(
        mat, axis=1
    )[:, :NTS // 2]

    # Remove static clutter.
    rt = sosfiltfilt(
        MTI_FILTER, rt, axis=0
    )

    range_energy = np.mean(
        np.abs(rt) ** 2, axis=0
    )

    # Dominant moving range bin.
    # This is calculated independently per recording.
    anchor = int(
        np.argmax(range_energy[1:]) + 1
    )

    indices = anchor + OFFSETS

    valid = (
        (indices >= 1)
        & (indices < rt.shape[1])
    )

    slow = np.zeros(
        (len(OFFSETS), len(mat)),
        dtype=rt.dtype,
    )

    slow[valid] = rt[:, indices[valid]].T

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

    # Shape: relative range x Doppler x time.
    power = np.abs(z) ** 2

    power = np.fft.fftshift(
        power, axes=1
    )

    velocity = (
        np.fft.fftshift(f)
        * WAVELENGTH / 2
    )

    power /= power.max() + EPS

    assert power.shape[0] == 17
    assert np.isfinite(power).all()

    # Activity-aligned crop.
    energy = power.sum(axis=(0, 1))

    activity = np.maximum(
        energy - np.percentile(energy, 20),
        0,
    )

    if activity.sum() <= EPS:
        activity = energy.copy()

    if activity.sum() > EPS:

        cumulative = np.cumsum(activity)

        lo = int(np.searchsorted(
            cumulative,
            0.03 * cumulative[-1],
        ))

        hi = int(np.searchsorted(
            cumulative,
            0.97 * cumulative[-1],
        ))

        lo = min(lo, len(t) - 1)
        hi = min(max(lo, hi), len(t) - 1)

        power = power[:, :, lo:hi + 1]

    # ==================================================
    # BLOCK A: range-time morphology and trajectories.
    # ==================================================

    range_time = power.sum(axis=1)

    range_image = resize_map(
        range_time
    )

    out = shape_descriptors(
        log_image(
            range_image,
            range_image.max(),
        ),
        "range_time",
    )

    frame_energy = range_time.sum(axis=0)

    weights = range_time / (
        frame_energy[None, :] + EPS
    )

    relative_range = (
        OFFSETS * RANGE_RESOLUTION
    )

    centroid = (
        weights
        * relative_range[:, None]
    ).sum(axis=0)

    spread = np.sqrt(np.maximum(
        (
            weights
            * (
                relative_range[:, None]
                - centroid[None, :]
            ) ** 2
        ).sum(axis=0),
        0,
    ))

    energy_profile = frame_energy / (
        frame_energy.max() + EPS
    )

    trajectories = {
        "range_centroid": centroid,
        "range_spread": spread,
        "relative_energy": energy_profile,
    }

    for name, mask in ZONES.items():

        trajectories[
            f"{name}_energy_share"
        ] = weights[mask].sum(axis=0)

    for name, values in trajectories.items():

        summarize(
            out,
            f"trajectory_{name}",
            values,
        )

    range_count = len(out)

    # ==================================================
    # BLOCK B: spatially resolved Doppler morphology.
    # ==================================================

    zone_maps = {}

    for name, mask in ZONES.items():

        zone_power = power[
            mask
        ].sum(axis=0)

        zone_maps[name] = resize_spectrogram(
            zone_power,
            velocity,
        )

    # Shared normalization preserves relative
    # intensity differences between range zones.
    shared_peak = max(
        image.max()
        for image in zone_maps.values()
    )

    for name, image in zone_maps.items():

        descriptors = shape_descriptors(
            log_image(image, shared_peak),
            f"zone_{name}",
        )

        out.update(descriptors)

    values = np.asarray(
        list(out.values()),
        dtype=np.float32,
    )

    assert np.isfinite(values).all()

    return out, range_count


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
    range_count = None

    print("=== ECHOGUARD V12 RANGE EXTRACTION ===")

    for i, sample_id in enumerate(
        meta.sample_id, 1
    ):

        features, count = extract_range_features(
            DATA / "train/radar"
            / f"{sample_id}.npy"
        )

        if names is None:

            names = list(features)
            range_count = count

        assert list(features) == names
        assert count == range_count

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
    assert X.shape[1] == len(names)
    assert np.isfinite(X).all()

    np.savez_compressed(
        DEST / "train_features.npz",
        X=X,
        X_range=X[:, :range_count],
        range_count=range_count,
        feature_names=np.asarray(names),
        sample_ids=meta.sample_id.to_numpy(
            dtype=str
        ),
    )

    print("\n=== V12 EXTRACTION SUMMARY ===")
    print("Range-only matrix:", X[:, :range_count].shape)
    print("Full range-Doppler matrix:", X.shape)
    print("Range zones:", len(ZONES))
    print("Non-finite values: 0")
    print("Test data accessed: No")
    print(
        f"Elapsed seconds: "
        f"{time.perf_counter()-start:.2f}"
    )
    print("PASS: V12 range extraction completed.")


if __name__ == "__main__":
    main()
