"""EchoGuard V38: velocity-normalized Doppler morphology."""

import time
import numpy as np
import pandas as pd

from scipy.fft import fft
from scipy.signal import sosfiltfilt, stft

from src.features_v2 import (
    ROOT, DATA, NTS, PRF,
    WAVELENGTH, MTI_FILTER,
)

from src.features_v27 import LOW_MTI

DEST = ROOT / "outputs/features_v38"

EPS = 1e-12

EDGES = np.array([
    -np.inf, -2, -1.4, -1,
    -.7, -.45, -.25, -.12,
    0,
    .12, .25, .45, .7,
    1, 1.4, 2, np.inf,
])


def weighted_speed_quantile(v, p, q):

    speed = np.abs(v)
    energy = p.sum(axis=1)

    order = np.argsort(speed)

    cumulative = np.cumsum(energy[order])

    if cumulative[-1] <= EPS:
        return 0.0

    cumulative /= cumulative[-1]

    return float(np.interp(
        q, cumulative, speed[order]
    ))


def describe(v, p):

    # Sixteen signed velocity bands.
    # Preserve both the shape of each motion
    # phase and its relative energy.

    bands = np.searchsorted(
        EDGES, v, side="right"
    ) - 1

    bands = np.clip(bands, 0, 15)

    H = np.zeros(
        (16, p.shape[1]),
        dtype=np.float64,
    )

    for band in range(16):

        H[band] = p[
            bands == band
        ].sum(axis=0)

    # Interpolate to a fixed relative time axis.
    # This excludes explicit recording duration.

    original_time = np.linspace(
        0, 1, H.shape[1]
    )

    target_time = np.linspace(
        0, 1, 32
    )

    H = np.stack([
        np.interp(
            target_time,
            original_time,
            row,
        )
        for row in H
    ])

    # Eight temporal phases.
    phase_energy = H.reshape(
        16, 8, 4
    ).sum(axis=2).T

    global_view = phase_energy / (
        phase_energy.sum()+EPS
    )

    local_view = phase_energy / (
        phase_energy.sum(
            axis=1, keepdims=True
        )+EPS
    )

    result = np.concatenate([
        np.sqrt(global_view).ravel(),
        np.sqrt(local_view).ravel(),
    ])

    assert result.shape == (256,)
    assert np.isfinite(result).all()

    return result.astype(np.float32)


def extract_v38(path):

    raw = np.load(
        path, allow_pickle=False
    )

    assert raw.ndim == 1
    assert raw.size % NTS == 0
    assert np.isfinite(raw).all()

    iq = raw.reshape(-1, NTS)

    rt = fft(
        iq, axis=1
    )[:, :NTS//2]

    # Use standard MTI to identify motion-rich bins.
    standard = sosfiltfilt(
        MTI_FILTER, rt, axis=0
    )

    range_energy = (
        np.abs(standard)**2
    ).mean(axis=0)

    selected = np.sort(
        np.argsort(range_energy[1:])[-8:]+1
    )

    # Preserve slower motion for the representation.
    moving = sosfiltfilt(
        LOW_MTI, rt[:, selected],
        axis=0,
    )

    f, t, z = stft(
        moving.T,
        fs=PRF,
        window="hann",
        nperseg=512,
        noverlap=480,
        nfft=1024,
        return_onesided=False,
        boundary=None,
        padded=False,
        axis=-1,
    )

    velocity = f*WAVELENGTH/2

    order = np.argsort(velocity)

    velocity = velocity[order]

    p = np.sum(
        np.abs(z)**2,
        axis=0,
    )[order]

    p = np.maximum(
        p-np.quantile(
            p, .15, axis=1,
            keepdims=True,
        ),
        0,
    )

    energy = p.sum(axis=0)

    assert energy.sum() > EPS

    cumulative = np.cumsum(energy)
    cumulative /= cumulative[-1]

    lo = min(
        np.searchsorted(cumulative, .03),
        p.shape[1]-1,
    )

    hi = min(
        max(
            np.searchsorted(cumulative, .97)+1,
            lo+1,
        ),
        p.shape[1],
    )

    p = p[:, lo:hi]

    scale = max(
        weighted_speed_quantile(
            velocity, p, .90
        ),
        .05,
    )

    absolute = describe(
        velocity, p
    )

    normalized = describe(
        velocity/scale, p
    )

    return absolute, normalized, scale


def main():

    start = time.perf_counter()

    DEST.mkdir(
        parents=True, exist_ok=True
    )

    meta = pd.read_csv(
        DATA/"train/metadata.csv",
        dtype={"sample_id": str},
    )

    assert len(meta) == 1331
    assert meta.sample_id.is_unique

    absolute = []
    normalized = []
    scales = []

    print("=== ECHOGUARD V38 FEATURE EXTRACTION ===")

    for i, sid in enumerate(
        meta.sample_id, 1
    ):

        a, n, scale = extract_v38(
            DATA/"train/radar"/f"{sid}.npy"
        )

        absolute.append(a)
        normalized.append(n)
        scales.append(scale)

        if i % 100 == 0 or i == len(meta):

            print(
                f"[{i}/{len(meta)}] extracted",
                flush=True,
            )

    A = np.stack(absolute)
    N = np.stack(normalized)

    assert A.shape == (1331, 256)
    assert N.shape == (1331, 256)

    feature_names = np.array([
        f"{view}_phase{phase}_band{band}"
        for view in ["global", "local"]
        for phase in range(8)
        for band in range(16)
    ])

    np.savez_compressed(
        DEST/"train_features.npz",
        sample_ids=meta.sample_id.to_numpy(dtype=str),
        X_absolute=A,
        X_normalized=N,
        feature_names=feature_names,
        speed_scale=np.asarray(scales),
    )

    meta["speed_scale"] = scales

    print("\n=== VELOCITY SCALE BY CLASS ===")

    print(
        meta.groupby("label")
        .speed_scale.agg([
            "min", "median", "max"
        ]).round(4).to_string()
    )

    print("\n=== FINAL VERIFICATION ===")
    print("Absolute features:", A.shape)
    print("Normalized features:", N.shape)
    print("Test data accessed: No")
    print("External data: No")
    print("Elapsed seconds:", time.perf_counter()-start)
    print("PASS: V38 extraction completed.")


if __name__ == "__main__":
    main()
