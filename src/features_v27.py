"""EchoGuard V27: adaptive clutter suppression.

Scientific references:
https://doi.org/10.1049/joe.2019.0560
https://doi.org/10.1049/sil2.12060

Independent classical signal-processing adaptation.
"""

import time
import numpy as np
import pandas as pd

from scipy.fft import fft, dctn
from scipy.signal import butter, sosfiltfilt, stft
from scipy.ndimage import gaussian_filter1d

from src.features_v2 import (
    ROOT, DATA, NTS, PRF,
    WAVELENGTH, MTI_FILTER,
)

DEST = ROOT / "outputs/features_v27"

EPS = 1e-12
HOP = 32
WINDOWS = (256, 1024)

LOW_MTI = butter(
    4,
    0.75,
    btype="highpass",
    fs=PRF,
    output="sos",
)

METHODS = ("standard", "low", "adaptive")

VELOCITY_EDGES = np.array([
    -np.inf, -1.5, -0.8, -0.4,
    -0.2, -0.1, -0.05, -0.02,
    0.02,
    0.05, 0.1, 0.2, 0.4,
    0.8, 1.5, np.inf,
])


def motion_maps(rt):

    standard = sosfiltfilt(
        MTI_FILTER, rt, axis=0
    )

    low = sosfiltfilt(
        LOW_MTI, rt, axis=0
    )

    # Shared range support for controlled comparison.
    energy = np.mean(
        np.abs(standard)**2,
        axis=0,
    )

    selected = (
        np.argsort(energy[1:])[-8:] + 1
    )

    reference = standard[:, selected]

    activity = np.sum(
        np.abs(reference)**2,
        axis=1,
    )

    activity = gaussian_filter1d(
        activity,
        sigma=0.10*PRF,
        mode="nearest",
    )

    # Quiet does not necessarily mean stationary.
    # This is a recording-local background estimate.

    quiet = activity <= np.quantile(
        activity, 0.20
    )

    assert quiet.any()

    raw = rt[:, selected]

    background = (
        np.median(raw[quiet].real, axis=0)
        + 1j*np.median(raw[quiet].imag, axis=0)
    )

    adaptive = raw-background[None, :]

    result = {
        "standard": reference.T,
        "low": low[:, selected].T,
        "adaptive": adaptive.T,
    }

    for matrix in result.values():
        assert np.isfinite(matrix).all()

    return result


def spectrogram(slow, window):

    assert slow.shape[1] >= window

    f, t, z = stft(
        slow,
        fs=PRF,
        window="hann",
        nperseg=window,
        noverlap=window-HOP,
        nfft=1024,
        return_onesided=False,
        boundary=None,
        padded=False,
        axis=-1,
    )

    power = np.sum(
        np.abs(z)**2,
        axis=0,
    )

    velocity = f*WAVELENGTH/2

    order = np.argsort(velocity)

    power = power[order]
    velocity = velocity[order]

    # Identical recording-local spectral
    # background subtraction for all methods.

    floor = np.quantile(
        power, 0.15,
        axis=1,
        keepdims=True,
    )

    power = np.maximum(
        power-floor, 0
    )

    return velocity, t, power


def active_bounds(power):

    energy = power.sum(axis=0)

    if energy.sum() <= EPS:
        return 0, len(energy)

    cumulative = np.cumsum(energy)
    cumulative /= cumulative[-1]

    lo = int(np.searchsorted(
        cumulative, 0.03
    ))

    hi = int(np.searchsorted(
        cumulative, 0.97
    ))+1

    lo = min(lo, len(energy)-1)

    hi = min(
        max(hi, lo+1),
        len(energy),
    )

    return lo, hi


def summary(out, prefix, x):

    x = np.asarray(x)

    out[f"{prefix}_mean"] = float(x.mean())
    out[f"{prefix}_std"] = float(x.std())
    out[f"{prefix}_q10"] = float(np.quantile(x, .1))
    out[f"{prefix}_q50"] = float(np.quantile(x, .5))
    out[f"{prefix}_q90"] = float(np.quantile(x, .9))

    out[f"{prefix}_variation"] = (
        float(np.abs(np.diff(x)).mean())
        if len(x) > 1 else 0.0
    )

    for i, phase in enumerate(
        np.array_split(x, 4)
    ):

        out[f"{prefix}_phase{i}"] = (
            float(phase.mean())
            if len(phase) else 0.0
        )


def image_features(out, prefix, power, velocity, limit):

    grid = np.linspace(
        -limit, limit, 48
    )

    image = np.stack([
        np.interp(
            grid,
            velocity,
            power[:, t],
            left=0.0,
            right=0.0,
        )
        for t in range(power.shape[1])
    ], axis=1)

    old_t = np.linspace(
        0, 1, image.shape[1]
    )

    new_t = np.linspace(0, 1, 48)

    image = np.stack([
        np.interp(new_t, old_t, row)
        for row in image
    ])

    image /= image.max()+EPS

    image = (
        np.clip(
            10*np.log10(image+EPS),
            -45, 0,
        )+45
    )/45

    # Local time-frequency structure.
    pooled = image.reshape(
        12, 4, 12, 4
    ).mean(axis=(1, 3))

    for i, value in enumerate(pooled.ravel()):

        out[f"{prefix}_pool{i}"] = float(value)

    # Low-frequency morphology.
    coefficients = dctn(
        image,
        norm="ortho",
    )[:8, :8]

    for i, value in enumerate(
        coefficients.ravel()
    ):

        out[f"{prefix}_dct{i}"] = float(value)


def describe_motion(power, velocity, prefix):

    out = {}

    power = power/(power.max()+EPS)

    total = power.sum(axis=0)

    weights = power/(total[None, :]+EPS)

    signed = (
        velocity[:, None]*weights
    ).sum(axis=0)

    speed = (
        np.abs(velocity[:, None])*weights
    ).sum(axis=0)

    summary(
        out, f"{prefix}_signed", signed
    )

    summary(
        out, f"{prefix}_speed", speed
    )

    summary(
        out,
        f"{prefix}_energy",
        total/(total.max()+EPS),
    )

    for i, (lo, hi) in enumerate(
        zip(VELOCITY_EDGES[:-1],
            VELOCITY_EDGES[1:])
    ):

        mask = (
            (velocity >= lo)
            & (velocity < hi)
        )

        band = power[mask].sum(axis=0)

        share = band/(total+EPS)

        summary(
            out,
            f"{prefix}_band{i}",
            share,
        )

        out[f"{prefix}_band{i}_global"] = float(
            band.sum()/(power.sum()+EPS)
        )

    for limit, name in [
        (0.6, "slow"),
        (3.2, "wide"),
    ]:

        image_features(
            out,
            f"{prefix}_{name}",
            power,
            velocity,
            limit,
        )

    assert np.isfinite(
        list(out.values())
    ).all()

    return out


def extract_v27(path):

    raw = np.load(
        path, allow_pickle=False
    )

    assert raw.ndim == 1
    assert raw.dtype == np.complex64
    assert raw.size % NTS == 0
    assert np.isfinite(raw).all()

    rt = fft(
        raw.reshape(-1, NTS),
        axis=1,
    )[:, :NTS//2]

    maps = motion_maps(rt)

    result = {
        name: {} for name in METHODS
    }

    for window in WINDOWS:

        velocity, t, reference = spectrogram(
            maps["standard"], window
        )

        # Same active interval for every method.
        lo, hi = active_bounds(reference)

        for name in METHODS:

            if name == "standard":
                power = reference

            else:
                v, tt, power = spectrogram(
                    maps[name], window
                )

                assert np.array_equal(v, velocity)
                assert np.array_equal(tt, t)

            features = describe_motion(
                power[:, lo:hi],
                velocity,
                f"w{window}",
            )

            result[name].update(features)

    return result


def main():

    start = time.perf_counter()

    DEST.mkdir(
        parents=True, exist_ok=True
    )

    meta = pd.read_csv(
        DATA / "train/metadata.csv"
    )

    rows = {
        name: [] for name in METHODS
    }

    names = None

    print("=== ECHOGUARD V27 EXTRACTION ===")

    for i, sample_id in enumerate(
        meta.sample_id, 1
    ):

        result = extract_v27(
            DATA / "train/radar"
            / f"{sample_id}.npy"
        )

        if names is None:
            names = list(result["standard"])

        for method in METHODS:

            features = result[method]

            assert list(features) == names

            rows[method].append(
                list(features.values())
            )

        if i % 100 == 0 or i == len(meta):

            print(
                f"[{i}/{len(meta)}] processed",
                flush=True,
            )

    arrays = {
        name: np.asarray(
            rows[name], dtype=np.float32
        )
        for name in METHODS
    }

    for name, X in arrays.items():

        assert X.shape == (1331, 1222)
        assert np.isfinite(X).all()

        print(name, X.shape)

    np.savez_compressed(
        DEST / "train_features.npz",
        sample_ids=meta.sample_id.to_numpy(dtype=str),
        feature_names=np.asarray(names),
        **arrays,
    )

    print("\n=== V27 EXTRACTION SUMMARY ===")
    print("Preprocessing methods:", METHODS)
    print("Features per method:", len(names))
    print("Identical feature schemas: YES")
    print("Shared range support: YES")
    print("Shared active interval: YES")
    print("Non-finite values: 0")
    print("Test data accessed: No")
    print("Elapsed seconds:", time.perf_counter()-start)
    print("PASS: V27 extraction completed.")


if __name__ == "__main__":
    main()
