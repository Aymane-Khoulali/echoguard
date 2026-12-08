"""EchoGuard V26: literature-inspired radar modulation features.

References:
- https://doi.org/10.1049/iet-rsn.2015.0113
- https://doi.org/10.1049/iet-rsn.2015.0084
- https://doi.org/10.3390/rs12142237

Independent adaptations using provided recordings only.
"""

import time
import numpy as np
import pandas as pd

from scipy.fft import fft, fft2, ifft2, rfft, rfftfreq
from scipy.signal import sosfiltfilt, stft
from scipy.ndimage import gaussian_filter1d

from src.features_v2 import (
    ROOT, DATA, NTS, PRF,
    WAVELENGTH, MTI_FILTER,
)

DEST = ROOT / "outputs/features_v26"

EPS = 1e-12
SIZE = 64
HOP = 32

WINDOWS = (128, 512)

CADENCE_BANDS = [
    (0.0, 0.5),
    (0.5, 1.0),
    (1.0, 2.0),
    (2.0, 4.0),
    (4.0, 8.0),
    (8.0, 16.0),
]


def log_gabor_bank():

    f = np.fft.fftfreq(SIZE)

    fx, fy = np.meshgrid(f, f)

    radius = np.sqrt(fx**2 + fy**2)

    angle = np.arctan2(fy, fx)

    safe_radius = radius.copy()
    safe_radius[0, 0] = 1.0

    bank = []

    for scale, frequency in enumerate(
        [0.06, 0.12, 0.24]
    ):

        radial = np.exp(
            -np.log(
                safe_radius / frequency
            )**2 / (2*np.log(0.55)**2)
        )

        radial[0, 0] = 0.0

        for orientation in range(6):

            theta = orientation*np.pi/6

            # Orientation modulo pi.
            delta = (
                (angle-theta+np.pi/2)
                % np.pi
            ) - np.pi/2

            angular = np.exp(
                -(delta**2)/(2*(np.pi/12)**2)
            )

            kernel = radial*angular

            kernel /= np.sqrt(
                np.sum(kernel**2)
            ) + EPS

            bank.append(
                (scale, orientation, kernel)
            )

    return bank


FILTERS = log_gabor_bank()


def describe(out, prefix, x):

    x = np.asarray(x)

    out[f"{prefix}_mean"] = float(x.mean())
    out[f"{prefix}_std"] = float(x.std())
    out[f"{prefix}_median"] = float(np.median(x))
    out[f"{prefix}_q90"] = float(np.quantile(x, .9))
    out[f"{prefix}_rms"] = float(np.sqrt(
        np.mean(x**2)
    ))


def resize_image(power, velocity, relative=False):

    target_v = np.linspace(-3.2, 3.2, SIZE)

    energy = power.sum(axis=0)

    center = (
        velocity[:, None]*power
    ).sum(axis=0)/(energy+EPS)

    center = gaussian_filter1d(
        center, sigma=2, mode="nearest"
    )

    # This is an energy centroid, not a
    # verified anatomical torso estimate.

    result = np.empty(
        (SIZE, power.shape[1])
    )

    for t in range(power.shape[1]):

        offset = center[t] if relative else 0.0

        result[:, t] = np.interp(
            target_v + offset,
            velocity,
            power[:, t],
            left=0.0,
            right=0.0,
        )

    old_t = np.linspace(
        0, 1, result.shape[1]
    )

    new_t = np.linspace(0, 1, SIZE)

    result = np.stack([
        np.interp(new_t, old_t, row)
        for row in result
    ])

    result /= result.max()+EPS

    image = np.clip(
        10*np.log10(result+EPS),
        -45, 0,
    )

    return (image+45)/45


def gabor_features(out, prefix, image):

    assert image.shape == (SIZE, SIZE)

    # Taper edges to limit FFT wraparound artifacts.
    taper = np.outer(
        np.hanning(SIZE),
        np.hanning(SIZE),
    )

    centered = (
        image-image.mean()
    ) * taper

    spectrum = fft2(centered)

    for scale, orientation, kernel in FILTERS:

        response = np.abs(
            ifft2(spectrum*kernel)
        )

        key = f"{prefix}_s{scale}_o{orientation}"

        describe(out, key, response)

        # Four spatial quadrants.
        for i in range(2):
            for j in range(2):

                patch = response[
                    i*32:(i+1)*32,
                    j*32:(j+1)*32,
                ]

                out[f"{key}_q{i}{j}"] = float(
                    np.sqrt(np.mean(patch**2))
                )


def cadence_features(out, prefix, power, velocity):

    # Fixed physical velocity bands.
    edges = np.array([
        -np.inf, -2.0, -1.4, -1.0,
        -0.7, -0.45, -0.25, -0.12,
        0.0,
        0.12, 0.25, 0.45, 0.7,
        1.0, 1.4, 2.0, np.inf,
    ])

    envelopes = []

    for low, high in zip(edges[:-1], edges[1:]):

        mask = (
            (velocity >= low)
            & (velocity < high)
        )

        envelopes.append(
            power[mask].sum(axis=0)
        )

    E = np.asarray(envelopes)

    E /= E.max()+EPS

    # Retain a signed and an unsigned view.
    folded = E[:8][::-1] + E[8:]

    for view, matrix in [
        ("signed", E),
        ("unsigned", folded),
    ]:

        n = matrix.shape[1]

        matrix = np.sqrt(
            np.maximum(matrix, 0)
        )

        matrix -= matrix.mean(
            axis=1, keepdims=True
        )

        matrix *= np.hanning(n)[None, :]

        # Zero padding standardizes sampling of
        # the modulation spectrum, not resolution.
        nfft = max(
            256,
            2**int(np.ceil(np.log2(n))),
        )

        C = np.abs(
            rfft(matrix, n=nfft, axis=1)
        )**2

        frequency = rfftfreq(
            nfft, d=HOP/PRF
        )

        total = C.sum()+EPS

        for i, row in enumerate(C):

            key = f"{prefix}_{view}_v{i}"

            out[f"{key}_share"] = float(
                row.sum()/total
            )

            normalized = row/(row.sum()+EPS)

            out[f"{key}_centroid"] = float(
                np.sum(frequency*normalized)
            )

            out[f"{key}_entropy"] = float(
                -np.sum(
                    normalized*np.log(
                        normalized+EPS
                    )
                )
            )

            for j, (lo, hi) in enumerate(
                CADENCE_BANDS
            ):

                mask = (
                    (frequency >= lo)
                    & (frequency < hi)
                )

                out[f"{key}_band{j}"] = float(
                    row[mask].sum()/total
                )


def svd_features(out, prefix, image):

    singular = np.linalg.svd(
        image,
        compute_uv=False,
    )

    energy = singular**2

    energy /= energy.sum()+EPS

    for i in range(12):

        out[f"{prefix}_sv{i}"] = float(
            energy[i]
        )

    for k in (1, 2, 4, 8, 16):

        out[f"{prefix}_top{k}"] = float(
            energy[:k].sum()
        )

    entropy = -np.sum(
        energy*np.log(energy+EPS)
    )

    out[f"{prefix}_entropy"] = float(entropy)

    out[f"{prefix}_effective_rank"] = float(
        np.exp(entropy)
    )


def extract_v26(path):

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
    )[:, :NTS//2]

    rt = sosfiltfilt(
        MTI_FILTER, rt, axis=0
    )

    energy = np.mean(
        np.abs(rt)**2, axis=0
    )

    selected = (
        np.argsort(energy[1:])[-8:]+1
    )

    slow = rt[:, selected].T

    gabor = {}
    modulation = {}

    for window in WINDOWS:

        assert slow.shape[1] >= window

        f, _, z = stft(
            slow,
            fs=PRF,
            window="hann",
            nperseg=window,
            noverlap=window-HOP,
            nfft=512,
            return_onesided=False,
            boundary=None,
            padded=False,
            axis=-1,
        )

        power = np.sum(
            np.abs(z)**2, axis=0
        )

        velocity = f*WAVELENGTH/2

        order = np.argsort(velocity)

        velocity = velocity[order]
        power = power[order]

        # Recording-local noise-floor estimate.
        floor = np.percentile(
            power, 15, axis=1,
            keepdims=True,
        )

        power = np.maximum(power-floor, 0)

        activity = power.sum(axis=0)

        if activity.sum() > EPS:

            cumulative = np.cumsum(activity)
            cumulative /= cumulative[-1]

            lo = int(np.searchsorted(
                cumulative, .03
            ))

            hi = int(np.searchsorted(
                cumulative, .97
            ))+1

        else:
            lo, hi = 0, len(activity)

        lo = min(lo, len(activity)-1)
        hi = min(
            max(hi, lo+1), len(activity)
        )

        active = power[:, lo:hi]

        prefix = f"w{window}"

        cadence_features(
            modulation,
            prefix,
            active,
            velocity,
        )

        for name, relative in [
            ("absolute", False),
            ("relative", True),
        ]:

            image = resize_image(
                active,
                velocity,
                relative=relative,
            )

            key = f"{prefix}_{name}"

            gabor_features(
                gabor, key, image
            )

            svd_features(
                modulation, key, image
            )

    assert np.isfinite(
        list(gabor.values())
    ).all()

    assert np.isfinite(
        list(modulation.values())
    ).all()

    return gabor, modulation


def main():

    start = time.perf_counter()

    DEST.mkdir(
        parents=True, exist_ok=True
    )

    meta = pd.read_csv(
        DATA / "train/metadata.csv"
    )

    G, M = [], []

    g_names = m_names = None

    print("=== ECHOGUARD V26 EXTRACTION ===")

    for i, sample_id in enumerate(
        meta.sample_id, 1
    ):

        g, m = extract_v26(
            DATA / "train/radar"
            / f"{sample_id}.npy"
        )

        if g_names is None:
            g_names = list(g)
            m_names = list(m)

        assert list(g) == g_names
        assert list(m) == m_names

        G.append(list(g.values()))
        M.append(list(m.values()))

        if i % 100 == 0 or i == len(meta):

            print(
                f"[{i}/{len(meta)}] extracted",
                flush=True,
            )

    G = np.asarray(G, dtype=np.float32)
    M = np.asarray(M, dtype=np.float32)

    assert len(G) == len(M) == 1331

    assert np.isfinite(G).all()
    assert np.isfinite(M).all()

    np.savez_compressed(
        DEST / "train_features.npz",
        X_gabor=G,
        X_modulation=M,
        gabor_names=np.asarray(g_names),
        modulation_names=np.asarray(m_names),
        sample_ids=meta.sample_id.to_numpy(dtype=str),
    )

    print("\n=== V26 EXTRACTION SUMMARY ===")
    print("Gabor features:", G.shape)
    print("Modulation features:", M.shape)
    print("Combined dimension:", G.shape[1]+M.shape[1])
    print("Non-finite values: 0")
    print("External data: No")
    print("Test data accessed: No")
    print("Elapsed seconds:", time.perf_counter()-start)
    print("PASS: V26 feature extraction completed.")


if __name__ == "__main__":
    main()
