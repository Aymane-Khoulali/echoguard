"""EchoGuard V28: multiscale complex wavelet descriptors.

Scientific motivation:
https://doi.org/10.1049/iet-rsn:20060103
https://doi.org/10.3390/s17122769

Fixed analytical wavelet filters.
No learned filters or external data.
"""

import time
import numpy as np
import pandas as pd

from scipy.fft import fft, ifft, fftfreq
from scipy.signal import sosfiltfilt, resample_poly

from src.features_v2 import (
    ROOT, DATA, NTS, PRF, WAVELENGTH,
    MTI_FILTER,
)
from src.features_v27 import LOW_MTI

DEST = ROOT / "outputs/features_v28"

EPS = 1e-12

FREQUENCIES = np.geomspace(2.0, 128.0, 12)

MODULATION = (0.75, 1.5, 3.0, 6.0, 12.0)

QUALITY = 5.0
DECIMATION = 16
ENVELOPE_FS = PRF / DECIMATION


def wavelet_bank(x, fs, centers):
    """Constant-Q complex Gaussian wavelet filters."""

    x = np.atleast_2d(x)

    n = x.shape[-1]

    assert n >= 2

    centers = np.asarray(centers)

    min_frequency = np.min(np.abs(centers))

    assert min_frequency > 0
    assert np.max(np.abs(centers)) < fs/2

    max_sigma = QUALITY / (
        2*np.pi*min_frequency
    )

    pad = min(
        n-1,
        int(np.ceil(4*max_sigma*fs)),
    )

    padded = np.pad(
        x,
        ((0, 0), (pad, pad)),
        mode="reflect",
    )

    spectrum = fft(padded, axis=-1)

    frequency = fftfreq(
        padded.shape[-1],
        d=1/fs,
    )

    for center in centers:

        bandwidth = abs(center)/QUALITY

        response = np.exp(
            -0.5*(
                (frequency-center)/bandwidth
            )**2
        )

        # Explicit zero DC response.
        response[0] = 0.0

        filtered = ifft(
            spectrum*response[None, :],
            axis=-1,
        )

        yield filtered[:, pad:pad+n]


def active_bounds(power):

    activity = power.sum(axis=0)

    activity = np.maximum(
        activity-np.quantile(activity, .15),
        0,
    )

    if activity.sum() <= EPS:
        return 0, len(activity)

    cumulative = np.cumsum(activity)
    cumulative /= cumulative[-1]

    lo = int(np.searchsorted(
        cumulative, .03
    ))

    hi = int(np.searchsorted(
        cumulative, .97
    ))+1

    lo = min(lo, len(activity)-1)

    hi = min(
        max(hi, lo+1),
        len(activity),
    )

    return lo, hi


def phases(x, count):

    return [
        float(part.mean()) if len(part) else 0.0
        for part in np.array_split(x, count)
    ]


def first_order(power):

    out = {}

    # Signed bands contain 24 channels.
    # Folded bands contain 12 channels.
    assert power.shape[0] == 36

    total = power[:24].sum()+EPS

    normalized = power/(power.max()+EPS)

    t = np.linspace(
        0, 1, power.shape[1]
    )

    for i, row in enumerate(normalized):

        key = f"wavelet_band{i:02d}"

        out[f"{key}_share"] = float(
            power[i].sum()/total
        )

        out[f"{key}_mean"] = float(row.mean())
        out[f"{key}_std"] = float(row.std())
        out[f"{key}_q90"] = float(
            np.quantile(row, .9)
        )
        out[f"{key}_peak"] = float(row.max())

        weights = row/(row.sum()+EPS)

        center = np.sum(t*weights)

        spread = np.sqrt(
            np.sum(
                (t-center)**2*weights
            )
        )

        out[f"{key}_time_center"] = float(center)
        out[f"{key}_time_spread"] = float(spread)

        for j, value in enumerate(phases(row, 8)):

            out[f"{key}_phase{j}"] = value

    return out


def second_order(power, lo, hi):

    out = {}

    # Square root gives an amplitude-like envelope.
    envelope = np.sqrt(
        np.maximum(power, 0)
    )

    envelope /= envelope.max()+EPS

    reference = np.mean(
        envelope[:, lo:hi]**2,
        axis=1,
    )

    for j, transformed in enumerate(
        wavelet_bank(
            envelope,
            ENVELOPE_FS,
            MODULATION,
        )
    ):

        energy = np.abs(
            transformed[:, lo:hi]
        )**2

        for i, row in enumerate(energy):

            key = f"modulation_f{j}_band{i:02d}"

            denominator = reference[i]+EPS

            out[f"{key}_energy"] = float(
                row.mean()/denominator
            )

            for k, value in enumerate(
                phases(row, 4)
            ):

                out[f"{key}_phase{k}"] = float(
                    value/denominator
                )

    return out


def extract_v28(path):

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

    # Stable range selection using the original MTI.
    standard = sosfiltfilt(
        MTI_FILTER, rt, axis=0
    )

    range_energy = np.mean(
        np.abs(standard)**2,
        axis=0,
    )

    selected = (
        np.argsort(range_energy[1:])[-8:]+1
    )

    # Preserve slow motion for wavelet analysis.
    slow = sosfiltfilt(
        LOW_MTI,
        rt[:, selected],
        axis=0,
    ).T

    centers = np.concatenate([
        -FREQUENCIES,
        FREQUENCIES,
    ])

    bands = []

    for transformed in wavelet_bank(
        slow, PRF, centers
    ):

        energy = np.sum(
            np.abs(transformed)**2,
            axis=0,
        )

        # Anti-aliasing before temporal decimation.
        energy = resample_poly(
            energy,
            up=1,
            down=DECIMATION,
        )

        energy = np.maximum(energy, 0)

        bands.append(energy)

    signed = np.asarray(bands)

    assert signed.shape[0] == 24

    folded = signed[:12]+signed[12:]

    power = np.vstack([
        signed, folded
    ])

    power /= power.max()+EPS

    lo, hi = active_bounds(signed)

    first = first_order(
        power[:, lo:hi]
    )

    second = second_order(
        power, lo, hi
    )

    assert len(first) == 540
    assert len(second) == 900

    assert np.isfinite(
        list(first.values())
    ).all()

    assert np.isfinite(
        list(second.values())
    ).all()

    return first, second


def self_test():

    t = np.arange(
        int(4*PRF)
    )/PRF

    signal = np.exp(
        2j*np.pi*20*t
    )[None, :]

    positive, negative = list(
        wavelet_bank(
            signal, PRF, [20, -20]
        )
    )

    middle = slice(
        int(PRF), int(3*PRF)
    )

    positive_energy = np.mean(
        np.abs(positive[:, middle])**2
    )

    negative_energy = np.mean(
        np.abs(negative[:, middle])**2
    )

    assert positive_energy > .95

    assert negative_energy < (
        .001*positive_energy
    )

    print("PASS: signed wavelet frequency test")


def main():

    start = time.perf_counter()

    DEST.mkdir(
        parents=True, exist_ok=True
    )

    self_test()

    meta = pd.read_csv(
        DATA / "train/metadata.csv"
    )

    W, M = [], []

    w_names = m_names = None

    print("=== ECHOGUARD V28 EXTRACTION ===")
    print("Wavelet frequencies:", FREQUENCIES)
    print("Modulation frequencies:", MODULATION)

    for i, sample_id in enumerate(
        meta.sample_id, 1
    ):

        first, second = extract_v28(
            DATA / "train/radar"
            / f"{sample_id}.npy"
        )

        if w_names is None:

            w_names = list(first)
            m_names = list(second)

        assert list(first) == w_names
        assert list(second) == m_names

        W.append(list(first.values()))
        M.append(list(second.values()))

        if i % 100 == 0 or i == len(meta):

            print(
                f"[{i}/{len(meta)}] processed",
                flush=True,
            )

    W = np.asarray(W, dtype=np.float32)
    M = np.asarray(M, dtype=np.float32)

    assert W.shape == (1331, 540)
    assert M.shape == (1331, 900)

    assert np.isfinite(W).all()
    assert np.isfinite(M).all()

    np.savez_compressed(
        DEST / "train_features.npz",
        sample_ids=meta.sample_id.to_numpy(dtype=str),
        X_wavelet=W,
        X_modulation=M,
        wavelet_names=np.asarray(w_names),
        modulation_names=np.asarray(m_names),
    )

    print("\n=== V28 EXTRACTION SUMMARY ===")
    print("First-order wavelet features:", W.shape)
    print("Second-order modulation features:", M.shape)
    print("Total features:", W.shape[1]+M.shape[1])
    print("Envelope sampling rate:", ENVELOPE_FS)
    print("Non-finite values: 0")
    print("External data: No")
    print("Test data accessed: No")
    print("Elapsed seconds:", time.perf_counter()-start)
    print("PASS: V28 extraction completed.")


if __name__ == "__main__":
    main()
