"""EchoGuard V29: local complex scattering dynamics.

Scientific motivation:
https://pmc.ncbi.nlm.nih.gov/articles/PMC4732157/
https://doi.org/10.1049/iet-rsn.2014.0229
https://doi.org/10.3390/s20041210

Phase-derived measurements are motion proxies,
not anatomical displacement estimates.
"""

import time
import numpy as np
import pandas as pd

from scipy.fft import fft
from scipy.signal import sosfiltfilt

from src.features_v2 import (
    ROOT, DATA, NTS, PRF,
    WAVELENGTH, RANGE_RESOLUTION,
    MTI_FILTER,
)

from src.features_v27 import LOW_MTI

DEST = ROOT / "outputs/features_v29"

EPS = 1e-12

WINDOWS = (128, 384)
HOP = 64
LAGS = (1, 4, 16, 64)


def frames(x, window):

    assert x.shape[0] >= window

    blocks = np.lib.stride_tricks.sliding_window_view(
        x,
        window_shape=window,
        axis=0,
    )[::HOP]

    return np.ascontiguousarray(
        blocks.transpose(0, 2, 1)
    )


def active_bounds(energy):

    activity = np.maximum(
        energy-np.quantile(energy, .15),
        0,
    )

    if activity.sum() <= EPS:
        return 0, len(energy)

    cumulative = np.cumsum(activity)
    cumulative /= cumulative[-1]

    lo = int(np.searchsorted(cumulative, .03))
    hi = int(np.searchsorted(cumulative, .97))+1

    lo = min(lo, len(energy)-1)
    hi = min(max(hi, lo+1), len(energy))

    return lo, hi


def summarize(out, prefix, x):

    x = np.asarray(x, dtype=float)

    assert x.ndim == 1
    assert len(x) > 0
    assert np.isfinite(x).all()

    out[f"{prefix}_mean"] = float(x.mean())
    out[f"{prefix}_std"] = float(x.std())
    out[f"{prefix}_q10"] = float(np.quantile(x, .1))
    out[f"{prefix}_q50"] = float(np.quantile(x, .5))
    out[f"{prefix}_q90"] = float(np.quantile(x, .9))

    out[f"{prefix}_variation"] = (
        float(np.abs(np.diff(x)).mean())
        if len(x) > 1 else 0.0
    )

    for j, part in enumerate(np.array_split(x, 6)):

        out[f"{prefix}_phase{j}"] = (
            float(part.mean()) if len(part) else 0.0
        )


def amplitude_descriptors(b, ranges):

    energy = np.mean(
        np.abs(b)**2,
        axis=1,
    )

    total = energy.sum(axis=1)

    weights = energy/(total[:, None]+EPS)

    center = (weights*ranges).sum(axis=1)

    spread = np.sqrt(
        np.sum(
            weights*(ranges-center[:, None])**2,
            axis=1,
        )
    )

    relative = center-np.median(center)

    entropy = -np.sum(
        weights*np.log(weights+EPS),
        axis=1,
    )

    migration = np.diff(
        center, prepend=center[0]
    )/(HOP/PRF)

    return {
        "relative_energy": total/(total.max()+EPS),
        "relative_range": relative,
        "range_spread": spread,
        "range_entropy": entropy,
        "effective_bins": np.exp(entropy),
        "dominant_share": weights.max(axis=1),
        "range_migration": migration,
        "absolute_migration": np.abs(migration),
    }


def covariance_descriptors(b):

    covariance = np.einsum(
        "wti,wtj->wij",
        b,
        b.conj(),
        optimize=True,
    )/b.shape[1]

    diagonal = np.maximum(
        np.diagonal(
            covariance,
            axis1=1,
            axis2=2,
        ).real,
        0,
    )

    trace = diagonal.sum(axis=1)

    normalized = (
        covariance/(trace[:, None, None]+EPS)
    )

    eigen = np.linalg.eigvalsh(normalized)

    eigen = np.maximum(eigen, 0)

    eigen /= eigen.sum(
        axis=1,
        keepdims=True,
    )+EPS

    entropy = -np.sum(
        eigen*np.log(eigen+EPS),
        axis=1,
    )

    denominator = np.sqrt(
        diagonal[:, :, None]
        * diagonal[:, None, :]
    )

    coherence = np.clip(
        np.abs(covariance)/(denominator+EPS),
        0, 1,
    )

    i, j = np.triu_indices(
        b.shape[-1], k=1
    )

    pair_weights = denominator[:, i, j]
    pair_coherence = coherence[:, i, j]

    weighted_coherence = np.sum(
        pair_weights*pair_coherence,
        axis=1,
    )/(pair_weights.sum(axis=1)+EPS)

    return {
        "principal_energy": eigen[:, -1],
        "top2_energy": eigen[:, -2:].sum(axis=1),
        "effective_rank": np.exp(entropy),
        "eigen_entropy": entropy,
        "covariance_purity": np.sum(eigen**2, axis=1),
        "cross_bin_coherence": weighted_coherence,
    }


def lag_descriptors(b, lag):

    a = b[:, :-lag, :]
    c = b[:, lag:, :]

    numerator = np.sum(
        c*a.conj(),
        axis=1,
    )

    denominator = np.sqrt(
        np.sum(np.abs(a)**2, axis=1)
        * np.sum(np.abs(c)**2, axis=1)
    )

    rho = numerator/(denominator+EPS)

    magnitude = np.clip(
        np.abs(rho), 0, 1
    )

    weights = denominator/(
        denominator.sum(axis=1, keepdims=True)+EPS
    )

    coherent_weights = denominator*magnitude

    coherent_weights /= (
        coherent_weights.sum(
            axis=1,
            keepdims=True,
        )+EPS
    )

    mean_coherence = np.sum(
        weights*magnitude,
        axis=1,
    )

    coherence_spread = np.sqrt(
        np.sum(
            weights
            *(magnitude-mean_coherence[:, None])**2,
            axis=1,
        )
    )

    pooled_rho = np.sum(
        weights*rho,
        axis=1,
    )

    out = {
        "coherence": mean_coherence,
        "coherence_spread": coherence_spread,
        "pooled_coherence": np.abs(pooled_rho),
        "phase_agreement": np.abs(
            np.sum(
                coherent_weights
                * np.exp(1j*np.angle(rho)),
                axis=1,
            )
        ),
    }

    # Longer lags may wrap substantially.
    # Use their coherence, not their angle as velocity.

    if lag in (1, 4):

        velocity = (
            np.angle(rho)
            * WAVELENGTH*PRF
            / (4*np.pi*lag)
        )

        signed = np.sum(
            coherent_weights*velocity,
            axis=1,
        )

        absolute = np.sum(
            coherent_weights*np.abs(velocity),
            axis=1,
        )

        spread = np.sqrt(
            np.sum(
                coherent_weights
                *(velocity-signed[:, None])**2,
                axis=1,
            )
        )

        out.update({
            "signed_velocity_proxy": signed,
            "absolute_velocity_proxy": absolute,
            "velocity_spread": spread,
            "velocity_balance": signed/(absolute+EPS),
            "velocity_change": np.diff(
                signed, prepend=signed[0]
            )/(HOP/PRF),
            "integrated_motion_proxy": np.cumsum(
                signed
            )*HOP/PRF,
        })

    return out


def extract_v29(path):

    raw = np.load(
        path, allow_pickle=False
    )

    assert raw.ndim == 1
    assert raw.dtype == np.complex64
    assert raw.size % NTS == 0
    assert np.isfinite(raw).all()

    mat = raw.reshape(-1, NTS)

    # Reduce range spectral leakage.
    rt = fft(
        mat*np.hanning(NTS)[None, :],
        axis=1,
    )[:, :NTS//2]

    standard = sosfiltfilt(
        MTI_FILTER, rt, axis=0
    )

    energy = np.mean(
        np.abs(standard)**2,
        axis=0,
    )

    selected = np.sort(
        np.argsort(energy[1:])[-8:]+1
    )

    ranges = selected*RANGE_RESOLUTION

    low = sosfiltfilt(
        LOW_MTI,
        rt[:, selected],
        axis=0,
    )

    amplitude = {}
    phase = {}

    for window in WINDOWS:

        prefix = f"w{window}"

        reference = frames(
            standard[:, selected],
            window,
        )

        reference_energy = np.mean(
            np.sum(np.abs(reference)**2, axis=2),
            axis=1,
        )

        lo, hi = active_bounds(
            reference_energy
        )

        b = frames(
            low, window
        )[lo:hi]

        for name, values in amplitude_descriptors(
            b, ranges
        ).items():

            summarize(
                amplitude,
                f"{prefix}_{name}",
                values,
            )

        for name, values in covariance_descriptors(
            b
        ).items():

            summarize(
                phase,
                f"{prefix}_{name}",
                values,
            )

        for lag in LAGS:

            for name, values in lag_descriptors(
                b, lag
            ).items():

                summarize(
                    phase,
                    f"{prefix}_lag{lag}_{name}",
                    values,
                )

    assert len(amplitude) == 192
    assert len(phase) == 816

    assert np.isfinite(
        list(amplitude.values())
    ).all()

    assert np.isfinite(
        list(phase.values())
    ).all()

    return amplitude, phase


def self_test():

    # Synthetic stationary scatterer and
    # known constant radial-velocity proxy.

    n = 384
    frequency = 20.0

    t = np.arange(n)/PRF

    tone = np.exp(
        2j*np.pi*frequency*t
    )

    b = np.tile(
        tone[None, :, None],
        (3, 1, 8),
    )

    expected = frequency*WAVELENGTH/2

    for lag in (1, 4):

        result = lag_descriptors(b, lag)

        assert np.allclose(
            result["signed_velocity_proxy"],
            expected,
            atol=1e-8,
        )

        assert np.allclose(
            result["coherence"],
            1.0,
            atol=1e-8,
        )

    rank = covariance_descriptors(
        b
    )["effective_rank"]

    assert np.allclose(
        rank, 1.0, atol=1e-6
    )

    print("PASS: synthetic phase and coherence tests")


def main():

    start = time.perf_counter()

    DEST.mkdir(
        parents=True, exist_ok=True
    )

    self_test()

    meta = pd.read_csv(
        DATA/"train/metadata.csv"
    )

    A, P = [], []

    a_names = p_names = None

    print("=== ECHOGUARD V29 EXTRACTION ===")

    for i, sample_id in enumerate(
        meta.sample_id, 1
    ):

        a, p = extract_v29(
            DATA/"train/radar"/f"{sample_id}.npy"
        )

        if a_names is None:
            a_names = list(a)
            p_names = list(p)

        assert list(a) == a_names
        assert list(p) == p_names

        A.append(list(a.values()))
        P.append(list(p.values()))

        if i % 100 == 0 or i == len(meta):

            print(
                f"[{i}/{len(meta)}] extracted",
                flush=True,
            )

    A = np.asarray(A, dtype=np.float32)
    P = np.asarray(P, dtype=np.float32)

    assert A.shape == (1331, 192)
    assert P.shape == (1331, 816)

    assert np.isfinite(A).all()
    assert np.isfinite(P).all()

    np.savez_compressed(
        DEST/"train_features.npz",
        sample_ids=meta.sample_id.to_numpy(dtype=str),
        X_amplitude=A,
        X_phase=P,
        amplitude_names=np.asarray(a_names),
        phase_names=np.asarray(p_names),
    )

    print("\n=== V29 EXTRACTION SUMMARY ===")
    print("Amplitude features:", A.shape)
    print("Coherent phase features:", P.shape)
    print("Combined dimension:", A.shape[1]+P.shape[1])
    print("Synthetic signal verification: PASS")
    print("Non-finite values: 0")
    print("External data: No")
    print("Test data accessed: No")
    print("Elapsed seconds:", time.perf_counter()-start)
    print("PASS: V29 extraction completed.")


if __name__ == "__main__":
    main()
