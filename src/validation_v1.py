"""EchoGuard V1: subject-independent baseline evaluation.

Feature extraction follows the official Track 3
starter notebook methodology.
"""

from pathlib import Path
import json
import time

import numpy as np
import pandas as pd

from scipy.signal import butter, sosfilt, stft

from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    f1_score,
    classification_report,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUT = ROOT / "outputs" / "validation_v1"

SEED = 42
N_SPLITS = 5
LABELS = [1, 2, 3, 4, 5, 6]

ACTIVITIES = {
    1: "Walking",
    2: "Sitting down",
    3: "Standing up",
    4: "Picking up an object",
    5: "Drinking",
    6: "Falling forward",
}


def make_model():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=2000,
            random_state=SEED,
        ),
    )


def baseline_features(path, nts, prf):
    """Reproduce the official 16-band features."""

    signal = np.load(path, allow_pickle=False)

    n = signal.size // nts

    mat = signal[:n * nts].reshape(n, nts)

    rt = np.fft.fft(
        mat, axis=1
    )[:, :nts // 2]

    rt = sosfilt(
        butter(
            4,
            0.0075,
            btype="high",
            output="sos",
        ),
        rt,
        axis=0,
    )

    slow = rt[:, 10:30].sum(axis=1)

    win = min(200, max(16, len(slow) // 4))
    hop = min(10, max(1, win // 4))

    f, _, z = stft(
        slow,
        fs=prf,
        window="hann",
        nperseg=win,
        noverlap=win - hop,
        nfft=max(512, win),
        return_onesided=False,
        boundary=None,
    )

    spectrum = np.fft.fftshift(
        np.abs(z), axes=0
    )

    spectrum_db = 20 * np.log10(
        spectrum / (spectrum.max() + 1e-12)
        + 1e-12
    )

    power = 10 ** (
        np.clip(spectrum_db, -60, 0) / 10
    )

    bands = np.array_split(
        np.arange(len(f)), 16
    )

    return np.array([
        power[idx].mean()
        for idx in bands
    ])


def main():
    start = time.perf_counter()

    OUTPUT.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(
        DATA / "train" / "metadata.csv"
    )

    params = json.loads(
        (DATA / "radar_params.json").read_text()
    )

    nts = params["samples_per_chirp"]
    prf = 1.0 / params["chirp_duration_s"]

    y = meta["label"].to_numpy()
    groups = meta["subject_id"].to_numpy()

    assert len(meta) == 1331
    assert meta["subject_id"].nunique() == 80
    assert meta["sample_id"].is_unique
    assert set(y) == set(LABELS)

    print("=== ECHOGUARD V1 ===")
    print("Training recordings:", len(meta))
    print("Independent subjects:", len(set(groups)))
    print("Random seed:", SEED)

    print("\n=== BASELINE FEATURE EXTRACTION ===")

    features = []

    for i, sample_id in enumerate(
        meta["sample_id"], 1
    ):
        path = (
            DATA / "train" / "radar"
            / f"{sample_id}.npy"
        )

        features.append(
            baseline_features(path, nts, prf)
        )

        if i % 100 == 0 or i == len(meta):
            print(
                f"[{i}/{len(meta)}] processed",
                flush=True,
            )

    X = np.asarray(features)

    assert X.shape == (1331, 16)
    assert np.isfinite(X).all()

    np.savez_compressed(
        OUTPUT / "baseline_train_features.npz",
        X=X,
        y=y,
        sample_ids=meta["sample_id"].astype(str).to_numpy(dtype=str),
    )

    print("Feature matrix:", X.shape)
    print("Non-finite values: 0")

    print("\n=== OFFICIAL HOLDOUT REPRODUCTION ===")

    holdout = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=SEED,
    )

    tr, va = next(
        holdout.split(X, y, groups)
    )

    assert not (
        set(groups[tr]) & set(groups[va])
    )

    model = make_model().fit(X[tr], y[tr])

    holdout_score = f1_score(
        y[va],
        model.predict(X[va]),
        labels=LABELS,
        average="macro",
        zero_division=0,
    )

    print(f"Official holdout F1: {holdout_score:.6f}")

    print("\n=== FIVE-FOLD GROUP CROSS-VALIDATION ===")

    cv = GroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=SEED,
    )

    oof = np.full(len(y), -1, dtype=int)
    fold_ids = np.full(len(y), -1, dtype=int)
    coverage = np.zeros(len(y), dtype=int)

    fold_results = []

    for fold, (tr, va) in enumerate(
        cv.split(X, y, groups), 1
    ):
        train_subjects = set(groups[tr])
        val_subjects = set(groups[va])

        overlap = train_subjects & val_subjects

        assert not overlap, "Subject leakage"
        assert set(y[tr]) == set(LABELS)
        assert set(y[va]) == set(LABELS)

        model = make_model().fit(X[tr], y[tr])
        pred = model.predict(X[va])

        score = f1_score(
            y[va],
            pred,
            labels=LABELS,
            average="macro",
            zero_division=0,
        )

        oof[va] = pred
        fold_ids[va] = fold
        coverage[va] += 1

        fold_results.append({
            "fold": fold,
            "train_subjects": len(train_subjects),
            "validation_subjects": len(val_subjects),
            "train_samples": len(tr),
            "validation_samples": len(va),
            "subject_overlap": len(overlap),
            "macro_f1": float(score),
        })

        print(
            f"Fold {fold}: "
            f"F1={score:.6f} | "
            f"train subjects={len(train_subjects)} | "
            f"val subjects={len(val_subjects)} | "
            f"overlap={len(overlap)}"
        )

    assert np.all(coverage == 1)
    assert np.all(fold_ids > 0)
    assert set(oof).issubset(set(LABELS))

    folds = pd.DataFrame(fold_results)

    mean_f1 = float(folds["macro_f1"].mean())
    std_f1 = float(folds["macro_f1"].std(ddof=1))

    pooled_f1 = float(f1_score(
        y,
        oof,
        labels=LABELS,
        average="macro",
        zero_division=0,
    ))

    print("\n=== CROSS-VALIDATION SUMMARY ===")
    print(f"Mean Macro F1: {mean_f1:.6f}")
    print(f"Standard deviation: {std_f1:.6f}")
    print(f"Pooled OOF Macro F1: {pooled_f1:.6f}")
    print("Subject leakage: 0")
    print("OOF coverage: 100%")

    print("\n=== PER-CLASS PERFORMANCE ===")

    names = [ACTIVITIES[c] for c in LABELS]

    print(classification_report(
        y,
        oof,
        labels=LABELS,
        target_names=names,
        digits=4,
        zero_division=0,
    ))

    print("=== CONFUSION MATRIX ===")

    cm = pd.DataFrame(
        confusion_matrix(
            y, oof, labels=LABELS
        ),
        index=names,
        columns=names,
    )

    print(cm.to_string())

    results = meta.copy()
    results["prediction"] = oof
    results["fold"] = fold_ids

    print("\n=== RECORDING SITE PERFORMANCE ===")

    site_results = []

    for site, subset in results.groupby("site"):
        score = f1_score(
            subset["label"],
            subset["prediction"],
            labels=sorted(subset["label"].unique()),
            average="macro",
            zero_division=0,
        )

        site_results.append({
            "site": site,
            "samples": len(subset),
            "macro_f1_present_classes": float(score),
        })

        print(
            f"{site}: F1={score:.4f}, "
            f"n={len(subset)}"
        )

    subject_results = []

    for subject, subset in results.groupby("subject_id"):
        score = f1_score(
            subset["label"],
            subset["prediction"],
            labels=sorted(subset["label"].unique()),
            average="macro",
            zero_division=0,
        )

        subject_results.append({
            "subject_id": subject,
            "samples": len(subset),
            "macro_f1_present_classes": float(score),
        })

    subjects = pd.DataFrame(subject_results)

    folds.to_csv(
        OUTPUT / "fold_metrics.csv", index=False
    )

    results.to_csv(
        OUTPUT / "oof_predictions.csv", index=False
    )

    cm.to_csv(
        OUTPUT / "confusion_matrix.csv"
    )

    pd.DataFrame(site_results).to_csv(
        OUTPUT / "site_metrics.csv", index=False
    )

    subjects.to_csv(
        OUTPUT / "subject_metrics.csv", index=False
    )

    elapsed = time.perf_counter() - start

    metrics = {
        "version": "v1",
        "model": "baseline_logistic_regression",
        "features": 16,
        "seed": SEED,
        "folds": N_SPLITS,
        "holdout_macro_f1": float(holdout_score),
        "mean_macro_f1": mean_f1,
        "std_macro_f1": std_f1,
        "pooled_oof_macro_f1": pooled_f1,
        "subject_leakage": 0,
        "oof_coverage": 1.0,
        "elapsed_seconds": elapsed,
    }

    (OUTPUT / "metrics.json").write_text(
        json.dumps(metrics, indent=2)
    )

    print("\n=== FINAL VERIFICATION ===")
    print(f"Elapsed seconds: {elapsed:.2f}")
    print("Results saved:", OUTPUT)
    print("Test data accessed: No")
    print("PASS: V1 validation completed.")


if __name__ == "__main__":
    main()
