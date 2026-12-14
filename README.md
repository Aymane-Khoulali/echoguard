# EchoGuard

![EchoGuard cover with Deep.Lab branding and a conceptual illustration of radar sensing, micro-Doppler and human motion](docs/assets/echoguard-cover.png)

**Contactless human activity recognition and fall detection from FMCW radar**

*Protection Without Intrusion* · Deep.Lab ReHAct 2026 · Individual project by Aymane Khoulali

EchoGuard classifies six activities from a single radar recording without camera imagery. The research asks whether motion information discarded during conventional clutter filtering can help distinguish similar gestures and whether that evidence holds up across unseen subjects and recording sites.

The frozen **V177** submission placed **5th** on the Track 3 private leaderboard with **0.92522 Macro F1**. Its internal evaluation averaged **0.95425** across four subject-disjoint partitions and scored **0.94926** on pooled leave-one-site-out predictions.

[Architecture](docs/v177-architecture.md) · [Evaluation and explainability](docs/v177-evaluation.md) · [Reproducibility](docs/v177-reproducibility.md) · [Model card](docs/v177-model-card.md)

## From radar to an activity

The input is a complex I/Q recording from a frequency-modulated continuous-wave radar. Range FFT and motion filtering produce range and micro-Doppler representations. V177 combines a physical/spectral ensemble (V58), an augmented MiniRocket temporal model, and XGBoost. A calibrated specialist refines picking versus drinking before a slow-motion residual branch adjusts the six-class prediction.

```mermaid
flowchart TD
    Raw["Complex radar I/Q"] --> Range["Range FFT and motion filtering"]
    Range --> Main["Physical and micro-Doppler features"]
    Range --> Residual["Motion-filter residual"]
    Main --> Blend["V58 + augmented MiniRocket + XGBoost"]
    Blend --> Pair["Picking / drinking specialist"]
    Residual --> Evidence["64 temporal features + logistic regression"]
    Pair --> Final["Prior-corrected evidence fusion"]
    Evidence --> Final
    Final --> Activity["One activity per recording"]
```

| Label | Activity | Label | Activity |
|---:|---|---:|---|
| 1 | Walking | 4 | Picking up an object |
| 2 | Sitting down | 5 | Drinking |
| 3 | Standing up | 6 | Falling forward |

## What the experiments showed

- **Temporal structure carried activity information.** The residual-only classifier scored about 68.20% grouped Macro F1 versus 57.20% with a matched phase-randomized control that preserved spectral magnitudes.
- **Residual evidence helped the existing model.** V177 improved mean grouped Macro F1 by 0.33 percentage points over V100. The subject-cluster bootstrap interval was +0.10 to +0.59 points and is descriptive given repeated model selection on the same subjects.
- **Predictions could be traced to model components.** The final notebook enumerates all 32 coalitions of the five components and reconstructs the predicted probabilities to floating-point precision. It also decomposes the residual branch’s pairwise log-odds across all 64 features.

## Results

| Evaluation | V100 | V177 final |
|---|---:|---:|
| Mean grouped-subject Macro F1 | 0.95095 | **0.95425** |
| Pooled leave-one-site-out Macro F1 | 0.94792 | **0.94926** |
| Competition public Macro F1 | 0.95380 | 0.93934 |
| Competition private Macro F1 | 0.91334 | **0.92522** |

V18 reached the project’s best historical public score of 0.95397. The private ranking above belongs to the selected V177 submission. The optional Track 4 interpretability supplement was part of the same notebook.

V177 recognized 146 of 150 falls in each internal protocol with zero observed false fall predictions. The four grouped partitions reuse the same 80 subjects, and all five protocols are based on competition training recordings. The private score was 2.90 percentage points below mean grouped validation. Repeated model selection and differences between recording populations are plausible explanations for the gap.

## Reproduce the research

The archived final notebook previously ran from the official raw data and reproduced the frozen V177 CSV byte for byte. The [reproducibility guide](docs/v177-reproducibility.md) documents the archived run, authorized inputs and SHA-256 check. Running the notebook requires the original private archive and organizer-authorized data.

The organizer supplied the recordings for hackathon use. Request access through Deep.Lab if you need the data. EchoGuard is a research prototype for recorded activity classification. Clinical deployment and continuous monitoring are outside the evaluated scope.

Developed individually by [Aymane Khoulali](https://github.com/Aymane-Khoulali) for **Track 3 — Radar sans contact : activités quotidiennes et chutes**.

Université Paris 8 organized Deep.Lab ReHAct 2026 with academic partners Université Paris-Saclay, Université Sorbonne Paris Nord, Université du Québec à Chicoutimi (UQAC), and Université Internationale de Rabat (UIR).

[Deep.Lab leaderboards](https://deeplab.ai-univ-paris8.fr/leaderboards) · [Deep.Lab ReHAct Track 3](https://deeplab.ai-univ-paris8.fr/competitions/rehact-track-3-radar-sans-contact-activites-quotidiennes-et-chutes-mx9i6v6h) · [Author on LinkedIn](https://www.linkedin.com/in/aymanekhoulali)
