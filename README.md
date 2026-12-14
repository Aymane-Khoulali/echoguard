# EchoGuard

![EchoGuard cover for Deep.Lab ReHAct Track 3, Contactless Radar: Daily Activities and Falls](docs/assets/echoguard-cover.png)

> Protection without intrusion.

**Explainable Radar-Based Human Activity Recognition & Fall Detection**

Deep.Lab 2026 | ReHAct — Track 3
Université Internationale de Rabat (UIR)

## Overview

EchoGuard is a machine learning research project focused on
contactless human activity recognition and fall detection
using raw FMCW radar signals.

The project investigates digital signal processing,
physics-informed feature engineering, classical machine
learning and explainable AI for healthcare applications.

## Target Activities

| Label | Activity |
|-------|----------|
| 1 | Walking |
| 2 | Sitting down |
| 3 | Standing up |
| 4 | Picking up an object |
| 5 | Drinking |
| 6 | Falling forward |

## Planned Methodology

- Radar signal reconstruction and preprocessing
- Range FFT and static clutter removal
- Micro-Doppler spectrogram analysis
- Multi-domain feature engineering
- Feature selection and dimensionality reduction
- Classical machine learning and ensemble optimization
- Subject-independent cross-validation
- Explainability and clinical relevance analysis

## Evaluation

- Primary metric: Macro F1-score
- Validation: subject-based cross-validation
- Generalization to unseen participants
- Reproducible experimentation
- Per-class and per-subject error analysis

## Repository Structure

    echoguard/
    ├── configs/       # Experiment configurations
    ├── data/          # Restricted competition data
    ├── docs/          # Technical documentation
    ├── notebooks/     # Research notebooks
    ├── outputs/       # Generated artifacts
    ├── src/           # Modular Python implementation
    ├── tests/         # Automated tests
    ├── .gitignore
    └── README.md

## Development Environment

- Python 3.12
- Apple Silicon (arm64)
- Git and GitHub

## Competition Compliance

- Classical machine learning only
- No neural networks
- No pretrained models
- No external datasets
- No test-data fitting or manual test labeling
- Subject-independent validation
- End-to-end reproducibility

Competition datasets and restricted materials must not
be committed, published or redistributed.

## Author

Aymane KHOULALI
Big Data & Artificial Intelligence Engineering
Université Internationale de Rabat

## Project Status

Repository foundation initialized.
Competition implementation pending official launch.

