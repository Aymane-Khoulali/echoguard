# Evaluation and explainability

[Back to EchoGuard](../README.md)

## Validation design

The labeled training set contains 1,331 recordings from 80 subjects across seven sites, including 150 falls. The four grouped partitions each use five outer folds. The leave-one-site-out protocol uses seven outer folds, with both subject and site separation asserted in the final evaluation. Learned transforms, classifiers, calibration and priors use training-fold data. Macro F1 is calculated from each protocol’s pooled held-out predictions. The grouped headline is the mean of four protocol scores.

| Protocol | V100 Macro F1 | V177 Macro F1 |
|---|---:|---:|
| Original | 0.95206 | 0.95272 |
| Alternative | 0.94989 | 0.95204 |
| Fresh A | 0.95101 | 0.95656 |
| Fresh B | 0.95083 | 0.95569 |
| Mean of grouped partitions | 0.95095 | 0.95425 |
| Leave one site out | 0.94792 | 0.94926 |

Grouped log loss fell from 0.16936 to 0.16035 and pooled leave-one-site-out log loss fell from 0.19371 to 0.18478. V177 detected 146/150 falls in every internal protocol. Four misses remained per protocol, with zero observed false fall predictions. These measurements use validation folds from the same source cohort.

A paired subject-cluster bootstrap estimated a grouped improvement of +0.33 percentage points versus V100 (95% percentile interval +0.10 to +0.59). All four grouped partitions reuse the same subjects, and the development process repeatedly used this cohort. The interval describes this comparison without adjusting for model search.

## Controls and physical interpretation

| Residual diagnostic | Observed phase | Matched randomized phase |
|---|---:|---:|
| Standalone residual, mean grouped Macro F1 | 0.6820 | 0.5720 |
| Standalone residual, pooled leave-one-site-out Macro F1 | 0.6444 | 0.4961 |
| Seven-site probe, balanced accuracy | 0.3589 | 0.5472 |

The matched control preserves transformed spectral magnitude while disrupting phase and temporal organization. The residual results support the contribution of temporal structure, and the actual representation carried less site-predictive information than its control under the probe. Site information was still detectable. The probe offers a diagnostic of environmental reliance within this dataset.

The inherited physical analysis found larger peak radial-motion proxies and range-centroid changes and lower terminal motion for falls than for picking. Both classes had a median recording duration of five seconds. These are recording-level observations that can vary with placement, orientation and acquisition protocol.

## What the explanations measure

- **V177 component Shapley** evaluates 32 coalitions of V58, augmented MiniRocket, XGBoost, the physical specialist and the residual branch. Absent branches use fold-local prevalence references. The maximum probability reconstruction discrepancy was approximately $4.44 \times 10^{-16}$.
- **V177 residual log-odds** decomposes a class contrast into 64 standardized feature terms, the intercept, the base-model contrast, the prior correction and an explicit clipping term.
- **Held-out error analysis** compares corrected, newly introduced and persistent errors. It distinguishes picking/drinking confusion from fall misses and reports calibration and coverage trade-offs.
- **Inherited V100 analyses** include global permutation and ablation, XGBoost TreeSHAP, temporal interventions, local cases and an interpretable-model comparison.

These methods quantify reliance and prediction reconstruction at their respective levels. Exact component fidelity provides no causal explanation of human motion.

## Research progression

| Milestone | Decision |
|---|---|
| Official baseline to early EchoGuard | Begin with spectral-band logistic regression, then test physical descriptors, tree ensembles and a gesture specialist. |
| V18 | Combine physical and elastic temporal signals. This reached the best historical public score of 0.95397. |
| V62, V74 and V100 | Add MiniRocket and XGBoost to the global blend, then use separately selected feature banks for the picking/drinking specialist. |
| V148 and V175 | Replace the temporal branch with the augmented fit and evaluate residual evidence through arithmetic fusion. |
| V177 | Freeze the prior-corrected residual fusion. Private Macro F1 improved 1.188 percentage points over V100. |

The final architecture emerged from 178 numbered research iterations and 29 platform submissions. The gap between validation and the private score motivates an untouched subject/site holdout and fewer adaptive decisions in a future study.
