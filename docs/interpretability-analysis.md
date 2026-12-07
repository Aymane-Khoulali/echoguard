# EchoGuard — Interpretability and Clinical Trust

## 1. Objective

This analysis investigates the trade-off between predictive
performance and interpretability, and explains the behaviour
of EchoGuard V8 using strictly subject-independent
out-of-fold predictions.

No test labels, external datasets, pretrained models or
neural networks are used.

## 2. Interpretable model comparison

| Model | Original CV | Alternative CV | Average |
|---|---:|---:|---:|
| EchoGuard V8 | 0.939920 | 0.934419 | 0.937169 |
| Logistic Regression (24 features) | 0.880334 | 0.884281 | 0.882307 |
| Decision Tree (depth 4) | 0.860050 | 0.858873 | 0.859462 |

EchoGuard V8 improves average Macro F1 by approximately
5.49 percentage points over Logistic Regression and
7.77 percentage points over the shallow Decision Tree.

The simpler models offer greater inherent transparency,
but their predictive performance is substantially lower,
particularly for picking up objects and drinking.

The comparison therefore supports retaining V8 while
providing post-hoc explanations of its decisions.

The two partitions reuse the same underlying 80 subjects
and should not be interpreted as independent external
validation datasets.

## 3. Global feature importance

Grouped permutation importance was computed across five
subject-independent validation folds, with five repetitions
per feature group and fold.

All models were fitted exclusively on their corresponding
training folds.

The original V8 out-of-fold predictions were reproduced
exactly before conducting the explanation experiments.

| Feature group | Mean Macro F1 decrease (pp) |
|---|---:|
| V2 physical descriptors | 22.6191 |
| Fine velocity bands | 11.7992 |
| Signed velocity centroid | 1.2261 |
| Spectrogram gradient orientations | 1.0003 |
| Spectrogram DCT | 0.4742 |
| Absolute radial speed | 0.2251 |
| Spectrogram spatial pooling | 0.2247 |
| Temporal motion energy | 0.1714 |
| Activity timing | 0.0460 |
| Baseline spectral bands | 0.0354 |

The physics-informed descriptors and fine velocity bands
are the dominant feature groups under this perturbation
procedure.

These results support the importance of physically meaningful
radar representations for activity recognition.

Spectrogram descriptors exhibit smaller global effects,
consistent with their restricted role in the binary
specialist. Their contribution should therefore also be
evaluated through individual explanations and targeted
classification performance.

Permutation importance is sensitive to group size,
correlations and interactions between features. It measures
model dependence rather than physical causation.

## 4. Local explanation: correctly detected fall

Ground truth: Falling forward.
Prediction: Falling forward.

The general ensemble correctly identified the fall.

Replacing feature groups with values from 32 training-fold
donor recordings produced the following mean reductions
in predicted-class support:

- V2 physical descriptors: 32.5830 percentage points.
- Fine velocity bands: 29.2744 percentage points.
- Signed velocity centroid: 14.2838 percentage points.
- Absolute radial speed: 1.9296 percentage points.

Perturbation of the V2 physical descriptors changed the
classification in 5 of 32 experiments.

Fine velocity-band perturbations substantially reduced
fall support but did not change the final predicted class.

The spectrogram specialist did not influence the prediction,
as the hierarchical refinement is restricted to classes 4
and 5.

These findings demonstrate that the prediction depends
primarily on the general ensemble's physical radar
descriptors.

## 5. Local explanation: incorrect activity classification

Ground truth: Picking up an object.
Prediction: Drinking.

The general ensemble and binary specialist both favoured
drinking.

The specialist assigned probabilities of:

- Picking up an object: 0.451481.
- Drinking: 0.548519.

The specialist therefore exhibited limited separation
between the two activities.

The largest reductions in incorrect-class support following
perturbation were:

- Fine velocity bands: 19.1624 percentage points.
- V2 physical descriptors: 14.6568 percentage points.
- Signed velocity centroid: 10.1926 percentage points.
- Spectrogram gradient orientations: 6.6933 percentage points.

Perturbing fine velocity bands or gradient orientations
restored the correct classification in 6 of 32 experiments
for each feature group separately.

Conversely, perturbing the DCT descriptors increased
incorrect-class support by 4.7785 percentage points on
average, indicating that these descriptors opposed the
incorrect decision under the chosen perturbation procedure.

The results suggest overlap between the learned
representations of drinking and picking activities.
They do not establish the precise physical cause of
the misclassification.

## 6. Clinical trust and limitations

EchoGuard demonstrates the potential of contactless radar
for activity recognition and fall detection while avoiding
the need for conventional camera imagery.

Its hierarchical architecture separates general activity
recognition from specialised discrimination between
two frequently confused activities.

Across both five-fold subject-independent validation
partitions, V8 correctly detected 146 of 150 falls,
corresponding to a recall of 97.33%.

Nevertheless, four falls were missed in each evaluation.
A high aggregate score therefore does not establish
clinical reliability or guarantee safe operation.

Performance also varies across recording sites.
In the alternative grouped evaluation, Macro F1 was
0.893131 at site E and 0.882990 at site F.

These results highlight the importance of environmental
variability and further external validation.

Global and local explanations provide useful evidence about
model behaviour, but they do not constitute causal or
clinical explanations. Donor-based feature perturbations
can create combinations that do not correspond to
physically realistic radar recordings.

The diagnostic class-support measure used in the local
analysis should not be interpreted as a validated clinical
confidence probability.

A future real-world deployment would require prospective
validation, assessment of false alarms and missed falls,
continuous-stream testing, uncertainty management, and
appropriate human oversight.

EchoGuard should therefore be considered a research
prototype supporting potential monitoring applications,
rather than an autonomous clinical safety system.

## 7. Reproducibility

Implementation:

- src/interpretability_v1.py
- src/explainability_v2.py

Generated local evidence:

- outputs/interpretability_v1/model_comparison.csv
- outputs/explainability_v2/global_importance.csv
- outputs/explainability_v2/global_permutation_details.csv
- outputs/explainability_v2/local_cases.csv
- outputs/explainability_v2/local_explanations.csv
- outputs/explainability_v2/global_importance.png
- outputs/explainability_v2/correct_fall.png
- outputs/explainability_v2/incorrect_activity.png

All explanations use labelled training recordings and
subject-independent validation.

Competition data and generated sample-level outputs
remain excluded from version control.
