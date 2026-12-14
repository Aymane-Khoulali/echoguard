# EchoGuard V177 model card

[Back to EchoGuard](../README.md)

| Field | Specification |
|---|---|
| Author | Aymane Khoulali |
| Version | Frozen V177 competition submission |
| Intended use | Research on recognizing daily activities and forward falls in individual FMCW radar recordings |
| Inputs | One raw complex I/Q recording from the official radar setup |
| Outputs | Six class probabilities and one class label per recording |
| Model family | Physics-informed classical ensemble with MiniRocket, XGBoost, calibrated specialist and residual logistic regression |
| Evaluation | Four subject-disjoint grouped partitions, pooled leave-one-site-out validation and held-out competition scoring |
| Development constraints | No neural networks, pretrained models, external training data or fitting on the competition test data |

## Reliability and scope

Picking up an object and drinking can produce similar patterns. Fall recall on competition training validation was 146/150 in each protocol. A deployment would require continuous-stream data, prospective validation and measurement of false alarms over time. Performance for new hardware, everyday uncontrolled environments, demographics and orientations cannot be inferred from the competition results.

The model is intended for research evaluation. Treat probability and coverage plots as cohort-specific diagnostics. Using EchoGuard for diagnosis, medical triage, emergency alerts or autonomous safety decisions falls outside the evaluated scope.

## Data governance

The data was provided for hackathon use. Use organizer-approved access, keep derived record-level artifacts private, and avoid attempts to identify subjects or recording origins. Contactless sensing avoids camera imagery while still generating records of human activity that require careful handling.

The competition submission used an optional interpretability supplement in the same notebook. It included global and case-level analysis, failure analysis and a clinical trust discussion.
