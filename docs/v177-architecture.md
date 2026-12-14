# V177 architecture

[Back to EchoGuard](../README.md)

## FMCW radar processing

The 128 complex I/Q samples in each chirp form the fast-time axis. The range FFT transforms that axis into range bins. Moving target indication (MTI) reduces static clutter across chirps. A short-time Fourier transform along slow time resolves changing Doppler content, and micro-Doppler morphology describes motion over the recording. The model also uses recording-level energy, timing, range and velocity descriptors. Radial velocity and range-centroid changes are proxies for motion along the radar’s viewing axis.

A second pathway retains the complex residual removed by standard MTI. It subtracts the MTI output from the centered range signal, then summarizes strong and weak range partitions in four slow-time bands spanning 0.25–0.75, 0.75–2, 2–4, and 4–8 Hz. The extractor produces 96 descriptors. The final residual classifier uses the 64 temporal descriptors, eight per partition and band combination.

## Frozen model

| Step | Implementation |
|---|---|
| General classification | Mix V58, augmented MiniRocket and XGBoost probabilities in proportions 0.375, 0.375 and 0.25. V58 is the inherited physical/spectral ensemble. |
| Conditional specialist | Blend 25% of the calibrated specialist probabilities into the conditional picking/drinking distribution. Preserve total class-4/5 probability mass and leave the other classes untouched at this step. This yields V148. |
| Residual classifier | Fit StandardScaler and class-balanced logistic regression with C = 0.1 on the 64 temporal descriptors. |
| Final fusion | Temper the residual evidence relative to training-fold class prevalence, then normalize across all six classes. |

The general mixture weights apply before the two downstream operations. For normalized V148 probabilities $P$, normalized residual probabilities $R$, and training class frequencies $\pi$, the class-wise fused result is

$$
p_{177} = \operatorname{softmax}\left[\log\max(P,10^{-6})+0.1\left(\log\max(R,10^{-6})-\log\pi\right)\right].
$$

The implementation recovers the residual distribution from the historical arithmetic blend as part of its parity checks. When residual probabilities equal the prior, they contribute zero class preference, subject to clipping. The evidence correction carries no Bayesian calibration guarantee.

## Training-only augmentation

MiniRocket transforms a fixed 48 × 32 sequence representation. It uses 10,000 requested kernels, up to 32 dilations per kernel and seed 42. The transform and float64 standardization are fit on original training sequences. The logistic regression head (C = 0.01, L-BFGS) trains on each original sequence and two smooth time-deformed copies at amplitudes −0.10 and +0.10. Each copy, including the original, receives weight 1/3. The duplicate-copy control tests the effect of weighted replication. Held-out and test sequences are transformed with the training fit and used as recorded.
