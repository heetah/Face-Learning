# D: PCA + Bayes / LDA + Bayes (A0, training-only)

- Data: private train_dataset.mat (200 samples; NOT committed)
- Splits: private fold_manifest.csv; group-stratified 5-fold, twister seed 2026
- Fold fitting: PCA / LDA / Gaussian NB fit on train rows only
- Bayes: DistributionNames=normal; Prior=empirical; woman positive
- Train augmentation: none; validation variant: original
- MATLAB release: 2026b
- Input SHA-256: `40ab36c8a47a4336fc2434579fe3f2f515c58d809f48210c18f68aab3ec781b0`
- Fold manifest SHA-256: `60a3060d46d781fc638789fb327584ad23f508f25a78e70bac1fd98123d830d1`
- Aggregate chart generation: runDFormalMAT -> runDPipeline -> pipelineTemplate
- Scope: five-fold training validation; NOT independent formal test

| Method | Accuracy mean | Accuracy SD | AUC mean | AUC SD | q max | Gaussian parameters |
|---|---:|---:|---:|---:|---:|---:|
| PCA + Bayes | 0.6000 | 0.0250 | 0.6845 | 0.1126 | 159 | 636 |
| LDA + Bayes | 0.8950 | 0.0371 | 0.9635 | 0.0250 | 1 | 4 |

Private per-fold predictions, IDs, manifests and run_config.json are not uploaded.

## PCA + Bayes conflict evidence
- Source: reproduceA0ConflictEvidence (same MAT and same fold manifest)
- q studied: 20, 50, 100, 159
- Figure: d_pca_bayes_conflict_evidence.png
- Historical A0 reference: 2026-12-07 diagnosis CSVs (not substituted for current results)
- Private detailed results: not uploaded to Git
