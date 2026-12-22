# Interview Questions

Record a question only after the student has attempted it.

| Interview question | Topic | My initial answer summary | Corrected English answer | Key concepts | Review status |
| --- | --- | --- | --- | --- | --- |
| Should you standardize before or after splitting the dataset, and why? | 05: Data leakage | Split first, but suggested each split should use its own statistics. | Split first. Fit the scaler on training data only and use those same statistics for both sets. Otherwise test data influences training or the feature scales differ. | Fit vs. transform; leakage; consistent feature scales | Revisit 2026-12-23 |
| Must test features have mean zero and unit standard deviation after training-based scaling? | 05: Test-set moments | Correctly noted that sample statistics differ; suggested test data may be external. | Not necessarily. Even samples from the same distribution can have different means and standard deviations due to sampling variability. | Sampling variability vs. distribution shift | Revisit 2026-12-23 |
| Why does scaling matter for KNN but generally not for decision trees? | 05-06: Feature scaling | Correctly contrasted distances with threshold splits; did not explain order preservation. | Rescaling one feature can change which neighbors are closest. Positive affine scaling preserves feature order, so an axis-aligned tree can make the same splits with adjusted thresholds. | Relative scale; feature order; impurity reduction | Revisit 2026-12-23 |
| Why can standardization speed up gradient descent in linear regression? | 05: Conditioning | Explained zigzagging and eigenvalue spread but assumed round contours and a larger stable step. | Standardization often improves conditioning by balancing feature scales. Correlation can still cause elongated contours. The largest Hessian eigenvalue determines the stable step-size limit. | Conditioning vs. curvature; correlation | Revisit 2026-12-23 |
