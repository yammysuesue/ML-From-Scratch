# ML from scratch

NumPy interview practice. Each `dayNN_topic/` package contains the implementation
and tests for one session. Start with `day01_regression_metrics/metrics.py`.

## Windows / Cursor
Open the extracted folder in Cursor. In its PowerShell terminal run

    py -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe -m unittest day01_regression_metrics.test_metrics.Metrics.test_mse -v
    .\.venv\Scripts\python.exe -m unittest -v

If your `.venv` is one level above this repository, use `..\.venv\Scripts\python.exe`
from the repository root instead. No environment activation is needed.

## First session
- [ ] MSE. Square each residual, then average.
- [ ] MAE. Use absolute residuals.
- [ ] RMSE. Reuse MSE.
- [ ] R squared. Compare residual sum of squares to variation around the mean. Reject constant targets for this exercise.
- [ ] Explain time, auxiliary space and why shape checks prevent broadcasting bugs.

## Next sessions
- [ ] Standardize features using training column statistics. Handle zero variance.
- [ ] Linear regression using least squares. Test collinear inputs.
- [ ] Batch gradient descent. Compare predictions against least squares.
- [ ] Logistic regression. Test extreme logits.

## Save progress locally
Run git init -b main once if you downloaded the zip. Then run

    git add .
    git commit -m "Implement regression metrics and tests"
