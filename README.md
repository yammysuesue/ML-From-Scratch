# ML from scratch

NumPy interview practice. Each `dayNN_topic/` package contains the implementation
and tests for one session. Start with `day01_regression_metrics/metrics.py`.

Coaching workflow, progress, mistakes, and interview notes live in:

- `.cursor/rules/ml-interview-coach.mdc`
- `PROGRESS.md`
- `MISTAKES.md`
- `INTERVIEW_QUESTIONS.md`

## Windows / Cursor
Open the extracted folder in Cursor. In its PowerShell terminal run

    py -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe -m unittest day01_regression_metrics.test_metrics.Metrics.test_mse -v
    .\.venv\Scripts\python.exe -m unittest day02_preprocessing.test_preprocessing.ZScoreStandardize.test_standard_example -v
    .\.venv\Scripts\python.exe -m unittest day02_preprocessing.test_preprocessing.MinMaxNormalize.test_standard_example -v
    .\.venv\Scripts\python.exe -m unittest -v

If your `.venv` is one level above this repository, use `..\.venv\Scripts\python.exe`
from the repository root instead. No environment activation is needed.

## First session
- [x] MSE. Square each residual, then average.
- [x] MAE. Use absolute residuals.
- [x] RMSE. Reuse MSE.
- [x] R squared. Compare residual sum of squares to variation around the mean. Reject constant targets for this exercise.
- [x] Explain time, auxiliary space and why shape checks prevent broadcasting bugs.

## Second session
- [ ] Exercise 05. Z-score standardization with population standard deviation. Map constant features to zero.
- [ ] Exercise 06. Min-max normalization onto `[0, 1]`. Map constant features to zero.
- [ ] Optional follow-up. Fit scaling parameters on training data and apply them to unseen data.

## Next sessions
- [ ] Linear regression using least squares. Test collinear inputs.
- [ ] Batch gradient descent. Compare predictions against least squares.
- [ ] Logistic regression. Test extreme logits.

## Daily GitHub sync
At the end of each practice day, the coach runs tests, updates the learning
logs, and commits and pushes the session's work to `origin/main`. The coach
verifies the remote commit and reports any sync failure in chat.
