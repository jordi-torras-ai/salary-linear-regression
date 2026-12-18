# Predicting salaries with linear regression

**AI as a Strategic Business Tool · Case 03 · Jordi Torras · EADA**

A finance team needs a first budget estimate for a role requiring 8.5 years of experience. Thirty records are available. Can one fitted line give the team a useful estimate? What might it miss?

**[Start the interactive exercise](https://jordi-torras-ai.github.io/salary-linear-regression/)** · [Run in Google Colab](https://colab.research.google.com/github/jordi-torras-ai/salary-linear-regression/blob/main/Salary-Regression.ipynb) · [Download all files](https://github.com/jordi-torras-ai/salary-linear-regression/archive/refs/heads/main.zip)

[![Salary planning exercise at EADA](https://raw.githubusercontent.com/jordi-torras-ai/salary-linear-regression/main/site/preview.png)](https://jordi-torras-ai.github.io/salary-linear-regression/)

## Classroom exercise

Open the [interactive case](https://jordi-torras-ai.github.io/salary-linear-regression/) in a browser. No sign-in or Python installation is needed. To work offline, download the full ZIP, extract it and open `index.html`. The smaller Python ZIP at the end of the exercise includes the original data, notebook, fitted model, code, tests and results.

1. **Make a first estimate.** Inspect the 24 training salaries. Enter a first guess for the role before seeing the fitted model.
2. **Fit a line.** Move the intercept and slope sliders. Try to bring training RMSE below $6,000. Select **Fit least squares** and compare the two training errors. The model uses only the 24 training records.
3. **Predict.** Try 8.5, 3.3, 0 and 12 years. Which estimates extend beyond the observed range? Why is the slope a poor basis for promising a raise?
4. **Test.** Inspect the residuals for the six held-out salaries. Set a tolerance of $5,000, then $10,000. How many predictions fall within each tolerance? Export the table. Expand the split comparison to investigate how sensitive the results are to six observations.
5. **Advise the finance team.** Explain why two people with the same experience can have different salaries. Write a recommendation, including a limitation and a next step. Download the brief before leaving the page. It includes your first guess, the 8.5-year estimate and your chosen error tolerance.

The exercise uses a fictional planning scenario. The dataset does not identify a currency, pay period, role, region or market date. We use annual dollars as an illustrative convention. The records cannot establish a current market rate, a fair individual offer or the causal effect of experience.

## Notebook

[Open Salary-Regression.ipynb in Google Colab](https://colab.research.google.com/github/jordi-torras-ai/salary-linear-regression/blob/main/Salary-Regression.ipynb) and select **Runtime → Run all**. Change the trial coefficients, `years` and `tolerance` to explore other cases. The notebook reads the included CSV or fetches a checksum-verified copy from this repository. For offline use, open the notebook in Jupyter with the CSV alongside it. The notebook exports `my_test_predictions.csv` in the working directory.

## Run locally

The reference run uses Python 3.12. If you already extracted the ZIP, open a terminal in its folder and skip the first two commands.

```sh
git clone https://github.com/jordi-torras-ai/salary-linear-regression.git
cd salary-linear-regression
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python salary.py predict 8.5 3.3 0 12
python salary.py train
python -m unittest -v test_salary.py
```

On Windows use `py -3.12 -m venv .venv` and activate with `.venv\Scripts\Activate.ps1` in PowerShell.

The `predict` command loads the saved coefficients and flags extrapolation. Training replaces the five files in `results/`. The standalone HTML fits the same line in JavaScript directly from the training records. The test chapter, prediction tool and downloaded brief always use the least-squares line, even while you experiment with a trial line.

| Output | Contents |
| --- | --- |
| `results/model.json` | Full-precision slope, intercept and training range |
| `results/metrics.json` | Split seed, source checksum, training and test metrics |
| `results/training.csv` | Training data with fitted values and residuals |
| `results/test_predictions.csv` | Six held-out predictions with actual salaries and residuals |
| `results/regression.png` | Fitted line and test error chart |

## Sources and interpretation

[Salary Dataset – Simple linear regression on Kaggle](https://www.kaggle.com/datasets/abhishek14398/salary-dataset-simple-linear-regression), Allena Venkata Sai Abhishek, version 1, CC0. The original course notebook by Jordi Torras supplies the 80/20 split with seed 42 and the 8.5-year example. The extra CSV index serves only to trace rows. Experience is the sole predictor.

<details>
<summary>Instructor notes and reference answers</summary>

- The fitted equation is approximately **24,380.20 + 9,423.82 × years**. Using full precision gives **$104,482.63** at 8.5 years. The intercept lies outside the 1.2–10.6 years observed.
- Training RMSE is $5,205.98. Test RMSE is $7,059.04, test MAE is $6,286.45 and test R² is 0.9024. Three of six predictions fall within $5,000 and five within $10,000. The largest miss is an underestimate of $11,215.13 at 8.3 years.
- A residual equals actual salary minus prediction. R² compares squared errors with the variation around the mean of the six test salaries. It is not a percentage of correct predictions or an error band.
- At 3.3 years the two recorded salaries are $54,446 and $64,446. Both receive the same estimate of $55,478.79. Ask what could account for the difference and what would be needed to evaluate fairness.
- Alternative random splits reuse records and illustrate sensitivity. Keep the original split for the main case. Avoid selecting a seed for its apparent performance.

</details>

To edit the page, use the full repository. Modify `site/` and run `python build.py`. Commit the rebuilt `index.html` with the sources. The page uses a generated office illustration, the EADA course logo and the Inter typeface with its bundled licence.
