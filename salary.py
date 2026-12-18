"""Reproduce the EADA classroom regression and estimate salaries in example units."""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
RAW = ROOT / 'Salary_dataset.csv'
OUT = ROOT / 'results'
SHA256 = '09945d4b4876ad48c834a9b7cca91b3555d8487bab0eee13bf6d178a996c60fe'


def load_data():
    if hashlib.sha256(RAW.read_bytes()).hexdigest() != SHA256:
        raise ValueError('Check that Salary_dataset.csv matches the original Kaggle file.')
    # The unnamed first column is a source row number. Never use it to predict pay.
    df = pd.read_csv(RAW, index_col=0)
    df.index.name = 'row_id'
    assert list(df.columns) == ['YearsExperience', 'Salary']
    assert df.index.is_unique and np.isfinite(df.to_numpy()).all()
    return df


def fit(df, seed=42):
    train, test = train_test_split(df, test_size=0.20, random_state=seed)
    model = LinearRegression()
    model.fit(train[['YearsExperience']], train['Salary'])
    return model, train, test


def evaluate(model, rows):
    predicted = model.predict(rows[['YearsExperience']])
    actual = rows['Salary']
    errors = rows.assign(predicted=predicted, residual=actual-predicted)
    mse = mean_squared_error(actual, predicted)
    metrics = dict(n=len(rows), mae=mean_absolute_error(actual, predicted),
                   mse=mse, rmse=float(np.sqrt(mse)), r2=r2_score(actual, predicted))
    return errors.sort_index(), metrics


def coefficients(model, train):
    return dict(feature='YearsExperience', target='Salary',
                intercept=float(model.intercept_), slope=float(model.coef_[0]),
                minimum=round(float(train.YearsExperience.min()), 10),
                maximum=round(float(train.YearsExperience.max()), 10))


def estimate(params, years):
    if not np.isfinite(years) or years < 0:
        raise ValueError('Years of experience must be a finite, non-negative number.')
    value = params['intercept'] + params['slope'] * years
    outside = not params['minimum'] <= years <= params['maximum']
    return value, outside


def plot_results(model, train, test_errors):
    import matplotlib.pyplot as plt
    plum, teal, rust = '#40283f', '#126e76', '#ba522a'
    with plt.rc_context({'text.color':plum, 'axes.spines.top':False, 'axes.spines.right':False,
                         'axes.titlelocation':'left', 'axes.titleweight':'bold', 'font.size':10}):
        fig, (main, errors) = plt.subplots(1, 2, figsize=(12, 4.8), layout='constrained')
        main.scatter(train.YearsExperience, train.Salary, color=teal, label='Training (24)')
        main.scatter(test_errors.YearsExperience, test_errors.Salary, marker='D',
                     color=rust, label='Test (6)', zorder=4)
        line_x = np.array([train.YearsExperience.min(), train.YearsExperience.max()])
        main.plot(line_x, model.intercept_ + model.coef_[0]*line_x, color=plum, label='Fitted line')
        main.vlines(test_errors.YearsExperience, test_errors.predicted, test_errors.Salary,
                    color=rust, linestyles='dashed')
        main.set(title='Fit on 24 salaries',xlabel='Years of experience',ylabel='Salary (classroom $)')
        main.legend(frameon=False)
        r = test_errors.sort_values('YearsExperience')
        errors.barh([f'{x:.1f}' for x in r.YearsExperience], r.residual,
                    color=[teal if v>=0 else rust for v in r.residual])
        errors.axvline(0,color=plum,lw=1)
        errors.invert_yaxis()
        errors.set(title='Check six unseen salaries',xlabel='Actual minus predicted (classroom $)',
                   ylabel='Years of experience')
        return fig


def train_case():
    OUT.mkdir(exist_ok=True)
    df = load_data()
    model, train, test = fit(df)
    training, train_metrics = evaluate(model, train)
    testing, test_metrics = evaluate(model, test)
    params = coefficients(model, train)
    report = dict(seed=42, data_sha256=SHA256, training=train_metrics, test=test_metrics,
                  example_years=8.5, example_salary=estimate(params, 8.5)[0])
    for name, obj in [('model',params),('metrics',report)]:
        (OUT/f'{name}.json').write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')
    training.to_csv(OUT/'training.csv')
    testing.to_csv(OUT/'test_predictions.csv')
    fig = plot_results(model, train, testing)
    fig.savefig(OUT/'regression.png', dpi=150)
    import matplotlib.pyplot as plt
    plt.close(fig)
    print(json.dumps(report,indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command',required=True)
    commands.add_parser('train')
    prediction = commands.add_parser('predict')
    prediction.add_argument('years',type=float,nargs='+')
    args = parser.parse_args()
    if args.command=='train':
        train_case()
        return
    params = json.loads((OUT/'model.json').read_text())
    for years in args.years:
        try:
            value, outside = estimate(params, years)
        except ValueError as exc:
            parser.error(str(exc))
        flag = ' · extrapolation beyond training range' if outside else ''
        print(f'{years:g} years → ${value:,.2f} in classroom units{flag}')


if __name__ == '__main__':
    main()
