"""Make the interactive exercise work offline, including downloads."""
import base64
import io
import json
import zipfile

from salary import RAW, OUT, ROOT, load_data, fit, evaluate, coefficients, estimate

SITE = ROOT / 'site'
KAGGLE = 'https://www.kaggle.com/datasets/abhishek14398/salary-dataset-simple-linear-regression'
REPO = 'https://github.com/jordi-torras-ai/salary-linear-regression'
COLAB = 'https://colab.research.google.com/github/jordi-torras-ai/salary-linear-regression/blob/main/Salary-Regression.ipynb'


def encode(data):
    return base64.b64encode(data).decode('ascii')


def python_archive():
    files = [ROOT / f for f in ('README.md','Salary-Regression.ipynb','Salary_dataset.csv',
                               'salary.py','test_salary.py','requirements.txt')]
    files += [OUT / f for f in ('model.json','metrics.json','training.csv','test_predictions.csv','regression.png')]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as archive:
        for path in files:
            info = zipfile.ZipInfo(path.relative_to(ROOT).as_posix())
            archive.writestr(info, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    return encode(buf.getvalue())


def payload():
    df = load_data()
    splits = []
    for seed in [42,0,1,2,3]:
        model, train, test = fit(df,seed)
        _, scores = evaluate(model, test)
        params = coefficients(model,train)
        if seed==42:
            saved = json.loads((OUT/'model.json').read_text())
            assert abs(saved['intercept']-params['intercept']) < 1e-6
            assert abs(saved['slope']-params['slope']) < 1e-6
        splits.append(dict(seed=seed,rmse=scores['rmse'],r2=scores['r2'],
                           at_8_5=estimate(params,8.5)[0]))
    _, train, test = fit(df)
    def rows(group):
        return [dict(id=i, x=x, y=y) for i,x,y in group.sort_index().itertuples(name=None)]
    return json.dumps(dict(train=rows(train), test=rows(test), splits=splits),allow_nan=False)


def build():
    page = (SITE/'template.html').read_text()
    contents = {
        'KAGGLE':KAGGLE, 'COLAB':COLAB, 'REPO':REPO, 'DATA':payload(),
        'FILE':encode(RAW.read_bytes()),'ZIP':python_archive(),
        'CSS':(SITE/'style.css').read_text(),'JS':(SITE/'story.js').read_text(),
        'COVER':encode((SITE/'office.png').read_bytes()),'FONT':encode((SITE/'inter.woff2').read_bytes()),
        'LOGO':encode((SITE/'eada.png').read_bytes()),'LICENSE':(SITE/'Inter-LICENSE.txt').read_text()
    }
    for key, value in contents.items():
        marker = '{{'+key+'}}'
        assert marker in page
        page = page.replace(marker, value)
    (ROOT/'index.html').write_text(page)
    print(f'Standalone exercise saved to index.html ({len(page)/1e6:.1f} MB)')


if __name__ == '__main__':
    build()
