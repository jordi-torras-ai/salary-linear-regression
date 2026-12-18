"""Regression checks for the original classroom split and the portable model."""
import json
import unittest

import numpy as np
import pandas as pd

from salary import OUT, coefficients, estimate, evaluate, fit, load_data


class SalaryCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = load_data()
        cls.model, cls.train, cls.test = fit(cls.df)
        cls.params = coefficients(cls.model, cls.train)
        cls.errors, cls.metrics = evaluate(cls.model, cls.test)

    def test_sampling(self):
        self.assertEqual(self.df.shape, (30,2))
        self.assertEqual(self.df.duplicated().sum(), 0)
        self.assertEqual(len(self.train), 24)
        self.assertFalse(set(self.test.index) & set(self.train.index))
        self.assertEqual(sorted(self.test.index), [8,9,15,17,23,27])
        self.assertEqual(list(self.model.feature_names_in_), ['YearsExperience'])

    def test_only_training_rows_influence_fit(self):
        changed = self.df.copy()
        changed.loc[self.test.index, 'Salary'] += 50000
        refit, train, _ = fit(changed)
        self.assertEqual(self.params, coefficients(refit,train))
        self.assertAlmostEqual(self.params['slope'], 9423.815323030976, places=6)
        self.assertAlmostEqual(self.params['intercept'], 24380.201479473704, places=6)

    def test_results(self):
        self.assertAlmostEqual(self.metrics['r2'], 0.9024461774, places=8)
        self.assertAlmostEqual(self.metrics['mse'], 49830096.8559, places=3)
        self.assertAlmostEqual(self.metrics['mae'], 6286.4538308, places=5)
        self.assertAlmostEqual(self.metrics['rmse'], 7059.0436219, places=5)
        self.assertEqual(self.errors.residual.abs().le(5000).sum(), 3)
        self.assertEqual(self.errors.residual.abs().idxmax(), 23)
        np.testing.assert_allclose(self.errors.Salary-self.errors.predicted,self.errors.residual)
        self.assertEqual(self.df.loc[8,'Salary']-self.df.loc[7,'Salary'], 10000)

    def test_saved_files(self):
        params = json.loads((OUT/'model.json').read_text())
        data = pd.DataFrame({'YearsExperience':np.arange(151)/10})
        output = [estimate(params,x)[0] for x in data.YearsExperience]
        np.testing.assert_allclose(output, self.model.predict(data), atol=1e-8)
        self.assertAlmostEqual(estimate(params,8.5)[0],104482.63172524,places=5)
        pd.testing.assert_frame_equal(pd.read_csv(OUT/'test_predictions.csv',index_col=0),self.errors)
        saved = json.loads((OUT/'metrics.json').read_text())
        self.assertAlmostEqual(saved['test']['rmse'],self.metrics['rmse'])

    def test_experience_range(self):
        for years in [1.2, 8.5, 10.6]:
            self.assertFalse(estimate(self.params,years)[1])
        for years in [0, 1.1, 10.7, 12]:
            self.assertTrue(estimate(self.params,years)[1])
        for years in [-1, np.inf, np.nan]:
            with self.assertRaises(ValueError):
                estimate(self.params,years)


if __name__ == '__main__':
    unittest.main()
