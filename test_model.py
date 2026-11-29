import unittest
from pathlib import Path
import json
import joblib
import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent

class DeploymentChecks(unittest.TestCase):
    def test_saved_pipeline_accepts_raw_categories(self):
        model = joblib.load(ROOT / 'model.joblib')
        data = pd.read_csv(ROOT / 'clientes_historicos.csv').head(3)
        X = data[list(model.feature_names_in_)]
        probabilities = model.predict_proba(X)
        self.assertEqual(probabilities.shape, (3, 2))
        self.assertTrue(((probabilities >= 0) & (probabilities <= 1)).all())
        self.assertTrue(set(model.predict(X)).issubset({0, 1}))

    def test_form_produces_a_probability(self):
        app = AppTest.from_file(str(ROOT / 'app.py')).run(timeout=30)
        self.assertEqual(len(app.exception), 0)
        app.button[0].click().run(timeout=30)
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.metric), 1)
        self.assertIn('%', app.metric[0].value)

    def test_metrics_correspond_to_holdout(self):
        metrics = json.loads((ROOT / 'metrics.json').read_text())
        self.assertEqual(metrics['train_rows'] + metrics['test_rows'], 1500)
        self.assertEqual(metrics['test_rows'], 300)
        self.assertEqual(sum(map(sum, metrics['confusion_matrix'])), 300)

if __name__ == '__main__':
    unittest.main()

