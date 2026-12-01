import numpy as np
from src.generate_data import generate_dataset
from src.train import build_preprocessor, build_models, choose_threshold
from sklearn.pipeline import Pipeline

def test_generated_dataset_schema_and_reproducibility():
    first = generate_dataset(n_samples=300, random_state=7)
    second = generate_dataset(n_samples=300, random_state=7)
    assert first.equals(second)
    assert first.shape == (300, 21)
    assert set(first["churn"].unique()).issubset({0, 1})
    assert first.isna().sum().sum() == 0

def test_preprocessor_and_classifier_fit():
    df = generate_dataset(n_samples=300, random_state=9)
    X, y = df.drop(columns="churn"), df["churn"]
    model = Pipeline([
        ("preprocessor", build_preprocessor(X)),
        ("model", build_models()["Logistic Regression"])
    ])
    model.fit(X, y)
    probabilities = model.predict_proba(X.iloc[:10])[:, 1]
    assert probabilities.shape == (10,)
    assert np.all((probabilities >= 0) & (probabilities <= 1))

def test_threshold_is_valid():
    threshold = choose_threshold(np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.6, 0.9]))
    assert 0.20 <= threshold <= 0.80
