"""Định nghĩa các mô hình (mục 5.3 và 6.4 của notebook)."""
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from .config import SEED


def build_random_forest(seed: int = SEED) -> Pipeline:
    return Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=150,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed,
        )),
    ])


def build_hist_gradient_boosting(seed: int = SEED) -> Pipeline:
    return Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.08,
            max_leaf_nodes=31,
            min_samples_leaf=30,
            l2_regularization=1.0,
            early_stopping=True,
            class_weight="balanced",
            random_state=seed,
        )),
    ])


def build_models(seed: int = SEED) -> dict[str, Pipeline]:
    return {
        "Random Forest": build_random_forest(seed),
        "HistGradientBoosting": build_hist_gradient_boosting(seed),
    }


def build_baseline() -> DummyClassifier:
    return DummyClassifier(strategy="most_frequent")
