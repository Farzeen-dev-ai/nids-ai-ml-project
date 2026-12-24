"""
ml/pipeline.py

Builds a unified scikit-learn Pipeline encapsulating a ColumnTransformer preprocessor
and estimator to strictly prevent data leakage across cross-validation folds.
"""

from typing import List, Optional
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_preprocessor(numeric_features: Optional[List[str]] = None) -> ColumnTransformer:
    """
    Constructs the ColumnTransformer preprocessor with one numeric branch:
    SimpleImputer(strategy="median", keep_empty_features=True) -> StandardScaler().
    Uses verbose_feature_names_out=False to preserve exact input feature names.
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
        ]
    )

    columns = (
        numeric_features
        if numeric_features is not None
        else make_column_selector(dtype_include="number")
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, columns),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor


def build_nids_pipeline(
    random_state: int = 42,
    numeric_features: Optional[List[str]] = None,
) -> Pipeline:
    """
    Constructs a unified, atomic scikit-learn Pipeline with:
    1. preprocessor: ColumnTransformer applying median imputation + standard scaling to numeric features
    2. classifier: RandomForestClassifier (n_jobs=1 to allow outer multiprocessing)
    """
    nids_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(numeric_features=numeric_features)),
            (
                "classifier",
                RandomForestClassifier(
                    random_state=random_state,
                    n_jobs=1,  # Outer GridSearchCV handles multiprocessing via n_jobs=-1
                ),
            ),
        ]
    )
    return nids_pipeline


if __name__ == "__main__":
    pipeline = build_nids_pipeline()
    print("[ml.pipeline] Successfully constructed pipeline:")
    for step_name, step_obj in pipeline.steps:
        print(f"  - Step: {step_name} -> {step_obj}")
