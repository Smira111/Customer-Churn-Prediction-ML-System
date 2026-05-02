"""
pipeline.py - ColumnTransformer preprocessing pipeline.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from features import NUM_FEATURES, CAT_FEATURES


class CastToString(BaseEstimator, TransformerMixin):
    """Cast DataFrame columns (including bool) to string for OHE."""
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        import pandas as pd
        if hasattr(X, "astype"):
            return X.astype(str)
        return np.array(X, dtype=str)


def build_preprocessor():
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("cast", CastToString()),
        ("ohe",  OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessor = ColumnTransformer([
        ("num", num_pipe, NUM_FEATURES),
        ("cat", cat_pipe, CAT_FEATURES),
    ])
    return preprocessor
