"""Network IDS inference: saved pipeline + zero-day sensitive mode + SHAP explanations."""
import joblib
import numpy as np
import pandas as pd

from . import MODELS_DIR
from .ids_data import FEATURES
from .train_ids import sensitive_predict, shap_values_3d


class IntrusionDetector:
    def __init__(self, path=MODELS_DIR / "ids_model.joblib"):
        b = joblib.load(path)
        self.pipe, self.tau, self.classes = b["pipeline"], b["tau"], b["classes"]
        self.model_name, self.feature_names = b["model_name"], b["feature_names"]
        self._explainer = None

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.pipe.predict_proba(df[FEATURES])

    def predict(self, df: pd.DataFrame, sensitive=True):
        """-> (class indices, class probabilities)"""
        proba = self.predict_proba(df)
        pred = sensitive_predict(proba.copy(), self.tau) if sensitive else proba.argmax(1)
        return pred, proba

    def explain(self, row: pd.DataFrame, class_idx: int) -> pd.Series:
        """SHAP values of one connection for the given class, strongest first."""
        if self._explainer is None:
            import shap
            self._explainer = shap.TreeExplainer(self.pipe["clf"])
        Xt = self.pipe["prep"].transform(row[FEATURES])
        sv = shap_values_3d(self._explainer, Xt)[0, :, class_idx]
        s = pd.Series(sv, index=self.feature_names)
        return s.reindex(s.abs().sort_values(ascending=False).index)
