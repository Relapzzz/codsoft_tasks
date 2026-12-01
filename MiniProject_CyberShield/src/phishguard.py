"""PhishGuard inference: hybrid model + reputation layer + SHAP explanations."""
import warnings

import joblib
import numpy as np
import pandas as pd

from . import MODELS_DIR
from .reputation import check
from .url_features import BINARY_FEATURES, FEATURE_LABELS, featurize, normalize_url, split_url

PHISHING, SUSPICIOUS, SAFE = "Phishing / Malicious", "Suspicious", "Looks Safe"
T_PHISHING, T_SUSPICIOUS, T_RESTRICTED = 0.7, 0.3, 0.9


def decide(p: float, trusted) -> str:
    """Final verdict from P(malicious) and the reputation result."""
    if trusted is True or (trusted == "restricted" and p < T_RESTRICTED):
        return SAFE
    if p >= T_PHISHING:
        return PHISHING
    if p >= T_SUSPICIOUS:
        return SUSPICIOUS
    return SAFE


def format_value(name: str, value) -> str:
    if name == "ngram_score":
        return f"{value:.0%} malicious-looking"
    if name in BINARY_FEATURES:
        return "yes" if value else "no"
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.2f}"


class PhishGuard:
    def __init__(self, path=MODELS_DIR / "phishguard.joblib"):
        b = joblib.load(path)
        self.vectorizer, self.text_model = b["vectorizer"], b["text_model"]
        self.hybrid, self.allowlist = b["hybrid"], b["allowlist"]
        self.feature_names = b["feature_names"]
        self._explainer = None

    def features(self, urls) -> pd.DataFrame:
        urls = list(urls)
        F = featurize(urls)
        T = self.vectorizer.transform([normalize_url(u) for u in urls])
        return F.assign(ngram_score=self.text_model.predict_proba(T)[:, 1])

    def predict_proba(self, urls) -> np.ndarray:
        return self.hybrid.predict_proba(self.features(urls))[:, 1]

    def reputation(self, url):
        host, rest = split_url(url)
        return check(host, self.allowlist, rest)

    def scan(self, url: str) -> dict:
        H = self.features([url])
        p = float(self.hybrid.predict_proba(H)[0, 1])
        trusted, note = self.reputation(url)
        return {"url": url, "normalized": normalize_url(url), "probability": p,
                "verdict": decide(p, trusted), "trusted": trusted, "reputation": note,
                "features": H.iloc[0]}

    def scan_many(self, urls) -> pd.DataFrame:
        urls = [str(u).strip() for u in urls if str(u).strip()]
        p = self.predict_proba(urls)
        reps = [self.reputation(u) for u in urls]
        return pd.DataFrame({
            "url": urls,
            "malicious_probability": np.round(p, 4),
            "verdict": [decide(pi, t) for pi, (t, _) in zip(p, reps)],
            "reputation": [note or "" for _, note in reps],
        })

    def explain(self, features: pd.Series) -> pd.DataFrame:
        """SHAP values (log-odds) of one URL, strongest first."""
        if self._explainer is None:
            import shap
            self._explainer = shap.TreeExplainer(self.hybrid)
        with warnings.catch_warnings():                 # LightGBM output-format notice
            warnings.simplefilter("ignore", UserWarning)
            sv = self._explainer.shap_values(features.to_frame().T.astype(float))
        sv = np.asarray(sv[1] if isinstance(sv, list) else sv).reshape(-1)
        df = pd.DataFrame({
            "feature": self.feature_names,
            "label": [FEATURE_LABELS.get(f, f) for f in self.feature_names],
            "value": features.values,
            "shap": sv,
        })
        df["shown"] = [format_value(f, v) for f, v in zip(df.feature, df.value)]
        return df.reindex(df.shap.abs().sort_values(ascending=False).index).reset_index(drop=True)
