"""Train, compare and save the PhishGuard models.

    python -m src.train_phishguard            # full run (includes the Char-CNN)
    python -m src.train_phishguard --no-cnn   # skip the slow deep-learning baseline
"""
import argparse
import json
import time

import joblib
import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from . import DATA_DIR, FIG_DIR, MODELS_DIR, REPORTS_DIR
from .phishguard import T_RESTRICTED
from .reputation import build_allowlist, check
from .url_features import FEATURE_LABELS, FEATURE_NAMES, featurize, normalize_url, split_url

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SEED = 42


def load_urls(path=DATA_DIR / "urls.csv") -> pd.DataFrame:
    df = pd.read_csv(path, keep_default_na=False)
    df["nurl"] = df["url"].map(normalize_url)
    df["y"] = (df["label"] == "bad").astype(int)
    n_labels = df.groupby("nurl")["y"].nunique()
    conflicting = n_labels[n_labels > 1].index
    clean = df[~df["nurl"].isin(conflicting)]
    print(f"Loaded {len(df):,} URLs; removed {len(df) - len(clean)} rows with conflicting labels "
          f"and {clean.duplicated('nurl').sum():,} duplicates")
    clean = clean.drop_duplicates("nurl").reset_index(drop=True)
    print(f"-> {len(clean):,} unique URLs, {clean.y.mean():.1%} malicious")
    return clean


def text_model():
    return LogisticRegression(C=5.0, solver="liblinear")


def scores(y, p, threshold=0.5) -> dict:
    pred = (p >= threshold).astype(int)
    return {"Accuracy": accuracy_score(y, pred), "Precision": precision_score(y, pred),
            "Recall": recall_score(y, pred), "F1": f1_score(y, pred),
            "ROC-AUC": roc_auc_score(y, p)}


def main(run_cnn=True, sample=None):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)
    t_start = time.time()

    # 1. data
    df = load_urls()
    if sample:                                       # quick smoke test on a subset
        df = df.sample(sample, random_state=SEED).reset_index(drop=True)
    tr, te = train_test_split(df, test_size=0.2, stratify=df.y, random_state=SEED)
    y_tr, y_te = tr.y.values, te.y.values
    print(f"Train {len(tr):,} / test {len(te):,}")

    # 2. features
    t0 = time.time()
    F_tr, F_te = featurize(tr.url), featurize(te.url)
    print(f"Lexical features: {F_tr.shape[1]} columns ({time.time() - t0:.0f}s)")
    tfidf = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=150_000,
                            sublinear_tf=True, min_df=3, dtype=np.float32)
    T_tr, T_te = tfidf.fit_transform(tr.nurl), tfidf.transform(te.nurl)
    print(f"TF-IDF matrix: {T_tr.shape}")

    results, probs = [], {}

    def record(name, family, p):
        probs[name] = p
        results.append({"Model": name, "Family": family, **scores(y_te, p)})
        r = results[-1]
        print(f"  {name:38s} F1={r['F1']:.4f}  AUC={r['ROC-AUC']:.4f}")

    # 3. models on the 40 lexical features
    print("Lexical-feature models")
    feature_models = {
        "Logistic Regression (features)": make_pipeline(StandardScaler(),
                                                        LogisticRegression(max_iter=2000)),
        "Decision Tree (features)": DecisionTreeClassifier(min_samples_leaf=5, random_state=SEED),
        "Random Forest (features)": RandomForestClassifier(n_estimators=200, n_jobs=-1,
                                                           random_state=SEED),
        "LightGBM (features)": lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05,
                                                  num_leaves=63, random_state=SEED, verbose=-1),
    }
    for name, m in feature_models.items():
        m.fit(F_tr, y_tr)
        record(name, "Lexical features", m.predict_proba(F_te)[:, 1])

    # 4. models on character n-grams
    print("Character n-gram models")
    nb = MultinomialNB(alpha=0.1).fit(T_tr, y_tr)
    record("Naive Bayes (char n-grams)", "Char n-grams", nb.predict_proba(T_te)[:, 1])
    svm = LinearSVC(C=0.5).fit(T_tr, y_tr)
    d = svm.decision_function(T_te)
    record("Linear SVM (char n-grams)", "Char n-grams", 1 / (1 + np.exp(-2 * d)))
    lr_text = text_model().fit(T_tr, y_tr)
    record("Logistic Regression (char n-grams)", "Char n-grams", lr_text.predict_proba(T_te)[:, 1])

    # 5. deep-learning baseline
    cnn_seconds = None
    if run_cnn:
        from .char_cnn import predict_char_cnn, train_char_cnn
        print("Char-CNN (3 epochs, CPU)")
        cnn, cnn_seconds = train_char_cnn(tr.nurl.tolist(), y_tr, epochs=3)
        record("Char-CNN (deep learning)", "Deep learning", predict_char_cnn(cnn, te.nurl.tolist()))

    # 6. hybrid: out-of-fold n-gram score stacked into LightGBM
    print("PhishGuard Hybrid (5-fold out-of-fold stacking)")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = cross_val_predict(text_model(), T_tr, y_tr, cv=skf, method="predict_proba",
                            n_jobs=5)[:, 1]
    hybrid = lgb.LGBMClassifier(n_estimators=800, learning_rate=0.05, num_leaves=63,
                                subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                random_state=SEED, verbose=-1)
    hybrid.fit(F_tr.assign(ngram_score=oof), y_tr)
    H_te = F_te.assign(ngram_score=lr_text.predict_proba(T_te)[:, 1])
    s_h = hybrid.predict_proba(H_te)[:, 1]              # P(malicious)
    record("PhishGuard Hybrid (stacked)", "Hybrid", s_h)

    res = pd.DataFrame(results).sort_values("F1", ascending=False).reset_index(drop=True)
    res.round(4).to_csv(REPORTS_DIR / "phishguard_results.csv", index=False)
    print("\n" + res.round(4).to_string(index=False))

    # 7. reputation layer
    allowlist = build_allowlist(DATA_DIR / "top10k.csv")
    print(f"\nAllow-list: {len(allowlist):,} registered domains")
    rep = [check(host, allowlist, rest) for host, rest in map(split_url, te.url)]
    trusted = np.array([t is True for t, _ in rep])
    restricted = np.array([t == "restricted" for t, _ in rep])
    overruled = trusted | (restricted & (s_h < T_RESTRICTED))
    pred = (s_h >= 0.5).astype(int)
    pred_rep = np.where(overruled, 0, pred)
    rep_scores = {
        "trusted_share": float(trusted.mean()),
        "false_alarms_removed": int(((pred == 1) & (pred_rep == 0) & (y_te == 0)).sum()),
        "malicious_passed": int(((pred == 1) & (pred_rep == 0) & (y_te == 1)).sum()),
        "precision": precision_score(y_te, pred_rep), "recall": recall_score(y_te, pred_rep),
        "f1": f1_score(y_te, pred_rep), "accuracy": accuracy_score(y_te, pred_rep),
    }
    print("Reputation layer:", {k: round(v, 4) for k, v in rep_scores.items()})

    # 8. SHAP global importance
    import shap
    shap_rows = H_te.sample(min(5000, len(H_te)), random_state=SEED)
    sv = shap.TreeExplainer(hybrid).shap_values(shap_rows)
    sv = np.asarray(sv[1] if isinstance(sv, list) else sv)
    importance = pd.Series(np.abs(sv).mean(0), index=H_te.columns).sort_values(ascending=False)
    importance.to_csv(REPORTS_DIR / "phishguard_shap_importance.csv", header=["mean_abs_shap"])

    # 9. persistence
    joblib.dump({"vectorizer": tfidf, "text_model": lr_text, "hybrid": hybrid,
                 "allowlist": allowlist, "feature_names": FEATURE_NAMES + ["ngram_score"]},
                MODELS_DIR / "phishguard.joblib", compress=3)
    best = res.iloc[0]
    metrics = {
        "n_raw": 420464, "n_urls": len(df), "n_train": len(tr), "n_test": len(te),
        "malicious_share": float(df.y.mean()),
        "best_model": best.Model, "accuracy": best.Accuracy, "precision": best.Precision,
        "recall": best.Recall, "f1": best.F1, "roc_auc": best["ROC-AUC"],
        "cnn_seconds": cnn_seconds, "reputation": rep_scores,
        "confusion_matrix": confusion_matrix(y_te, pred).tolist(),
    }
    (REPORTS_DIR / "phishguard_metrics.json").write_text(json.dumps(metrics, indent=2))

    make_figures(df, res, probs, y_te, pred, importance)
    print(f"\nSaved models/phishguard.joblib  (total {time.time() - t_start:.0f}s)")


def make_figures(df, res, probs, y_te, pred, importance):
    plt.rcParams.update({"figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False})

    counts = df.y.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5, 3.5))
    bars = ax.bar(["Benign", "Malicious"], counts.values, color=["#2a9d8f", "#e63946"])
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,}\n({v / counts.sum():.1%})",
                ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("URLs"); ax.set_ylim(0, counts.max() * 1.2)
    ax.set_title("URL dataset after cleaning")
    fig.tight_layout(); fig.savefig(FIG_DIR / "pg_class_balance.png"); plt.close(fig)

    r = res.sort_values("F1")
    colors = {"Hybrid": "#e63946", "Char n-grams": "#457b9d", "Deep learning": "#9b5de5",
              "Lexical features": "#2a9d8f"}
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(r.Model, r.F1, color=[colors[f] for f in r.Family])
    for i, v in enumerate(r.F1):
        ax.text(v + 0.003, i, f"{v:.4f}", va="center", fontsize=8)
    ax.set_xlim(max(0, r.F1.min() - 0.05), 1.0); ax.set_xlabel("F1-score (malicious class)")
    ax.set_title("PhishGuard - F1-score of every model (test set)")
    fig.tight_layout(); fig.savefig(FIG_DIR / "pg_f1_comparison.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 5))
    for name in res.Model:
        fpr, tpr, _ = roc_curve(y_te, probs[name])
        lw = 2.5 if "Hybrid" in name else 1.2
        ax.plot(fpr, tpr, lw=lw, label=f"{name} ({roc_auc_score(y_te, probs[name]):.4f})")
    ax.set_xlim(0, 0.1); ax.set_ylim(0.5, 1.0)
    ax.set_xlabel("False-positive rate"); ax.set_ylabel("True-positive rate")
    ax.set_title("PhishGuard - ROC curves (zoom: FPR <= 10%)"); ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout(); fig.savefig(FIG_DIR / "pg_roc_curves.png"); plt.close(fig)

    cm = confusion_matrix(y_te, pred)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12)
    ax.set_xticks([0, 1], ["Benign", "Malicious"]); ax.set_yticks([0, 1], ["Benign", "Malicious"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title("PhishGuard Hybrid - confusion matrix")
    fig.tight_layout(); fig.savefig(FIG_DIR / "pg_confusion_matrix.png"); plt.close(fig)

    top = importance.head(15)[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh([FEATURE_LABELS.get(f, f) for f in top.index], top.values, color="#e63946")
    ax.set_xlabel("mean |SHAP value| (log-odds)")
    ax.set_title("PhishGuard - global feature importance")
    fig.tight_layout(); fig.savefig(FIG_DIR / "pg_shap_importance.png"); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-cnn", action="store_true", help="skip the Char-CNN baseline")
    ap.add_argument("--sample", type=int, help="train on a random subset (smoke test only)")
    args = ap.parse_args()
    main(run_cnn=not args.no_cnn, sample=args.sample)
