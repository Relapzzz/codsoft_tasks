"""Train, compare and save the Network Intrusion Detection models (NSL-KDD).

    python -m src.train_ids
"""
import json
import time

import joblib
import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from . import DATA_DIR, FIG_DIR, MODELS_DIR, REPORTS_DIR
from .ids_data import (ATTACK_MAP, CLASSES, FEATURES, build_preprocessor, clean_feature_name,
                       load_kdd)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SEED = 42
FALSE_ALARM_BUDGET = 0.02      # tau may flag at most 2% of known-normal validation traffic
MAX_FALSE_ALARMS = 0.05        # a deployable model must keep test false alarms below 5%


def sensitive_predict(proba, tau):
    pred = proba.argmax(1)
    unsure = (pred == 0) & (proba[:, 0] < tau)      # "normal", but not confident
    pred[unsure] = proba[unsure, 1:].argmax(1) + 1   # alert with likeliest attack
    return pred


def choose_tau(p_val, y_val, budget=FALSE_ALARM_BUDGET):
    # tau: 2nd percentile of P(Normal) on NORMAL validation traffic only
    normal_conf = np.sort(p_val[y_val == 0, 0])
    return float(normal_conf[int(budget * len(normal_conf))])


def evaluate(y, pred, unseen):
    attack = y != 0
    return {"acc": accuracy_score(y, pred),
            "macro_f1": f1_score(y, pred, average="macro"),
            "detection": float((pred[attack] != 0).mean()),
            "false_alarm": float((pred[~attack] != 0).mean()),
            "unseen_detection": float((pred[unseen] != 0).mean())}


def models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                                n_jobs=-1, random_state=SEED),
        "MLP Neural Network": MLPClassifier(hidden_layer_sizes=(128, 64), early_stopping=True,
                                            max_iter=100, random_state=SEED),
        "XGBoost": XGBClassifier(n_estimators=400, max_depth=8, learning_rate=0.1, subsample=0.9,
                                 colsample_bytree=0.8, tree_method="hist", n_jobs=-1,
                                 random_state=SEED),
        "LightGBM": lgb.LGBMClassifier(n_estimators=400, learning_rate=0.1, num_leaves=63,
                                       class_weight="balanced", random_state=SEED, verbose=-1),
    }


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)
    t_start = time.time()

    train, test = load_kdd("KDDTrain+.txt"), load_kdd("KDDTest+.txt")
    unseen_types = sorted(set(test.attack) - set(train.attack))
    unseen = test.attack.isin(unseen_types).values
    print(f"Train {len(train):,}  test {len(test):,}  attack names {len(ATTACK_MAP) - 1}")
    print(f"{len(unseen_types)} attack types only in the test set ({unseen.mean():.1%} of it): "
          f"{', '.join(unseen_types)}")
    print("Train classes:", train.category.value_counts().to_dict())
    print("Test classes: ", test.category.value_counts().to_dict())

    tr, val = train_test_split(train, test_size=0.15, stratify=train.y, random_state=SEED)
    X_tr, y_tr = tr[FEATURES], tr.y.values
    X_val, y_val = val[FEATURES], val.y.values
    X_te, y_te = test[FEATURES], test.y.values

    w_soft = np.sqrt(compute_sample_weight("balanced", y_tr))   # help U2R / R2L
    rows, fitted, proba_te = [], {}, {}
    for name, clf in models().items():
        t0 = time.time()
        pipe = Pipeline([("prep", build_preprocessor()), ("clf", clf)])
        fit_params = {"clf__sample_weight": w_soft} if name == "XGBoost" else {}
        pipe.fit(X_tr, y_tr, **fit_params)
        p_val, p_te = pipe.predict_proba(X_val), pipe.predict_proba(X_te)
        tau = choose_tau(p_val, y_val)
        std = evaluate(y_te, p_te.argmax(1), unseen)
        sens = evaluate(y_te, sensitive_predict(p_te.copy(), tau), unseen)
        rows.append({"Model": name, "Val. acc.": accuracy_score(y_val, p_val.argmax(1)),
                     "Std. acc.": std["acc"], "Std. macro-F1": std["macro_f1"],
                     "Sens. acc.": sens["acc"], "Sens. macro-F1": sens["macro_f1"],
                     "Detection rate": sens["detection"], "False alarms": sens["false_alarm"],
                     "Std. detection": std["detection"], "Std. false alarms": std["false_alarm"],
                     "Std. unseen detection": std["unseen_detection"],
                     "Sens. unseen detection": sens["unseen_detection"], "tau": tau})
        fitted[name], proba_te[name] = (pipe, tau), p_te
        print(f"  {name:20s} std acc={std['acc']:.4f} F1={std['macro_f1']:.4f} | "
              f"sens acc={sens['acc']:.4f} F1={sens['macro_f1']:.4f} tau={tau:.4f} "
              f"({time.time() - t0:.0f}s)")

    res = pd.DataFrame(rows).sort_values("Sens. macro-F1", ascending=False).reset_index(drop=True)
    res.round(4).to_csv(REPORTS_DIR / "ids_results.csv", index=False)
    print("\n" + res.iloc[:, :8].round(4).to_string(index=False))

    # best sensitive-mode macro-F1 among models whose false-alarm rate stays usable
    eligible = res[res["False alarms"] <= MAX_FALSE_ALARMS]
    best = eligible.iloc[0].Model
    pipe, tau = fitted[best]
    print(f"\nSelected: {best} (tau = {tau:.4f})")
    p_te = proba_te[best]
    pred_std, pred_sens = p_te.argmax(1), sensitive_predict(p_te.copy(), tau)
    report = classification_report(y_te, pred_sens, target_names=CLASSES, digits=4,
                                   output_dict=True)
    print(classification_report(y_te, pred_sens, target_names=CLASSES, digits=4))

    # SHAP per class on a sample of the test set
    import shap
    feature_names = [clean_feature_name(f) for f in pipe["prep"].get_feature_names_out()]
    Xt = pipe["prep"].transform(X_te.sample(2000, random_state=SEED))
    sv = shap_values_3d(shap.TreeExplainer(pipe["clf"]), Xt)
    shap_imp = pd.DataFrame(np.abs(sv).mean(0), index=feature_names, columns=CLASSES)
    shap_imp.to_csv(REPORTS_DIR / "ids_shap_importance.csv")

    joblib.dump({"pipeline": pipe, "tau": tau, "classes": CLASSES, "model_name": best,
                 "feature_names": feature_names}, MODELS_DIR / "ids_model.joblib", compress=3)
    replay = test.sample(3000, random_state=SEED)[FEATURES + ["attack", "category"]]
    replay.reset_index(drop=True).to_csv(DATA_DIR / "replay_sample.csv", index=False)

    b = res.set_index("Model").loc[best]
    metrics = {
        "model": best, "tau": tau, "n_train": len(train), "n_test": len(test),
        "unseen_types": unseen_types, "unseen_share": float(unseen.mean()),
        "val_acc": b["Val. acc."], "std_acc": b["Std. acc."], "std_macro_f1": b["Std. macro-F1"],
        "sens_acc": b["Sens. acc."], "sens_macro_f1": b["Sens. macro-F1"],
        "detection_rate": b["Detection rate"], "false_alarm_rate": b["False alarms"],
        "std_detection_rate": b["Std. detection"], "std_false_alarm_rate": b["Std. false alarms"],
        "std_unseen_detection": b["Std. unseen detection"],
        "sens_unseen_detection": b["Sens. unseen detection"],
        "per_class": {c: report[c] for c in CLASSES},
        "macro_avg": report["macro avg"],
    }
    (REPORTS_DIR / "ids_metrics.json").write_text(json.dumps(metrics, indent=2))

    make_figures(train, test, res, y_te, pred_std, pred_sens, shap_imp, best)
    print(f"Saved models/ids_model.joblib and data/replay_sample.csv "
          f"(total {time.time() - t_start:.0f}s)")


def shap_values_3d(explainer, X):
    """SHAP values as an array of shape (rows, features, classes)."""
    sv = explainer.shap_values(X)
    if isinstance(sv, list):
        sv = np.stack(sv, axis=-1)
    return np.asarray(sv)


def make_figures(train, test, res, y_te, pred_std, pred_sens, shap_imp, best):
    plt.rcParams.update({"figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False})
    colors = ["#2a9d8f", "#457b9d", "#e9c46a", "#f4a261", "#9b5de5"]

    share = pd.DataFrame({"KDDTrain+": train.category.value_counts(normalize=True),
                          "KDDTest+": test.category.value_counts(normalize=True)}).loc[CLASSES]
    ax = share.plot.bar(figsize=(7, 4), color=["#457b9d", "#e63946"], rot=0)
    ax.set_ylabel("share of records"); ax.set_title("NSL-KDD class distribution")
    for c in ax.containers:
        ax.bar_label(c, labels=[f"{v:.1%}" for v in c.datavalues], fontsize=7)
    plt.tight_layout(); plt.savefig(FIG_DIR / "ids_class_distribution.png"); plt.close()

    r = res.set_index("Model")[["Std. macro-F1", "Sens. macro-F1"]]
    ax = r.plot.bar(figsize=(8, 4), color=["#adb5bd", "#e63946"], rot=15)
    ax.set_ylabel("macro-F1 on KDDTest+"); ax.set_ylim(0, 1)
    ax.set_title("Network IDS - standard vs zero-day sensitive mode")
    ax.legend(["Standard", "Sensitive mode"])
    for c in ax.containers:
        ax.bar_label(c, fmt="%.3f", fontsize=7)
    plt.tight_layout(); plt.savefig(FIG_DIR / "ids_macro_f1.png"); plt.close()

    rec = pd.DataFrame({
        "Standard": [(pred_std[y_te == k] == k).mean() for k in range(5)],
        "Sensitive mode": [(pred_sens[y_te == k] == k).mean() for k in range(5)]}, index=CLASSES)
    ax = rec.plot.bar(figsize=(7, 4), color=["#adb5bd", "#e63946"], rot=0)
    ax.set_ylabel("recall"); ax.set_ylim(0, 1.05); ax.set_title(f"{best} - recall per class")
    for c in ax.containers:
        ax.bar_label(c, fmt="%.2f", fontsize=7)
    plt.tight_layout(); plt.savefig(FIG_DIR / "ids_recall_per_class.png"); plt.close()

    cm = confusion_matrix(y_te, pred_sens)
    cmn = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{cm[i, j]:,}\n{cmn[i, j]:.0%}", ha="center", va="center", fontsize=8,
                    color="white" if cmn[i, j] > 0.5 else "black")
    ax.set_xticks(range(5), CLASSES); ax.set_yticks(range(5), CLASSES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"{best} (sensitive mode) - KDDTest+")
    fig.tight_layout(); fig.savefig(FIG_DIR / "ids_confusion_matrix.png"); plt.close(fig)

    top = shap_imp.loc[shap_imp.sum(axis=1).sort_values(ascending=False).index[:15]][::-1]
    ax = top.plot.barh(stacked=True, figsize=(8, 5.5), color=colors)
    ax.set_xlabel("mean |SHAP value|"); ax.set_title(f"Network IDS ({best}) - top features by class")
    plt.tight_layout(); plt.savefig(FIG_DIR / "ids_shap_by_class.png"); plt.close()


if __name__ == "__main__":
    main()
