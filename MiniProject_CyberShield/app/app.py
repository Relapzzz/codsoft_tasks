"""CyberShield dashboard.

    streamlit run app/app.py
"""
import html
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import DATA_DIR, FIG_DIR, REPORTS_DIR  # noqa: E402
from src.ids_data import CLASS_INFO, CLASSES, FEATURES, read_connection_log  # noqa: E402
from src.phishguard import PHISHING, SAFE, SUSPICIOUS  # noqa: E402

st.set_page_config(page_title="CyberShield", page_icon="🛡️", layout="wide")

CLASS_COLORS = {"Normal": "#3cc08f", "DoS": "#4a8fe0", "Probe": "#f2b43c",
                "R2L": "#f08a6b", "U2R": "#6a4fc8"}
VERDICT_STYLE = {PHISHING: ("#d33a3a", "⛔"), SUSPICIOUS: ("#f0a020", "⚠️"), SAFE: ("#1aa31a", "✅")}
EXAMPLES = {
    "Legit - GitHub repo": "https://github.com/scikit-learn/scikit-learn",
    "Legit - Wikipedia": "en.wikipedia.org/wiki/Machine_learning",
    "Fake bank login": "http://secure-login-sbi.verify-account.tk/update/index.php?user=",
    "IP-address link": "http://103.21.58.9:8080/paypal/webscr/login.php",
    "Malware download": "free-games-crack.xyz/download/setup.exe",
}


# ----------------------------------------------------------------------------- loaders
@st.cache_resource(show_spinner="Loading PhishGuard model...")
def load_phishguard():
    from src.phishguard import PhishGuard
    return PhishGuard()


@st.cache_resource(show_spinner="Loading intrusion-detection model...")
def load_ids():
    from src.ids_detector import IntrusionDetector
    return IntrusionDetector()


@st.cache_data
def load_json(name):
    path = REPORTS_DIR / name
    return json.loads(path.read_text()) if path.exists() else None


@st.cache_data
def load_csv(path):
    return pd.read_csv(path)


def card(color, title, body):
    st.markdown(
        f"""<div style="border:1px solid rgba(128,128,128,.25);border-left:10px solid {color};
        border-radius:12px;padding:18px 26px;margin:6px 0 18px 0">
        <h3 style="margin:0 0 6px 0;padding:0">{title}</h3><div style="font-size:1.05rem;
        line-height:1.9">{body}</div></div>""",
        unsafe_allow_html=True)


def hbar(labels, values, colors, title, xaxis, height=380, tickformat=None):
    fig = go.Figure(go.Bar(x=values, y=labels, orientation="h", marker_color=colors))
    fig.update_layout(title=dict(text=f"<b>{title}</b>", font_size=14), height=height,
                      margin=dict(l=10, r=10, t=40, b=10), xaxis_title=xaxis,
                      yaxis=dict(autorange="reversed"), plot_bgcolor="rgba(0,0,0,0)")
    if tickformat:
        fig.update_xaxes(tickformat=tickformat)
    return fig


# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("## 🛡️ CyberShield")
    st.caption("ML-powered cyber-threat detection")
    page = st.radio("Navigation", ["Home", "PhishGuard - URL Scanner", "Network Intrusion Monitor",
                                   "Model Insights", "About"], label_visibility="collapsed")
    st.divider()
    st.caption("Mini Project · J.S.V. Ratan Kaushik (24311A6631) SNIST - CSE (AI & ML)")


# ----------------------------------------------------------------------------- home
def page_home():
    pg, ids = load_json("phishguard_metrics.json"), load_json("ids_metrics.json")
    st.title("CyberShield")
    st.header("Detecting phishing links and network attacks with explainable machine learning")
    st.markdown(
        "Two detectors, one dashboard. **PhishGuard** checks a web link before you open it; the "
        "**Network Intrusion Monitor** watches connection records and raises alerts for DoS, "
        "probing, remote-login and privilege-escalation attacks. Every verdict comes with a SHAP "
        "explanation so a human can see *why* the model decided.")
    if pg is None or ids is None:
        st.warning("Trained models not found - run `python -m src.train_phishguard` and "
                   "`python -m src.train_ids` first.")
        return
    c = st.columns(4)
    c[0].metric("PhishGuard F1", f"{pg['f1']:.3f}",
                help="F1-score of the malicious class on 82,220 held-out URLs")
    c[1].metric("PhishGuard ROC-AUC", f"{pg['roc_auc']:.4f}")
    c[2].metric("IDS attack detection rate", f"{ids['detection_rate']:.1%}",
                help="Share of attacks in KDDTest+ raised as alerts (zero-day sensitive mode)")
    c[3].metric("IDS test accuracy", f"{ids['sens_acc']:.1%}",
                help="5-class accuracy on the official NSL-KDD test set (sensitive mode)")
    st.caption(f"Trained on {pg['n_urls']:,} URLs and {ids['n_train']:,} network connection "
               "records. Test sets were never seen during training.")
    left, right = st.columns(2)
    with left:
        st.subheader("🔗 PhishGuard")
        st.markdown("40 hand-engineered lexical features + character n-gram model, stacked into "
                    "a LightGBM classifier. Works offline, instantly, on links that have never "
                    "been opened.")
    with right:
        st.subheader("🌐 Network Intrusion Monitor")
        st.markdown("5-class classifier on NSL-KDD with a *zero-day sensitive mode* that flags "
                    "traffic the model is unsure about, catching attack types it never saw in "
                    "training.")


# ----------------------------------------------------------------------------- phishguard
def set_example(url):
    st.session_state["url_input"] = url


def show_url_result(pg, url):
    r = pg.scan(url)
    color, icon = VERDICT_STYLE[r["verdict"]]
    body = (f"ML model's malicious probability <b>{r['probability']:.1%}</b> · analysed as "
            f"<code>{html.escape(r['normalized'])}</code>")
    if r["reputation"] and r["verdict"] == SAFE and r["trusted"]:
        body += f"<br>🏛️ Reputation check: {html.escape(r['reputation'])}"
    card(color, f"{icon} {r['verdict']}", body)

    expl = pg.explain(r["features"])
    top = expl.head(10)
    left, right = st.columns([3, 2])
    with left:
        fig = hbar(top.label, top.shap, ["#d33a3a" if v > 0 else "#2a6fd6" for v in top.shap],
                   "What drove this verdict (red = towards malicious, blue = towards safe)",
                   "SHAP impact (log-odds)", height=430)
        st.plotly_chart(fig, width="stretch")
    with right:
        overruled = r["verdict"] == SAFE and r["probability"] >= 0.3
        if overruled:
            st.markdown("**What the ML model noticed** (overruled by the reputation check)")
        else:
            st.markdown("**Top reasons**")
        towards_malicious = r["verdict"] != SAFE or overruled
        reasons = expl[expl.shap > 0] if towards_malicious else expl[expl.shap < 0]
        arrow = "🔺" if towards_malicious else "🔹"
        for _, row in reasons.head(6).iterrows():
            label = ("Character patterns (n-gram model)" if row.feature == "ngram_score"
                     else row.label)
            st.markdown(f"{arrow} {label}: **{row.shown}**")


def read_url_list(file) -> list:
    if file.name.lower().endswith(".csv"):
        df = pd.read_csv(file)
        col = next((c for c in df.columns if str(c).strip().lower() == "url"), df.columns[0])
        return df[col].dropna().astype(str).tolist()
    return [ln.strip() for ln in file.getvalue().decode("utf-8", "ignore").splitlines()
            if ln.strip()]


def page_phishguard():
    pg = load_phishguard()
    st.title("🔗 PhishGuard - URL Scanner")
    one, bulk = st.tabs(["Check one link", "Bulk scan"])
    with one:
        st.write("Try an example:")
        cols = st.columns(len(EXAMPLES))
        for col, (name, url) in zip(cols, EXAMPLES.items()):
            col.button(name, on_click=set_example, args=(url,), width="stretch")
        url = st.text_input("Paste a URL", key="url_input",
                            placeholder="e.g. http://secure-paypa1-login.com/verify")
        if url.strip():
            show_url_result(pg, url.strip())
    with bulk:
        st.markdown("Upload a .txt (one URL per line) or a .csv with a `url` column.")
        file = st.file_uploader("URL list", type=["txt", "csv"])
        if file is not None:
            urls = read_url_list(file)
            if not urls:
                st.error("No URLs found in the file.")
                return
            res = pg.scan_many(urls).sort_values("malicious_probability", ascending=False)
            c = st.columns(3)
            for col, v in zip(c, [PHISHING, SUSPICIOUS, SAFE]):
                col.metric(v, int((res.verdict == v).sum()))
            st.dataframe(res, width="stretch")
            st.download_button("Download results (CSV)", res.to_csv(index=False).encode(),
                               "phishguard_results.csv", "text/csv")


# ----------------------------------------------------------------------------- IDS
@st.cache_data
def load_replay():
    return pd.read_csv(DATA_DIR / "replay_sample.csv")


def traffic_chart(pred, upto):
    counts = pd.get_dummies(pd.Categorical(np.array(CLASSES)[pred[:upto]], categories=CLASSES))
    cum = counts.cumsum()
    x = np.arange(1, upto + 1)
    fig = go.Figure()
    for c in CLASSES:
        fig.add_trace(go.Scatter(x=x, y=cum[c], name=c, stackgroup="one", mode="lines",
                                 line=dict(width=1.5, color=CLASS_COLORS[c])))
    fig.update_layout(title=dict(text="<b>Traffic by predicted class</b>", font_size=14),
                      height=400, margin=dict(l=10, r=10, t=40, b=10),
                      xaxis_title="connections analysed", yaxis_title="count",
                      legend=dict(traceorder="reversed"), plot_bgcolor="rgba(0,0,0,0)")
    return fig


def render_replay(data, pred, proba, upto, key):
    y = data.category.map(CLASSES.index).values[:upto]
    p = pred[:upto]
    attacks = y != 0
    c = st.columns(4)
    c[0].metric("Connections analysed", f"{upto:,}")
    c[1].metric("🚨 Alerts raised", f"{int((p != 0).sum()):,}")
    c[2].metric("Real attacks caught", f"{int((p[attacks] != 0).sum())} / {int(attacks.sum())}")
    c[3].metric("Accuracy so far", f"{(p == y).mean():.1%}")
    st.plotly_chart(traffic_chart(pred, upto), width="stretch", key=key)
    alerts = data.iloc[:upto][p != 0].copy()
    alerts.insert(0, "confidence", proba[:upto][p != 0].max(1).round(3))
    alerts.insert(0, "predicted", np.array(CLASSES)[p[p != 0]])
    alerts = alerts.rename(columns={"attack": "actual label (for demo)"})
    st.markdown("**Alert log** (most recent first)")
    st.dataframe(alerts[["predicted", "confidence", "protocol_type", "service", "flag",
                         "src_bytes", "dst_bytes", "actual label (for demo)"]].iloc[::-1].head(200),
                 width="stretch", hide_index=True)


def page_ids():
    ids = load_ids()
    st.title("🌐 Network Intrusion Monitor")
    sensitive = st.toggle(
        "Zero-day sensitive mode", value=True,
        help=f"Raise an alert whenever the model is less than τ = {ids.tau:.4f} sure that a "
             "connection is normal. Tuned so that at most 2% of known-normal traffic is flagged; "
             "catches many attack types that never appeared in training.")
    replay_tab, inspect_tab, upload_tab = st.tabs(
        ["Live traffic replay", "Inspect a connection", "Upload connection log"])
    data = load_replay()

    with replay_tab:
        st.markdown("Replays real connections from the NSL-KDD **test** set (never seen in "
                    "training) as if they were arriving live, and raises alerts as the model "
                    "classifies them.")
        c1, c2, c3 = st.columns([2, 2, 1.3], vertical_alignment="center")
        n = c1.slider("Connections", 100, len(data), 400, step=50)
        speed = c2.select_slider("Speed", ["Slow", "Medium", "Fast"], value="Fast")
        start = c3.button("▶ Start monitoring", type="primary")
        view = st.empty()
        if start:
            subset = data.iloc[:n]
            pred, proba = ids.predict(subset, sensitive=sensitive)
            delay = {"Slow": 0.4, "Medium": 0.15, "Fast": 0.03}[speed]
            for i, upto in enumerate(list(range(20, n, 20)) + [n]):
                with view.container():
                    render_replay(subset, pred, proba, upto, key=f"replay_{i}")
                time.sleep(delay)
            st.session_state["replay"] = (n, sensitive)
        elif st.session_state.get("replay") == (n, sensitive):
            subset = data.iloc[:n]
            pred, proba = ids.predict(subset, sensitive=sensitive)
            with view.container():
                render_replay(subset, pred, proba, n, key="replay_final")

    with inspect_tab:
        i = st.number_input(f"Row of the replay sample ({len(data):,} test connections)",
                            min_value=0, max_value=len(data) - 1, value=1)
        row = data.iloc[[i]]
        pred, proba = ids.predict(row, sensitive=sensitive)
        k = int(pred[0])
        cls = CLASSES[k]
        color, icon = ("#1aa31a", "✅") if k == 0 else ("#d33a3a", "🚨")
        card(color, f"{icon} {cls}",
             f"{CLASS_INFO[cls]} · actual label: <code>{html.escape(row.attack.iloc[0])}</code> "
             f"({row.category.iloc[0]})")
        left, right = st.columns(2)
        with left:
            fig = hbar(CLASSES[::-1], proba[0][::-1], [CLASS_COLORS[c] for c in CLASSES[::-1]],
                       "Class probabilities", "", height=360, tickformat=".0%")
            fig.update_layout(yaxis=dict(autorange=True))
            st.plotly_chart(fig, width="stretch")
        with right:
            sv = ids.explain(row, k).head(8)
            fig = hbar(sv.index, sv.values, ["#2a6fd6" if v > 0 else "#b0b0b0" for v in sv.values],
                       f"Why '{cls}'?  coloured = for, grey = against", "SHAP value", height=360)
            st.plotly_chart(fig, width="stretch")
        with st.expander("Raw connection record"):
            st.dataframe(row[FEATURES].T.rename(columns={row.index[0]: "value"}).astype(str),
                         width="stretch")

    with upload_tab:
        st.markdown("Upload connection records in NSL-KDD format (41 feature columns, optionally "
                    "followed by the attack label and difficulty level).")
        file = st.file_uploader("Connection log", type=["csv", "txt"])
        if file is not None:
            try:
                log = read_connection_log(io.BytesIO(file.getvalue()))
            except Exception as e:  # noqa: BLE001
                st.error(f"Could not read the file: {e}")
                return
            pred, proba = ids.predict(log, sensitive=sensitive)
            out = log[["protocol_type", "service", "flag", "src_bytes", "dst_bytes"]].copy()
            out.insert(0, "confidence", proba.max(1).round(3))
            out.insert(0, "predicted", np.array(CLASSES)[pred])
            if "attack" in log:
                out["actual label"] = log["attack"]
            c = st.columns(len(CLASSES))
            for col, name in zip(c, CLASSES):
                col.metric(name, int((out.predicted == name).sum()))
            st.dataframe(out, width="stretch")
            st.download_button("Download predictions (CSV)", out.to_csv(index=False).encode(),
                               "ids_predictions.csv", "text/csv")


# ----------------------------------------------------------------------------- insights
def figure(name, caption):
    path = FIG_DIR / name
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")


def page_insights():
    st.title("📊 Model Insights")
    pg_tab, ids_tab = st.tabs(["PhishGuard", "Network IDS"])
    with pg_tab:
        m = load_json("phishguard_metrics.json")
        st.markdown(f"All models evaluated on the same **{m['n_test']:,}** held-out URLs. Main "
                    "metric: F1-score of the malicious class (only "
                    f"{m['malicious_share']:.1%} of URLs are malicious).")
        st.dataframe(load_csv(REPORTS_DIR / "phishguard_results.csv"), width="stretch",
                     hide_index=True)
        rep = m["reputation"]
        st.markdown(
            f"**Reputation layer:** {rep['trusted_share']:.1%} of test URLs resolve to trusted "
            f"domains. It removed {rep['false_alarms_removed']} false alarms and passed "
            f"{rep['malicious_passed']} URLs labelled malicious on popular domains "
            f"(precision {rep['precision']:.4f}, recall {rep['recall']:.4f}, "
            f"F1 {rep['f1']:.4f}).")
        a, b = st.columns(2)
        with a:
            figure("pg_f1_comparison.png", "F1-score of every model")
            figure("pg_confusion_matrix.png", "Hybrid model - confusion matrix")
        with b:
            figure("pg_roc_curves.png", "ROC curves (zoomed)")
            figure("pg_shap_importance.png", "Global feature importance (mean |SHAP|)")
    with ids_tab:
        m = load_json("ids_metrics.json")
        st.markdown(
            f"Evaluated on the official **KDDTest+** file ({m['n_test']:,} records), where "
            f"{m['unseen_share']:.1%} of records belong to attack types never seen in training. "
            f"Selected model: **{m['model']}** (τ = {m['tau']:.4f}).")
        st.dataframe(load_csv(REPORTS_DIR / "ids_results.csv").iloc[:, :8], width="stretch",
                     hide_index=True)
        per_class = pd.DataFrame(m["per_class"]).T
        per_class.loc["Macro average"] = pd.Series(m["macro_avg"])
        st.markdown(f"**{m['model']} in sensitive mode - per-class results**")
        st.dataframe(per_class.rename(columns=str.capitalize).round(4), width="stretch")
        a, b = st.columns(2)
        with a:
            figure("ids_macro_f1.png", "Macro-F1, standard vs sensitive mode")
            figure("ids_confusion_matrix.png", "Confusion matrix (sensitive mode)")
        with b:
            figure("ids_recall_per_class.png", "Recall per class")
            figure("ids_shap_by_class.png", "Top features by mean |SHAP|, split by class")


# ----------------------------------------------------------------------------- about
def page_about():
    st.title("ℹ️ About CyberShield")
    st.markdown("""
**CyberShield: An Explainable Machine Learning System for Phishing URL and Network Intrusion
Detection** - Mini Project, III B.Tech I Semester, Department of CSE (AI & ML), Sreenidhi
Institute of Science and Technology.

#### Datasets
| | Malicious URL dataset | NSL-KDD |
|---|---|---|
| Source | Faizan Ahmad, public GitHub dataset | Canadian Institute for Cybersecurity |
| Records | 420,464 raw → 411,097 after cleaning | 125,973 train (KDDTrain+), 22,544 test (KDDTest+) |
| Input | URL string | 41 connection features |
| Target | benign / malicious | Normal, DoS, Probe, R2L, U2R |

#### Technology stack
Python · Pandas · NumPy · Scikit-learn · LightGBM · XGBoost · PyTorch · SHAP · Streamlit ·
Plotly · tldextract · Joblib · Matplotlib

#### Known limitations
- PhishGuard looks at the URL text only - page content and screenshots are not examined, so a
  phishing page on a user-content platform with an innocent-looking path can be missed.
- The domain allow-list is a static snapshot of popular websites.
- The IDS is trained on NSL-KDD connection records; live packet capture is simulated by
  replaying the official test set. R2L attacks such as `snmpguess` look almost identical to
  normal SNMP traffic and remain hard to detect.
""")


{"Home": page_home, "PhishGuard - URL Scanner": page_phishguard,
 "Network Intrusion Monitor": page_ids, "Model Insights": page_insights,
 "About": page_about}[page]()
