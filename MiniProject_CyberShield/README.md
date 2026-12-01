# CyberShield

**An Explainable Machine Learning System for Phishing URL and Network Intrusion Detection**
Mini Project - J.S.V. Ratan Kaushik (24311A6631), Department of CSE (AI & ML), SNIST.

CyberShield has two detectors behind one Streamlit dashboard:

| Module | Input | Model | Decision layer |
|---|---|---|---|
| **PhishGuard** | URL text | 40 lexical features + char 3-5-gram TF-IDF Logistic Regression, stacked into LightGBM | Domain-reputation layer (trusted domains, `.edu` / `.ac.in` / `.gov` rules) |
| **Network IDS** | 41 NSL-KDD connection features | XGBoost, 5 classes (Normal, DoS, Probe, R2L, U2R) | Zero-day sensitive mode: alert if P(Normal) < τ |

Every verdict is explained with SHAP values.

## Project structure

```
app/app.py                  Streamlit dashboard (5 pages)
src/url_features.py         URL normalisation, tolerant parser, 40 lexical features
src/reputation.py           domain-reputation layer (tldextract, offline)
src/char_cnn.py             character-level CNN baseline (PyTorch)
src/train_phishguard.py     trains + compares 9 URL models, saves models/phishguard.joblib
src/phishguard.py           PhishGuard inference + SHAP explanation
src/ids_data.py             NSL-KDD loading, attack-category mapping, pre-processing pipeline
src/train_ids.py            trains + compares 6 IDS models, zero-day mode, saves models/ids_model.joblib
src/ids_detector.py         IDS inference + SHAP explanation
notebooks/01_phishguard.ipynb      walk-through of the PhishGuard module
notebooks/02_network_ids.ipynb     walk-through of the IDS module
data/                       datasets (+ replay_sample.csv: 3,000 test connections for the live demo)
models/                     saved models
reports/                    comparison tables, metrics JSON, training logs, figures/
sample_urls.txt             example file for the bulk scanner
```

## Results

| Module | Result (held-out test data) |
|---|---|
| PhishGuard Hybrid | F1 0.964, ROC-AUC 0.9975, precision 0.9755, recall 0.9530 on 82,220 URLs |
| Network IDS (XGBoost, sensitive mode) | 84.0% accuracy, 85.1% attack detection, 4.5% false alarms on KDDTest+ |

Full comparison tables are in `reports/`.

## Setup (Python 3.12)

```bash
cd MiniProject_CyberShield
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

The trained models are included in `models/`, so the dashboard runs straight away - retraining
is optional.

Datasets (already in `data/`):

- `urls.csv` - https://github.com/faizann24/Using-machine-learning-to-detect-malicious-URLs (`data/data.csv`)
- `KDDTrain+.txt`, `KDDTest+.txt` - NSL-KDD, https://www.unb.ca/cic/datasets/nsl.html
- `top10k.csv` - top 10,000 domains of the Tranco list (https://tranco-list.eu), used for the allow-list

## Train

```bash
python -m src.train_ids                 # ~6 min
python -m src.train_phishguard          # ~30-50 min on a CPU (add --no-cnn to skip the Char-CNN)
```

## Run the dashboard

```bash
streamlit run app/app.py
```
