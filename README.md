# CodSoft Machine Learning Internship

Solutions for the CodSoft ML internship tasks. Each task lives in its own folder with a Jupyter notebook, and saves its best model with joblib alongside a model-comparison chart.

## Tasks

### Task 1 — Movie Genre Classification
Predict a movie's genre from its plot summary using TF-IDF features.
- **Models compared:** Naive Bayes, Logistic Regression, Linear SVM
- **Best result:** Logistic Regression — **59.1% accuracy** on the official test set (27 genres)
- **Dataset:** [Genre Classification Dataset IMDb](https://www.kaggle.com/datasets/hijest/genre-classification-dataset-imdb)

### Task 2 — Credit Card Fraud Detection
Detect fraudulent transactions in a heavily imbalanced dataset (~0.17% fraud), using `class_weight="balanced"` and F1 on the fraud class instead of raw accuracy.
- **Models compared:** Logistic Regression, Decision Tree, Random Forest
- **Best result:** Random Forest — **F1 = 0.86** on the fraud class (precision 0.92, recall 0.81)
- **Dataset:** [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) — too large for GitHub (144 MB), download `creditcard.csv` from Kaggle into `Task2_CreditCardFraud/data/`

### Task 3 — Customer Churn Prediction
Predict which bank customers will churn from demographic and account features.
- **Models compared:** Logistic Regression, Random Forest, Gradient Boosting
- **Best result:** Random Forest — **F1 = 0.61** on the churn class, 84% overall accuracy
- **Dataset:** [Churn Modelling](https://www.kaggle.com/datasets/shrutimechlearn/churn-modelling)

### Task 4 — Spam SMS Detection
Classify SMS messages as spam or ham using TF-IDF features.
- **Models compared:** Naive Bayes, Logistic Regression, Linear SVM
- **Best result:** Linear SVM — **F1 = 0.94** on the spam class, 98% overall accuracy
- **Dataset:** [SMS Spam Collection](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset)

## Setup

```bash
pip install pandas scikit-learn matplotlib seaborn nltk wordcloud jupyter
```

Each notebook expects its dataset in a `data/` folder next to it (included in the repo, except the Task 2 CSV noted above). Run the notebooks top to bottom.
