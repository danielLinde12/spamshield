"""Modeling for SpamShield: TF-IDF features, three classifiers, tuning,
evaluation, saving, and per-message word explanations.

Every model is a scikit-learn Pipeline:

    raw text -> clean (src.preprocess) -> TF-IDF -> classifier

so the saved file takes raw messages in and gives predictions out. The app
never has to clean text or build features itself.

Labels are numbers: 1 = spam, 0 = ham (not spam).
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import LinearSVC

from src.preprocess import clean_series

RANDOM_STATE = 42  # fixed so everyone on the team gets the same split and results
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = PROJECT_ROOT / "data" / "raw" / "SMSSpamCollection"
DEFAULT_MODEL = PROJECT_ROOT / "models" / "spamshield_model.joblib"


# ---------------------------------------------------------------- data

def load_sms(path=DEFAULT_DATA) -> pd.DataFrame:
    """Load the UCI SMS Spam Collection file (tab-separated: label<TAB>text).

    Returns a DataFrame with columns: text, label (1 = spam, 0 = ham).
    """
    df = pd.read_csv(path, sep="\t", header=None, names=["label", "text"],
                     quoting=3, encoding="utf-8", on_bad_lines="skip")  # quoting=3: don't treat " as special
    df["label"] = (df["label"].str.strip().str.lower() == "spam").astype(int)
    df = df.dropna(subset=["text"]).drop_duplicates(subset=["text"]).reset_index(drop=True)
    return df[["text", "label"]]


def split(df: pd.DataFrame, test_size=0.2):
    """80/20 split, stratified so train and test keep the same ~13% spam rate."""
    return train_test_split(df["text"], df["label"], test_size=test_size,
                            stratify=df["label"], random_state=RANDOM_STATE)


# ---------------------------------------------------------------- models

def _pipeline(classifier) -> Pipeline:
    return Pipeline([
        ("clean", FunctionTransformer(clean_series)),
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2),   # single words and word pairs ("call now")
                                  min_df=2,              # ignore words seen only once
                                  sublinear_tf=True)),   # 10 "free"s don't count 10x more than 1
        ("clf", classifier),
    ])


def model_specs() -> dict:
    """The three models we compare, each with the settings cross-validation tries.

    Linear SVM is wrapped in CalibratedClassifierCV so it can give a probability
    ("94% spam") for the app's confidence score. A plain LinearSVC can't.
    """
    return {
        "Naive Bayes": (
            _pipeline(MultinomialNB()),
            {"clf__alpha": [0.01, 0.1, 0.5, 1.0]},          # smoothing strength
        ),
        "Logistic Regression": (
            _pipeline(LogisticRegression(max_iter=2000)),
            {"clf__C": [1, 10, 100],                         # higher C = less regularization
             "clf__class_weight": [None, "balanced"]},       # "balanced" gives rare spam more weight
        ),
        "Linear SVM": (
            _pipeline(CalibratedClassifierCV(LinearSVC(), cv=5)),
            {"clf__estimator__C": [0.1, 1, 10],
             "clf__estimator__class_weight": [None, "balanced"]},
        ),
    }


def tune_and_train(X_train, y_train, verbose=True) -> dict:
    """For each model, try its settings with 5-fold cross-validation on the
    training set (scored by F1 on spam), then refit the best settings on all
    training data. The test set is never touched here.

    Returns {name: {"model": fitted pipeline, "best_params": ..., "cv_f1": ...}}.
    """
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results = {}
    for name, (pipe, grid) in model_specs().items():
        search = GridSearchCV(pipe, grid, scoring="f1", cv=cv, n_jobs=-1)
        search.fit(X_train, y_train)
        results[name] = {"model": search.best_estimator_,
                         "best_params": search.best_params_,
                         "cv_f1": search.best_score_}
        if verbose:
            print(f"{name:20s} CV F1 = {search.best_score_:.3f}  best settings: {search.best_params_}")
    return results


# ---------------------------------------------------------------- evaluation

def evaluate(trained: dict, X_test, y_test) -> pd.DataFrame:
    """Score each trained model on the held-out test set (spam = positive class)."""
    rows = []
    for name, info in trained.items():
        pred = info["model"].predict(X_test)
        tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
        rows.append({"model": name,
                     "precision": precision_score(y_test, pred, zero_division=0),
                     "recall": recall_score(y_test, pred, zero_division=0),
                     "f1": f1_score(y_test, pred, zero_division=0),
                     "false_alarms": fp,     # real messages flagged as spam
                     "missed_spam": fn,      # spam that got through
                     "cv_f1": info["cv_f1"]})
    return pd.DataFrame(rows).set_index("model")


def pick_best(results_table: pd.DataFrame) -> str:
    """Model with the highest test-set F1."""
    return results_table["f1"].idxmax()


# ---------------------------------------------------------------- save / load

def save_model(model, path=DEFAULT_MODEL, name=None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "name": name}, path)
    return path


def load_model(path=DEFAULT_MODEL):
    """Returns (model, name). The model takes raw message strings."""
    bundle = joblib.load(path)
    return bundle["model"], bundle["name"]


# ---------------------------------------------------------------- for the app

def word_weights(model) -> pd.Series:
    """Each vocabulary word's push toward spam (positive) or ham (negative)."""
    vocab = model.named_steps["tfidf"].get_feature_names_out()
    clf = model.named_steps["clf"]
    if isinstance(clf, CalibratedClassifierCV):            # Linear SVM: average its 5 inner models
        coefs = np.mean([c.estimator.coef_[0] for c in clf.calibrated_classifiers_], axis=0)
    elif hasattr(clf, "coef_"):                             # Logistic Regression
        coefs = clf.coef_[0]
    else:                                                   # Naive Bayes: log-odds of the word
        coefs = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
    return pd.Series(coefs, index=vocab)


def predict_message(model, text: str, top_n=5) -> dict:
    """Everything the app needs for one message.

    Returns {"is_spam": bool, "spam_probability": float,
             "top_words": [(word, weight), ...]}  # the words that pushed it toward spam
    """
    prob = float(model.predict_proba([text])[0][1])
    cleaned = model.named_steps["clean"].transform([text])
    vec = model.named_steps["tfidf"].transform(cleaned)
    weights = word_weights(model)
    present = vec.nonzero()[1]
    # contribution = how much this word is in the message x how spammy the word is
    contrib = {weights.index[i]: float(vec[0, i] * weights.iloc[i]) for i in present}
    top = sorted(((w, c) for w, c in contrib.items() if c > 0), key=lambda x: -x[1])[:top_n]
    return {"is_spam": prob >= 0.5, "spam_probability": prob, "top_words": top}
