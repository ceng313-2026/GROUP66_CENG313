"""Baseline models (Assignment 1) and symmetric pairwise models (Assignment 2)."""

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


# ---------------------------------------------------------------------------
# Assignment 1 baseline functions (preserved for backwards compatibility)
# ---------------------------------------------------------------------------

def prepare_training_texts(pairs):
    texts, labels = [], []
    for _, row in pairs.iterrows():
        texts.extend([row["text_1"], row["text_2"]])
        labels.extend([int(row["real_text_id"] == 1),
                       int(row["real_text_id"] == 2)])
    return texts, labels


def build_tfidf_model():
    return Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", LogisticRegression(max_iter=1000, random_state=42))
    ])


def majority_position(pairs):
    return int(pairs["real_text_id"].mode().iloc[0])


def predict_shorter(pairs, tie_position):
    predictions = []
    for _, row in pairs.iterrows():
        first, second = len(row["text_1"]), len(row["text_2"])
        if first < second:
            predictions.append(1)
        elif second < first:
            predictions.append(2)
        else:
            predictions.append(tie_position)
    return predictions


def predict_pairs(model, pairs, tie_position):
    predictions = []
    real_class_index = list(model.classes_).index(1)
    for _, row in pairs.iterrows():
        probabilities = model.predict_proba([row["text_1"], row["text_2"]])
        first, second = probabilities[:, real_class_index]
        if first > second:
            predictions.append(1)
        elif second > first:
            predictions.append(2)
        else:
            predictions.append(tie_position)
    return predictions


def cross_validate_baselines(pairs, n_splits=5, random_state=42):
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    results = []
    for fold, (train_indices, val_indices) in enumerate(
        cv.split(pairs, pairs["real_text_id"]), start=1
    ):
        train = pairs.iloc[train_indices]
        validation = pairs.iloc[val_indices]
        texts, labels = prepare_training_texts(train)
        model = build_tfidf_model()
        model.fit(texts, labels)
        position = majority_position(train)
        actual = validation["real_text_id"]
        results.append({
            "Fold": fold,
            "Majority position": accuracy_score(actual, [position] * len(validation)),
            "Shorter text": accuracy_score(actual, predict_shorter(validation, position)),
            "TF-IDF + Logistic Regression": accuracy_score(
                actual, predict_pairs(model, validation, position)
            )
        })
    return pd.DataFrame(results).set_index("Fold")


# ---------------------------------------------------------------------------
# Assignment 2 symmetric pairwise models
# ---------------------------------------------------------------------------

def probs_to_file_id(probs_file1, tie_position=2):
    """Convert P(file_1 is real) into file IDs (1 or 2) with deterministic tie handling."""
    probs = np.asarray(probs_file1, dtype=float)
    assert np.all(np.isfinite(probs)), "Non-finite probabilities passed to probs_to_file_id."
    preds = np.where(probs > 0.5, 1, np.where(probs < 0.5, 2, tie_position))
    return preds.astype(int)


def apply_empty_safeguard(pairs, probs_file1):
    """Guarantee that if exactly one file is empty, the non-empty file is chosen."""
    out = np.asarray(probs_file1, dtype=float).copy()
    for i, (_, row) in enumerate(pairs.iterrows()):
        empty_1 = len(row["text_1"].strip()) == 0
        empty_2 = len(row["text_2"].strip()) == 0
        if empty_1 != empty_2:
            out[i] = 0.001 if empty_1 else 0.999
    return out


def fit_predict_symmetric_flip(estimator, X_train, y_train, X_val, scale=False):
    """Train a nonlinear classifier (kNN, Decision Tree, RF) symmetrically.

    - Scales using StandardScaler(with_mean=False) when requested so signs stay antisymmetric.
    - Augments training fold ONLY with flipped pairs (-X, 1 - y).
    - Symmetrizes validation probabilities via 0.5 * (p(d) + 1 - p(-d)).
    """
    X_tr = np.asarray(X_train, dtype=float)
    X_va = np.asarray(X_val, dtype=float)
    y_tr = np.asarray(y_train, dtype=int)

    if scale:
        scaler = StandardScaler(with_mean=False)
        X_tr = scaler.fit_transform(X_tr)
        X_va = scaler.transform(X_va)

    X_aug = np.vstack([X_tr, -X_tr])
    y_aug = np.concatenate([y_tr, 1 - y_tr])

    model = clone(estimator)
    model.fit(X_aug, y_aug)

    p_pos = model.predict_proba(X_va)[:, 1]
    p_neg = model.predict_proba(-X_va)[:, 1]
    return 0.5 * (p_pos + (1.0 - p_neg)), model


def fit_predict_linear_lr(X_train, y_train, X_val, C=1.0):
    """Symmetric zero-intercept L2 Logistic Regression on pairwise differences."""
    model = LogisticRegression(
        C=C, fit_intercept=False, max_iter=2000, random_state=42
    )
    model.fit(X_train, y_train)
    return model.predict_proba(X_val)[:, 1], model


def fit_predict_linear_svm(X_train, y_train, X_val, C=0.5):
    """Symmetric zero-intercept Linear SVM with uncalibrated sigmoid-mapped margins."""
    model = LinearSVC(
        C=C, fit_intercept=False, max_iter=5000, random_state=42
    )
    model.fit(X_train, y_train)
    margins = np.clip(model.decision_function(X_val), -30.0, 30.0)
    return expit(margins), model


def fit_pointwise_word_margins(train_pairs, eval_pairs):
    """Fit Assignment 1's Word TF-IDF LR and return symmetric margin diffs (file_1 - file_2)."""
    texts, labels = prepare_training_texts(train_pairs)
    model = build_tfidf_model().fit(texts, labels)
    tfidf = model.named_steps["tfidf"]
    clf = model.named_steps["classifier"]

    tr_margins = (
        clf.decision_function(tfidf.transform(train_pairs["text_1"]))
        - clf.decision_function(tfidf.transform(train_pairs["text_2"]))
    )
    ev_margins = (
        clf.decision_function(tfidf.transform(eval_pairs["text_1"]))
        - clf.decision_function(tfidf.transform(eval_pairs["text_2"]))
    )
    return tr_margins, ev_margins, model


def fit_predict_pointwise_nb(train_pairs, eval_pairs, alpha=1.0):
    """Fit Pointwise Word TF-IDF + Multinomial Naive Bayes with symmetric log-odds diffs."""
    texts, labels = prepare_training_texts(train_pairs)
    model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", MultinomialNB(alpha=alpha)),
    ]).fit(texts, labels)

    lp1 = model.predict_log_proba(eval_pairs["text_1"])
    lp2 = model.predict_log_proba(eval_pairs["text_2"])
    margins = np.clip((lp1[:, 1] - lp1[:, 0]) - (lp2[:, 1] - lp2[:, 0]), -30.0, 30.0)
    return expit(margins), model


def fit_predict_hybrid_ensemble(Xc_train, Xn_train, y_train, Xc_val, Xn_val, val_pairs,
                                word_tr_margins=None, word_val_margins=None,
                                w_char=0.50, w_word=0.25, w_style=0.25,
                                C_char=2.0, C_style=0.5):
    """Combine Char TF-IDF LR, Word TF-IDF LR, and Stylistic LR symmetrically.

    Each component's raw margin is divided by its training-fold RMS before linear
    combination, preserving zero-centering and exact probability swap symmetry.
    The sigmoid-mapped output is an uncalibrated pairwise preference score.
    """
    if min(w_char, w_word, w_style) < 0 or (w_char + w_word + w_style) <= 0:
        raise ValueError("Ensemble weights must be non-negative with a positive sum.")
    if w_word > 0 and (word_tr_margins is None or word_val_margins is None):
        raise ValueError("word_tr_margins and word_val_margins are required when w_word > 0.")

    char_model = LogisticRegression(
        C=C_char, fit_intercept=False, max_iter=2000, random_state=42
    ).fit(Xc_train, y_train)
    style_model = LogisticRegression(
        C=C_style, fit_intercept=False, max_iter=2000, random_state=42
    ).fit(Xn_train, y_train)

    rms_char = float(np.sqrt(np.mean(char_model.decision_function(Xc_train) ** 2))) + 1e-8
    rms_style = float(np.sqrt(np.mean(style_model.decision_function(Xn_train) ** 2))) + 1e-8

    z_char = char_model.decision_function(Xc_val) / rms_char
    z_style = style_model.decision_function(Xn_val) / rms_style

    if w_word > 0:
        rms_word = float(np.sqrt(np.mean(np.asarray(word_tr_margins) ** 2))) + 1e-8
        z_word = np.asarray(word_val_margins) / rms_word
    else:
        rms_word = 1.0
        z_word = 0.0

    probs = expit(w_char * z_char + w_word * z_word + w_style * z_style)
    probs = apply_empty_safeguard(val_pairs, probs)
    assert np.all(np.isfinite(probs)), "Non-finite ensemble probabilities detected."
    return probs, (char_model, style_model, rms_char, rms_word, rms_style)
