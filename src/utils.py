"""Text measurements, evaluation metrics and submission helpers."""

from pathlib import Path
import re
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support


def count_sentences(text):
    sentences = re.split(r"[.!?]+(?:\s+|$)", text.strip())
    return sum(bool(sentence.strip()) for sentence in sentences)


def non_ascii_ratio(text):
    if len(text) == 0:
        return 0

    non_ascii_count = 0

    for character in text:
        if not character.isascii():
            non_ascii_count += 1

    return non_ascii_count / len(text)


def unique_word_ratio(text):
    words = text.lower().split()

    if len(words) == 0:
        return 0

    unique_words = set(words)

    return len(unique_words) / len(words)


def word_similarity(text_1, text_2):
    words_1 = set(text_1.lower().split())
    words_2 = set(text_2.lower().split())

    common_words = words_1 & words_2
    all_words = words_1 | words_2

    if len(all_words) == 0:
        return 0

    return len(common_words) / len(all_words)


def prepare_words(text):
    words = re.findall(r"\b[a-z]+\b", text.lower())

    filtered_words = []

    for word in words:
        if word not in ENGLISH_STOP_WORDS and len(word) > 1:
            filtered_words.append(word)

    return filtered_words


def english_stopword_ratio(text):
    """Return the fraction of lowercase alphabetic tokens in scikit-learn's English stopword list."""
    alpha_words = re.findall(r"[a-z]+", text.lower())
    if not alpha_words:
        return 0.0
    return sum(w in ENGLISH_STOP_WORDS for w in alpha_words) / len(alpha_words)


def compute_classification_metrics(y_true, y_pred):
    """Compute pairwise accuracy, confusion matrix and macro precision/recall/F1."""
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[1, 2], average="macro", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=[1, 2])
    return {
        "accuracy": acc,
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": f1,
        "confusion_matrix": cm,
    }


def save_submission(test_pairs, predictions, output_path):
    """Validate and save Kaggle submission CSV."""
    pred_series = pd.Series(predictions, index=test_pairs.index)
    assert not pred_series.isna().any(), "Missing values found in predictions."
    assert pred_series.isin([1, 2]).all(), "Predictions must be exact values 1 or 2."

    submission = pd.DataFrame({
        "id": test_pairs["article_id"].astype(int),
        "real_text_id": pred_series.astype(int),
    }).sort_values("id").reset_index(drop=True)

    assert len(submission) == len(test_pairs), "Row count mismatch."
    assert submission["id"].is_unique, "Duplicate article IDs found."
    assert submission["real_text_id"].isin([1, 2]).all(), "Predictions must be 1 or 2."
    assert not submission.isna().any().any(), "Missing values found in submission."

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_path, index=False)
    return submission
