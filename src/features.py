"""Feature engineering, regime labeling and fold-local TF-IDF differences."""

import re
import zlib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.utils import (
    count_sentences,
    english_stopword_ratio,
    non_ascii_ratio,
    unique_word_ratio,
    word_similarity,
)


def extract_text_features(text):
    """Extract 17 compact, domain-safe numerical features from a single text.

    Design safeguards against test-set edge cases:
    - Uses non-monotonic length indicators (is_too_short, is_too_long, and
      deviation from typical ~1,400-char astronomy summary length) instead of
      monotonic length weights that mistakenly reward 1-word junk fragments.
    - Guards zlib compression ratio (compressed UTF-8 bytes divided by character
      count, a lightweight heuristic) and rate ratios on ultra-short texts to
      reduce extreme outlier spikes.
    - Tracks low English stopword ratio (< 25%) as a heuristic indicator of
      reduced English function-word presence (e.g., foreign or gibberish text).
    """
    n_chars = len(text)
    stripped = text.strip()
    words = stripped.split()
    n_words = len(words)
    n_sents = count_sentences(text) if n_chars > 0 else 0
    n_lines = text.count("\n")

    denom_chars = max(n_chars, 1)
    denom_words = max(n_words, 1)
    denom_sents = max(n_sents, 1)

    en_stop_ratio = english_stopword_ratio(text)

    md_markers = (
        text.count("**")
        + text.count("##")
        + len(re.findall(r"(?m)^\s*[-*]\s+", text))
    )
    contractions = len(re.findall(r"\b\w+'(?:s|t|re|ve|ll|d|m)\b", text.lower()))
    weird_symbols = len(re.findall(r"[{}<>\[\]|\\~`^_=+/@#$]", text))

    # Clamp zlib ratio and zero out tiny strings (< 100 chars) to prevent header spikes
    comp_safe = (
        min(len(zlib.compress(text.encode("utf-8"))) / denom_chars, 1.0)
        if n_chars >= 100 else 0.0
    )
    log_chars = float(np.log1p(n_chars))

    return {
        "is_empty": float(len(stripped) == 0),
        "is_too_short": float(n_chars < 400 or n_words < 50),
        "is_too_long": float(n_chars > 4000),
        "len_dev_from_normal": abs(log_chars - 7.25),
        "log_newlines": float(np.log1p(n_lines)),
        "newline_density": (n_lines / denom_words * 100.0) if n_words >= 20 else 0.0,
        "log_md_markers": float(np.log1p(md_markers)),
        "non_ascii_ratio": float(non_ascii_ratio(text)),
        "weird_sym_ratio": weird_symbols / denom_chars,
        "low_en_stopword": float(en_stop_ratio < 0.25),
        "comp_ratio_safe": comp_safe,
        "unique_word_ratio": float(unique_word_ratio(text)) if n_words >= 30 else 0.0,
        "words_per_sent": min(n_words / denom_sents, 100.0) if (n_words >= 30 and n_sents > 0) else 0.0,
        "contraction_rate": (contractions / denom_words * 100.0) if n_words >= 20 else 0.0,
        "quote_rate": (text.count('"') / denom_words * 100.0) if n_words >= 20 else 0.0,
        "exclam_quest_rate": ((text.count("!") + text.count("?")) / denom_words * 100.0) if n_words >= 20 else 0.0,
        "digit_ratio": sum(ch.isdigit() for ch in text) / denom_chars,
    }


def make_pairwise_features(pairs):
    """Compute per-file features and antisymmetric pairwise differences (file_1 - file_2)."""
    feat_1 = pd.DataFrame([extract_text_features(t) for t in pairs["text_1"]], index=pairs.index)
    feat_2 = pd.DataFrame([extract_text_features(t) for t in pairs["text_2"]], index=pairs.index)
    diff_df = feat_1 - feat_2
    return diff_df, feat_1, feat_2


def assign_regimes(pairs):
    """Assign each pair to a label-independent difficulty regime."""
    regimes = []
    for _, row in pairs.iterrows():
        t1, t2 = row["text_1"], row["text_2"]
        has_corruption = (
            len(t1.strip()) == 0
            or len(t2.strip()) == 0
            or t1.count("\n") >= 10
            or t2.count("\n") >= 10
            or non_ascii_ratio(t1) > 0.01
            or non_ascii_ratio(t2) > 0.01
        )
        if has_corruption:
            regimes.append("structural_corruption")
        elif word_similarity(t1, t2) > 0.35:
            regimes.append("clean_high_sim")
        else:
            regimes.append("clean_low_sim")
    return pd.Series(regimes, index=pairs.index, name="regime")


def fit_transform_tfidf_diff(train_pairs, eval_pairs, analyzer="char_wb",
                             ngram_range=(3, 5), min_df=3, sublinear_tf=True):
    """Fit TF-IDF on training texts only and return sparse differences (file_1 - file_2)."""
    train_texts = train_pairs["text_1"].tolist() + train_pairs["text_2"].tolist()
    vectorizer = TfidfVectorizer(
        analyzer=analyzer,
        ngram_range=ngram_range,
        min_df=min_df,
        sublinear_tf=sublinear_tf,
    )
    vectorizer.fit(train_texts)
    X_train = vectorizer.transform(train_pairs["text_1"]) - vectorizer.transform(train_pairs["text_2"])
    X_eval = vectorizer.transform(eval_pairs["text_1"]) - vectorizer.transform(eval_pairs["text_2"])
    return vectorizer, X_train, X_eval
