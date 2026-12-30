"""Leakage-aware validation: similarity graph groups and 3-level evaluation."""

import numpy as np
import pandas as pd
from scipy.sparse import csgraph
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from src.features import fit_transform_tfidf_diff
from src.models import fit_pointwise_word_margins, probs_to_file_id


def build_similarity_groups(pairs, threshold=0.35):
    """Group articles that share high cross-article text similarity (label-independent).

    Fits a dedicated word (1, 2)-gram TF-IDF vectorizer across all training texts
    purely to build the evaluation partition. Two articles i and j are linked if
    max cosine similarity across any pair of their texts exceeds `threshold`.
    """
    n = len(pairs)
    all_texts = pairs["text_1"].tolist() + pairs["text_2"].tolist()
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2)
    X = vec.fit_transform(all_texts)
    sim = (X @ X.T).toarray()

    adj = np.zeros((n, n), dtype=int)
    n_edges = 0
    for i in range(n):
        for j in range(i + 1, n):
            max_sim = max(sim[i, j], sim[i, j + n], sim[i + n, j], sim[i + n, j + n])
            if max_sim > threshold:
                adj[i, j] = adj[j, i] = 1
                n_edges += 1

    n_components, group_labels = csgraph.connected_components(adj, directed=False)
    return group_labels, n_components, n_edges


def precompute_fold_cache(pairs, groups, X_num, seeds=range(42, 52)):
    """Build fold-local TF-IDF, word margins, and scaled numeric matrices once per split.

    Every vectorizer, scaler, and classifier is fitted strictly on the training
    indices of its fold.
    """
    y = (pairs["real_text_id"] == 1).astype(int).values
    X_num = np.asarray(X_num, dtype=float)

    split_specs = [
        ("A1_SKF42", list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(pairs, y)))
    ]
    for seed in seeds:
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        folds = list(sgkf.split(pairs, y, groups))
        for tr_idx, va_idx in folds:
            assert len(set(groups[tr_idx]) & set(groups[va_idx])) == 0, "Group leakage detected!"
        split_specs.append((f"SGKF_{seed}", folds))

    tr_stress = np.where(pairs["article_id"].values < 60)[0]
    va_stress = np.where(pairs["article_id"].values >= 60)[0]
    assert len(set(groups[tr_stress]) & set(groups[va_stress])) == 0, "Stress split group leakage detected!"
    split_specs.append(("STRESS_60_94", [(tr_stress, va_stress)]))

    cache = {}
    for split_name, folds in split_specs:
        fold_records = []
        for tr_idx, va_idx in folds:
            tr_pairs = pairs.iloc[tr_idx]
            va_pairs = pairs.iloc[va_idx]

            _, Xw_tr, Xw_va = fit_transform_tfidf_diff(
                tr_pairs, va_pairs, analyzer="word", ngram_range=(1, 2), min_df=2
            )
            _, Xc_tr, Xc_va = fit_transform_tfidf_diff(
                tr_pairs, va_pairs, analyzer="char_wb", ngram_range=(3, 5), min_df=3
            )
            pw_tr_m, pw_va_m, _ = fit_pointwise_word_margins(tr_pairs, va_pairs)

            scaler = StandardScaler(with_mean=False)
            Xn_tr = scaler.fit_transform(X_num[tr_idx])
            Xn_va = scaler.transform(X_num[va_idx])

            fold_records.append({
                "tr_idx": tr_idx,
                "va_idx": va_idx,
                "y_tr": y[tr_idx],
                "Xw_tr": Xw_tr,
                "Xw_va": Xw_va,
                "Xc_tr": Xc_tr,
                "Xc_va": Xc_va,
                "a1_tr_m": pw_tr_m,
                "a1_va_m": pw_va_m,
                "Xn_tr": Xn_tr,
                "Xn_va": Xn_va,
                "Xn_raw_tr": X_num[tr_idx],
                "Xn_raw_va": X_num[va_idx],
            })
        cache[split_name] = fold_records
    return cache


def evaluate_candidate(name, fold_predict_fn, cache, pairs, regimes, seeds=range(42, 52)):
    """Evaluate a model across all 3 validation protocols and return summary + OOF probs."""
    y_true = pairs["real_text_id"].values

    # 1. Exact Assignment 1 StratifiedKFold (seed 42)
    oof_skf = np.full(len(pairs), np.nan, dtype=float)
    for fd in cache["A1_SKF42"]:
        oof_skf[fd["va_idx"]] = fold_predict_fn(fd, pairs.iloc[fd["tr_idx"]], pairs.iloc[fd["va_idx"]])
    assert np.all(np.isfinite(oof_skf)), "Missing or non-finite OOF predictions in A1_SKF42."
    skf_acc = accuracy_score(y_true, probs_to_file_id(oof_skf))

    # 2. 10-seed StratifiedGroupKFold
    seed_accs = []
    regime_scores = {"structural_corruption": [], "clean_low_sim": [], "clean_high_sim": []}
    oof_grouped_all = []

    for seed in seeds:
        oof = np.full(len(pairs), np.nan, dtype=float)
        for fd in cache[f"SGKF_{seed}"]:
            oof[fd["va_idx"]] = fold_predict_fn(fd, pairs.iloc[fd["tr_idx"]], pairs.iloc[fd["va_idx"]])
        assert np.all(np.isfinite(oof)), f"Missing or non-finite OOF predictions in SGKF_{seed}."
        preds = probs_to_file_id(oof)
        seed_accs.append(accuracy_score(y_true, preds))
        oof_grouped_all.append(oof)
        for reg_name in regime_scores:
            mask = (regimes.values == reg_name)
            regime_scores[reg_name].append(accuracy_score(y_true[mask], preds[mask]))

    mean_oof_grouped = np.mean(oof_grouped_all, axis=0)

    # 3. Unseen-batch stress test (train 0..59, test 60..94)
    fd_s = cache["STRESS_60_94"][0]
    p_stress = fold_predict_fn(fd_s, pairs.iloc[fd_s["tr_idx"]], pairs.iloc[fd_s["va_idx"]])
    assert np.all(np.isfinite(p_stress)), "Non-finite predictions in STRESS_60_94."
    preds_stress = probs_to_file_id(p_stress)
    va_s = fd_s["va_idx"]
    stress_acc = accuracy_score(y_true[va_s], preds_stress)
    hard_mask_s = (regimes.values[va_s] == "clean_high_sim")
    stress_hard_acc = accuracy_score(y_true[va_s][hard_mask_s], preds_stress[hard_mask_s])

    n_corr = int((regimes.values == "structural_corruption").sum())
    n_low = int((regimes.values == "clean_low_sim").sum())
    n_hard = int((regimes.values == "clean_high_sim").sum())
    n_stress_hard = int(hard_mask_s.sum())

    summary = {
        "Model": name,
        "A1 5-Fold SKF (%)": skf_acc * 100.0,
        "Grouped 10-Seed Mean (%)": float(np.mean(seed_accs) * 100.0),
        "Grouped Std (pp)": float(np.std(seed_accs, ddof=1) * 100.0),
        f"Corrupt {n_corr} (%)": float(np.mean(regime_scores["structural_corruption"]) * 100.0),
        f"Clean Low {n_low} (%)": float(np.mean(regime_scores["clean_low_sim"]) * 100.0),
        f"Clean Hard {n_hard} (%)": float(np.mean(regime_scores["clean_high_sim"]) * 100.0),
        "Stress 60-94 (%)": stress_acc * 100.0,
        f"Stress Hard {n_stress_hard} (%)": stress_hard_acc * 100.0,
    }
    return summary, oof_skf, mean_oof_grouped
