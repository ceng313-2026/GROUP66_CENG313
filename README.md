# Fake or Real — The Impostor Hunt in Texts

CENG313, Group 66. Course project covering Assignment 1 (EDA & baselines) and Assignment 2 (proposed symmetric pairwise solution).

Competition: https://www.kaggle.com/competitions/fake-or-real-the-impostor-hunt

## Dataset and approach

Each article contains `file_1.txt` and `file_2.txt`; predict which text better preserves the hidden original document (`1` or `2`). There are 95 labelled training pairs (2 with an empty fake text) and 1,068 test pairs (1 with an empty `file_2.txt`). Evaluation uses pairwise accuracy.

- **Assignment 1 (`assignment1_eda_baseline.ipynb`):** EDA on 93 non-empty pairs and three baselines (majority position, shorter text, pointwise Word TF-IDF + Logistic Regression) evaluated on all 95 pairs via an 80/20 split and 5-fold `StratifiedKFold`.
- **Assignment 2 (`assignment2_solution.ipynb`):** Pure `scikit-learn` symmetric pairwise solution addressing cross-article corruption leakage (74 similarity-graph groups, including a 19-article corruption clique), ultra-short/low-English test edge cases, and subtle clean rewrites:
  - Three-level validation: Assignment 1 `StratifiedKFold(5, seed=42)`, 10-seed leakage-aware `StratifiedGroupKFold(5)`, and an unseen-batch stress test (`article_0000..0059` → `article_0060..0094`).
  - 17 domain-informed, non-monotonic structural/stylistic pairwise features (`is_too_short`, `len_dev_from_normal`, `low_en_stopword`, guarded `zlib` compression, formatting and scientific style cues) + fold-local `char_wb (3, 5)` TF-IDF and word TF-IDF views.
  - Course-aligned model progression (Naive Bayes, kNN with distance weighting, pre-/post-pruned Decision Tree with Gini vs. Entropy, `plot_tree`, `export_text` and `feature_importances_`, Random Forest, Stylistic LR, Word/Char TF-IDF LR, Linear SVM) culminating in a **3-Way Symmetric Margin Ensemble** (`0.50` Char TF-IDF LR + `0.25` Word TF-IDF LR + `0.25` Stylistic LR, train-RMS normalized).

## Run locally

1. Create and activate a Python 3.12 virtual environment (tested with `Python 3.12.14`, `scikit-learn==1.9.1`, `numpy==2.5.4`, `pandas==3.0.6`, `scipy==1.18.1`).
2. Run `python -m pip install -r requirements.txt` from the project root (`scikit-learn==1.9.1` is pinned so `StratifiedGroupKFold(shuffle=True)` reproduces exact grouped folds).
3. Download the competition archive from the [Kaggle Data page](https://www.kaggle.com/competitions/fake-or-real-the-impostor-hunt/data) after accepting its rules.
4. Extract it into `data/raw/` with this layout:

```text
data/raw/
├── train.csv
├── train/article_0000/{file_1.txt, file_2.txt}
└── test/article_0000/{file_1.txt, file_2.txt}
```

5. Open `assignment1_eda_baseline.ipynb` or `assignment2_solution.ipynb`, select the environment, and run all cells from top to bottom. Note: running `assignment2_solution.ipynb` standalone skips its optional comparison against `outputs/submissions/submission.csv` unless Assignment 1 has already generated that file.

## Run in Google Colab

Direct Colab links:
- [Open Assignment 1 in Google Colab](https://colab.research.google.com/github/ceng313-2026/GROUP66_CENG313/blob/main/assignment1_eda_baseline.ipynb)
- [Open Assignment 2 in Google Colab](https://colab.research.google.com/github/ceng313-2026/GROUP66_CENG313/blob/main/assignment2_solution.ipynb)

1. Open the target notebook in Google Colab using a link above (or via GitHub import).
2. In a top setup cell inside that same runtime (before importing `sklearn`), clone the repository and pin `scikit-learn==1.9.1` (Colab's preinstalled packages change over time, and `scikit-learn >= 1.8` updated `StratifiedGroupKFold(shuffle=True)`):

```python
![ -d /content/GROUP66_CENG313 ] || git clone https://github.com/ceng313-2026/GROUP66_CENG313.git /content/GROUP66_CENG313
%cd /content/GROUP66_CENG313
!pip install -q scikit-learn==1.9.1
```

If `scikit-learn` was already imported earlier in the runtime, restart the session and re-run `%cd /content/GROUP66_CENG313` before running the notebook cells.
3. Upload or copy the downloaded competition data into `/content/GROUP66_CENG313/data/raw/`, then run all cells from top to bottom.

## Structure

- `assignment1_eda_baseline.ipynb`: Assignment 1 EDA and baseline evaluation.
- `assignment2_solution.ipynb`: Assignment 2 proposed symmetric pairwise solution.
- `submissions/`: Kaggle submission records and score screenshots.
- `src/data.py`: load pairs and create the real/fake EDA view.
- `src/utils.py`: text measurements, classification metrics and submission validation.
- `src/features.py`: 17 stylistic/structural features, regime labels and fold-local TF-IDF diffs.
- `src/models.py`: Assignment 1 baselines and Assignment 2 symmetric pairwise models.
- `src/validation.py`: similarity-graph grouping, fold cache and 3-level evaluation.
- `outputs/submissions/`: generated CSV submissions (not tracked).
- `data/` and `.venv/`: local data and environment (not tracked).

## Results

### Assignment 1 baselines

| Baseline | Holdout accuracy | Mean 5-fold SKF accuracy | Fold std (pp) |
|---|---:|---:|---:|
| Majority position | 52.63% | 51.58% | 2.35 |
| Shorter text | 63.16% | 73.68% | 6.45 |
| TF-IDF + Logistic Regression | 94.74% | 91.58% | 4.71 |

### Assignment 2 model progression (leakage-aware validation)

| Model | A1 5-Fold SKF | 10-Seed Grouped CV | Clean Hard 16 | Stress (60–94) |
|---|---:|---:|---:|---:|
| A1 Majority Position (Baseline) | 51.58% | 47.37% ± 0.00 | 45.62% | 45.71% |
| A1 Shorter Text (Baseline) | 73.68% | 73.68% ± 0.00 | 62.50% | 82.86% |
| A1 Pointwise Word TF-IDF LR (Baseline) | 91.58% | 87.79% ± 2.54 | 65.62% | 68.57% |
| Pointwise Word TF-IDF MultinomialNB (`alpha=1.0`) | 92.63% | 91.79% ± 2.37 | 67.50% | 82.86% |
| Pairwise Numeric kNN (`k=7`, Euclidean, `distance`) | 89.47% | 89.58% ± 1.44 | 65.62% | 88.57% |
| Pairwise Numeric Decision Tree (Pruned) | 83.16% | 84.63% ± 3.41 | 63.12% | 20.00% |
| Pairwise Numeric Random Forest (`depth=4`) | 84.21% | 86.42% ± 2.19 | 68.75% | 88.57% |
| Pairwise Stylistic LR (17 features, `C=0.5`) | 91.58% | 91.89% ± 0.51 | 81.25% | 85.71% |
| Pairwise Word TF-IDF `(1,2)` LR (`C=1.0`) | 88.42% | 89.79% ± 1.72 | 56.88% | 77.14% |
| Pairwise Char TF-IDF `(3,5)` LR (`C=2.0`) | 94.74% | 94.42% ± 1.41 | 70.62% | 77.14% |
| Pairwise Char TF-IDF `(3,5)` Linear SVM (`C=0.5`) | 92.63% | 94.53% ± 1.20 | 68.12% | 77.14% |
| Pairwise Word + Char TF-IDF LR (`C=1.0`) | 92.63% | 92.63% ± 1.31 | 64.38% | 80.00% |
| 2-Way Ensemble Alternative (`0.80` Char + `0.20` Style) | 95.79% | 96.21% ± 1.13 | 78.75% | 85.71% |
| **Final: 3-Way Symmetric Ensemble (`0.50` Char + `0.25` Word + `0.25` Style)** | **96.84%** | **95.89% ± 0.78** | **79.38%** | **85.71%** |

## Kaggle submission history

| Date | Assignment | Model | Public score | Private score |
|---|---|---|---:|---:|
| 2026-10-21 | Assignment 1 | Pointwise Word TF-IDF + Logistic Regression | 0.86721 | 0.84641 |
| 2026-12-19 | Assignment 2 (v1) | 0.80 Char TF-IDF LR + 0.20 Monotonic Style LR + Rule | 0.88381 | 0.83788 |
| 2026-12-19 | Assignment 2 (v2 Final) | 3-Way Symmetric Ensemble (0.50 Char + 0.25 Word + 0.25 Stylistic) | **0.88589** | **0.86006** |

See the [submission record](submissions/README.md).

## Progress log

- **2026-10-14:** Initialized repository layout and configured `.gitignore` to exclude local data and virtual environment files.
- **2026-10-16 – 2026-10-21:** Completed EDA (length distributions, corrupted examples, non-ASCII ratios, lexical diversity, word overlap), refactored reusable helpers into `src/`, ran 80/20 and 5-fold SKF baselines, and submitted Assignment 1 on Kaggle (`0.86721` public / `0.84641` private).
- **2026-11-12:** Finalized Assignment 1 notebook with saved outputs, archived score screenshot, and tagged `assignment1`.
- **2026-12-19:** Built Assignment 2 v1 (`0.88381` public / `0.83788` private), audited test edge cases (ultra-short fragments and low-English texts), redesigned 17 non-monotonic stylistic features, and submitted the v2 Final 3-Way Symmetric Ensemble (`0.88589` public / `0.86006` private).
- **2026-12-24:** Modularized Assignment 2 validation (`src/validation.py`), features (`src/features.py`), and symmetric pairwise models (`src/models.py`), and added the full `assignment2_solution.ipynb` evaluation and error analysis.
- **2026-12-27:** Tightened reproducibility (`scikit-learn==1.9.1`), defensive checks, full baseline comparison (including Majority and Shorter-text baselines), Decision Tree pruning diagnostics, and cross-file documentation consistency.

## Student information

- **Group:** 66 (solo)
- **Name:** İbrahim Emir Tosun
- **Student ID:** `23118080074`
- **GitHub username:** `tosuun`
