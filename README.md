# Fake or Real — The Impostor Hunt in Texts

CENG313, Group 66. Course project covering Assignment 1 (EDA & baselines) and Assignment 2 (proposed symmetric pairwise solution).

Competition: https://www.kaggle.com/competitions/fake-or-real-the-impostor-hunt

## Dataset and approach

Each article contains `file_1.txt` and `file_2.txt`; predict which text better preserves the hidden original document (`1` or `2`). There are 95 labelled training pairs (2 with an empty fake text) and 1,068 test pairs (1 with an empty `file_2.txt`). Evaluation uses pairwise accuracy.

- **Assignment 1 (`assignment1_eda_baseline.ipynb`):** EDA on 93 non-empty pairs and three baselines (majority position, shorter text, pointwise Word TF-IDF + Logistic Regression) evaluated on all 95 pairs via an 80/20 split and 5-fold `StratifiedKFold`.
- **Assignment 2 (`assignment2_solution.ipynb`):** Pure `scikit-learn` symmetric pairwise solution addressing cross-article corruption leakage (74 similarity-graph groups, including a 19-article corruption clique), ultra-short/non-English test edge cases, and subtle clean rewrites:
  - Three-level validation: Assignment 1 `StratifiedKFold(5, seed=42)`, 10-seed leakage-aware `StratifiedGroupKFold(5)`, and an unseen-batch stress test (`article_0000..0059` → `article_0060..0094`).
  - 17 domain-safe, non-monotonic structural/stylistic pairwise features (`is_too_short`, `len_dev_from_normal`, `low_en_stopword`, clamped `zlib` compression, formatting and scientific style cues) + fold-local `char_wb (3, 5)` TF-IDF and word TF-IDF views.
  - Course-aligned model progression (Naive Bayes, kNN with distance weighting, pre-/post-pruned Decision Tree with Gini vs. Entropy, `plot_tree`, `export_text` and `feature_importances_`, Random Forest, Stylistic LR, Word/Char TF-IDF LR, Linear SVM) culminating in a **3-Way Symmetric Margin Ensemble** (`0.50` Char TF-IDF LR + `0.25` Word TF-IDF LR + `0.25` Stylistic LR, train-RMS normalized).

## Run locally

1. Create and activate a Python 3.12 virtual environment.
2. Run `python -m pip install -r requirements.txt` from the project root.
3. Download competition data through Kaggle after accepting its rules.
4. Extract it so `data/raw/train.csv`, `data/raw/train/` and `data/raw/test/` exist.
5. Open `assignment1_eda_baseline.ipynb` or `assignment2_solution.ipynb`, select the environment, and run all cells from top to bottom.

## Run in Google Colab

Open a Colab notebook and run these setup cells first:

```python
!git clone https://github.com/ceng313-2026/GROUP66_CENG313.git /content/GROUP66_CENG313
%cd /content/GROUP66_CENG313
```

All required libraries (`numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`) are pre-installed in Colab. Upload or copy the downloaded competition data into `/content/GROUP66_CENG313/data/raw/`, open the assignment notebook in Colab, and run all cells from top to bottom.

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
| A1 Pointwise Word TF-IDF LR (Baseline) | 91.58% | 87.79% ± 2.54 | 65.62% | 68.57% |
| Pointwise Word TF-IDF MultinomialNB (`alpha=1.0`) | 92.63% | 91.79% ± 2.37 | 67.50% | 82.86% |
| Pairwise Numeric kNN (`k=7`, Euclidean, `distance`) | 89.47% | 89.58% ± 1.44 | 65.62% | 88.57% |
| Pairwise Numeric Decision Tree (Pruned) | 83.16% | 84.63% ± 3.41 | 63.12% | 20.00% |
| Pairwise Stylistic LR (17 safe features, `C=0.5`) | 91.58% | 91.89% ± 0.51 | 81.25% | 85.71% |
| Pairwise Char TF-IDF `(3,5)` LR (`C=2.0`) | 94.74% | 94.42% ± 1.41 | 70.62% | 77.14% |
| Pairwise Char TF-IDF `(3,5)` Linear SVM (`C=0.5`) | 92.63% | 94.53% ± 1.20 | 68.12% | 77.14% |
| **Final: 3-Way Symmetric Ensemble (0.50 Char + 0.25 Word + 0.25 Style)** | **96.84%** | **95.89% ± 0.78** | **79.38%** | **85.71%** |

## Kaggle submission history

| Date | Assignment | Model | Public score | Private score |
|---|---|---|---:|---:|
| 2026-10-21 | Assignment 1 | Pointwise Word TF-IDF + Logistic Regression | 0.86721 | 0.84641 |
| 2026-12-19 | Assignment 2 (v1) | 0.80 Char TF-IDF LR + 0.20 Monotonic Style LR + Rule | 0.88381 | 0.83788 |
| 2026-12-19 | Assignment 2 (v2 Final) | 3-Way Symmetric Ensemble (0.50 Char + 0.25 Word + 0.25 Safe Style) | **0.88589** | **0.86006** |

See the [submission record](submissions/README.md).

## Progress log

- **Assignment 1:** Completed EDA (lengths, corrupted examples, non-ASCII ratios, lexical diversity, word overlap), implemented three baselines with pair-level 5-fold CV, and verified Kaggle late submission (0.86721 public / 0.84641 private).
- **Assignment 2:** Identified 19-article cross-article corruption clique and train–test regime shift; built 3-level leakage-aware validation (`src/validation.py`), 17-feature stylistic engineering (`src/features.py`), symmetric pairwise models (`src/models.py`), course-aligned kNN/DT overfitting analysis, and generated `outputs/submissions/submission_assignment2.csv`.

## Student information

GitHub username: `tosuun`. İbrahim Emir Tosun 23118080074
